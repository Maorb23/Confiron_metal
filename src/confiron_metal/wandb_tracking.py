"""Optional, failure-isolated study tracking; local evidence remains authoritative."""

import argparse
import hashlib
import json
import logging
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .objectives import best

logger = logging.getLogger(__name__)
_ACTIVE = ContextVar("confiron_wandb", default=None)
METRICS = ("p95_e2e_s", "p95_ttft_s", "p95_tpot_s", "output_tokens_per_s",
           "requests_per_s", "accuracy", "accuracy_n", "wall_s", "requests")


def trial_row(trial):
    attrs = trial.user_attrs
    evidence = attrs.get("evidence", {})
    metrics = evidence.get("metrics", {})
    baseline = attrs.get("baseline_metrics", {})
    constraints = attrs.get("constraints")
    complete = trial.state.name == "COMPLETE"
    row = {
        "trial": trial.number, "state": trial.state.name, "objective": trial.value,
        "feasible": complete and bool(constraints) and max(constraints) <= 0,
        "parameters": attrs.get("candidate_config", trial.params),
        "failure": attrs.get("failure") or attrs.get("skip") or evidence.get("error"),
        **{key: metrics.get(key) for key in METRICS},
        **{"baseline_" + key: baseline.get(key) for key in METRICS},
    }
    if complete and metrics.get("p95_e2e_s") and baseline.get("p95_e2e_s"):
        row["e2e_speedup"] = baseline["p95_e2e_s"] / metrics["p95_e2e_s"]
    return row


class WandbTracker:
    def __init__(self, run=None, sdk=None, root=None, config=None):
        self.run, self.sdk, self.root, self.config = run, sdk, root, config

    @classmethod
    def start(cls, config, manifest, root):
        settings = config.get("wandb", {})
        if not settings.get("enabled") or settings.get("mode") == "disabled":
            return cls()
        run = None
        try:
            import wandb

            root = Path(root)
            run_id = hashlib.sha256(("confiron-metal:" + root.name).encode()).hexdigest()[:24]
            directory = root / "wandb"
            directory.mkdir(parents=True, exist_ok=True)
            # No raw requests, references, model weights, credentials, or engine logs are uploaded.
            metadata = {key: value for key, value in config.items()
                        if key not in {"wandb", "_phase"}}
            from .benchmark.scorers import SCORER_VERSION
            model_config_path = Path(config["model"]) / "config.json"
            local_model_config = (json.loads(model_config_path.read_text()) if model_config_path.exists()
                                  else manifest.get("model", {}))
            metadata.update({"scorer_version": SCORER_VERSION, "study_id": root.name, "runtime": manifest.get("packages", {}),
                             "runtime_identity": manifest.get("identity"),
                             "hardware": manifest.get("hardware", {}),
                             "model_quantization": local_model_config.get(
                                 "quantization", local_model_config.get("quantization_config")),
                             "model_assets": manifest.get("model_assets", {}),
                             "application_sources": manifest.get("application_sources", {})})
            run = wandb.init(
                project=settings.get("project", "local-inference"),
                entity=settings.get("entity") or None,
                mode=settings.get("mode", "online"), id=run_id,
                resume="allow" if settings.get("mode", "online") == "online" else None,
                name=settings.get("name") or f"metal-c{config['workload']['concurrency']}-{root.name[:12]}",
                group=settings.get("group") or config.get("campaign_tag"),
                job_type="optuna-study", tags=["vllm-metal", "apple-silicon"],
                config=metadata, allow_val_change=True, dir=str(directory), settings=wandb.Settings(init_timeout=15),
            )
            tracker = cls(run, wandb, root, config)
            for namespace in ("trial", "parameters", "benchmark", "baseline", "search"):
                run.define_metric(namespace + "/*", step_metric="trial/number")
            # Keep the custom x-axis available without making a plot of the axis itself.
            # Define after the namespace wildcard so its visibility is explicit.
            run.define_metric("trial/number", hidden=True, summary="none")
            print(json.dumps({"event": "wandb_start", "id": run.id, "url": run.url,
                              "mode": settings.get("mode", "online")}), flush=True)
            return tracker
        except Exception:
            if run is not None:
                try:
                    run.finish(exit_code=1)
                except Exception:
                    pass
            logger.warning("W&B initialization failed; continuing with local evidence")
            return cls()

    def trial(self, study, trial):
        if self.run is None:
            return
        try:
            # Trial number is the shared x-axis for optimization metrics.
            row = trial_row(trial)
            cursor = self.run.summary.get("last_logged_trial", -1)
            if trial.number <= cursor:
                return
            payload = {"trial/number": row["trial"], "trial/state": row["state"],
                       "trial/feasible": int(row["feasible"]), "trial/failure": row["failure"]}
            if row["objective"] is not None:
                payload["trial/objective"] = row["objective"]
            payload.update({"parameters/" + key: value for key, value in row["parameters"].items()})
            for key in METRICS:
                if row[key] is not None:
                    payload["benchmark/" + key] = row[key]
                if row["baseline_" + key] is not None:
                    payload["baseline/" + key] = row["baseline_" + key]
            if "e2e_speedup" in row:
                payload["benchmark/e2e_speedup"] = row["e2e_speedup"]
            completed = [t for t in study.trials if t.state.name == "COMPLETE"
                         and t.value is not None and t.number <= trial.number]
            feasible = [t for t in completed if trial_row(t)["feasible"]]
            if completed:
                payload["search/best_value"] = best(study, (t.value for t in completed))
            if feasible:
                best_trial = best(study, feasible, key=lambda t: t.value)
                payload.update({"search/best_feasible_value": best_trial.value,
                                "search/best_feasible_trial": best_trial.number})
            counts = Counter(t.state.name for t in study.trials if t.number <= trial.number)
            payload.update({"search/" + key.lower(): count for key, count in counts.items()})
            self.run.log(payload)
            self.run.summary["last_logged_trial"] = trial.number
        except Exception:
            logger.warning("W&B trial logging failed; continuing")

    def finish(self, failed=False):
        if self.run is None:
            return
        try:
            self._results()
        except Exception:
            logger.warning("W&B result table/artifact logging failed; local results are preserved")
        finally:
            try:
                self.run.finish(exit_code=int(failed))
            except Exception:
                logger.warning("W&B shutdown failed; local results are preserved")

    def _log_charts(self, charts):
        # CustomChart is serialized as <chart-key>_table in W&B history, with
        # the actual chart registered separately in _wandb.visualize. Hide only
        # backing-table metrics (including metadata), not the rendered charts.
        # Do not disable table summaries: custom chart queries need those tables.
        for key in charts:
            self.run.define_metric(key + "_table*", hidden=True)
        self.run.log(charts)

    def _results(self):
        import optuna

        if not (self.root / "optuna.sqlite").exists():
            return
        study = optuna.load_study(study_name=self.root.name,
                                  storage="sqlite:///" + str(self.root / "optuna.sqlite"))
        rows = [trial_row(trial) for trial in study.trials]
        measured = [row for row in rows if row["state"] == "COMPLETE"
                    and row["p95_e2e_s"] is not None]
        if measured:
            plots = self.sdk.Table(columns=["trial", "e2e_s", "ttft_s", "tpot_s", "accuracy",
                                             "output_tokens_per_s", "speedup", "feasible"],
                                   data=[[r["trial"], r["p95_e2e_s"], r["p95_ttft_s"],
                                          r["p95_tpot_s"], r["accuracy"], r["output_tokens_per_s"],
                                          r.get("e2e_speedup"), r["feasible"]] for r in measured])
            payload = {
                "charts/throughput": self.sdk.plot.line(plots, "trial", "output_tokens_per_s",
                                                         title="Output throughput by trial"),
                "charts/speedup": self.sdk.plot.line(plots, "trial", "speedup",
                                                      title="E2E speedup vs matched baseline"),
                "charts/e2e_ttft": self.sdk.plot.scatter(plots, "e2e_s", "ttft_s",
                                                         title="E2E / TTFT tradeoff"),
                "charts/e2e_tpot": self.sdk.plot.scatter(plots, "e2e_s", "tpot_s",
                                                         title="E2E / TPOT tradeoff"),
            }
            if any(row["accuracy"] is not None for row in measured):
                payload["charts/accuracy_latency"] = self.sdk.plot.scatter(
                    plots, "e2e_s", "accuracy", title="Accuracy vs E2E latency")
            for metric in ("p95_e2e_s", "p95_ttft_s", "p95_tpot_s"):
                payload["charts/" + metric] = self.sdk.plot.line_series(
                    xs=[r["trial"] for r in measured],
                    ys=[[r[metric] for r in measured], [r["baseline_" + metric] for r in measured]],
                    keys=["Candidate", "Matched baseline"], title=metric, xname="Trial")
            best_values, best_feasible_values = [], []
            for row in measured:
                previous = [r for r in measured if r["trial"] <= row["trial"]]
                best_values.append(best(study, (r["objective"] for r in previous)))
                valid = [r["objective"] for r in previous if r["feasible"]]
                best_feasible_values.append(best(study, valid) if valid else None)
            payload["charts/progress"] = self.sdk.plot.line_series(
                xs=[r["trial"] for r in measured],
                ys=[[r["objective"] for r in measured], best_values, best_feasible_values],
                keys=["Trial objective", "Best objective", "Best feasible objective"],
                title="Optimization progress", xname="Trial")
            scored = [r for r in measured if r["accuracy"] is not None]
            if scored:
                payload["charts/accuracy"] = self.sdk.plot.line_series(
                    xs=[r["trial"] for r in scored],
                    ys=[[r["accuracy"] for r in scored], [r["baseline_accuracy"] for r in scored]],
                    keys=["Candidate", "Matched baseline"], title="Accuracy", xname="Trial")
            self._log_charts(payload)
        counts = dict(Counter(row["state"] for row in rows))
        self.run.summary.update({"trial_counts": counts, "study_id": self.root.name})
        feasible = [row for row in measured if row["feasible"]]
        if feasible:
            self.run.summary["best_feasible"] = best(study, feasible, key=lambda row: row["objective"])
        from .reporting import pareto

        frontier = pareto(feasible)
        artifact = self.sdk.Artifact(name="metal-study-" + self.root.name[:24],
                                     type="optimization-results")
        artifact.add(self.sdk.Table(columns=["trial", "e2e_s", "ttft_s", "tpot_s"],
                                   data=[[r["trial"], r["p95_e2e_s"], r["p95_ttft_s"],
                                          r["p95_tpot_s"]] for r in frontier]), "pareto")
        with artifact.new_file("summary.json", mode="w") as stream:
            json.dump({"study": self.root.name, "direction": study.direction.name.lower(),
                       "best_feasible": best(study, feasible, key=lambda row: row["objective"]) if feasible else None,
                       "trials": rows, "pareto": frontier}, stream, indent=2)
        with artifact.new_file("report.md", mode="w") as stream:
            stream.write("# Metal study " + self.root.name + "\n\n")
            stream.write("| Trial | State | Feasible | Accuracy | Scored | E2E p95 s |\n"
                         "|---|---|---|---|---|---|\n")
            for row in rows:
                stream.write(f"| {row['trial']} | {row['state']} | {row['feasible']} | "
                             f"{row['accuracy']} | {row['accuracy_n']} | {row['p95_e2e_s']} |\n")
        for filename in ("candidate_set.json", "validation.jsonl"):
            path = self.root / filename
            if path.exists():
                # Validation contains metric/config evidence, not request text.
                artifact.add_file(str(path), name=filename)
        self.run.log_artifact(artifact)


def log_trial(study, trial):
    tracker = _ACTIVE.get()
    if tracker is not None:
        tracker.trial(study, trial)


@contextmanager
def tracking(config, manifest, root):
    tracker = WandbTracker.start(config, manifest, root)
    token = _ACTIVE.set(tracker)
    failed = False
    try:
        yield tracker
    except BaseException:
        failed = True
        raise
    finally:
        tracker.finish(failed)
        _ACTIVE.reset(token)


def main():
    parser = argparse.ArgumentParser(description="Import a saved Metal study to W&B; no inference")
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--project", default="local-inference")
    parser.add_argument("--entity")
    parser.add_argument("--mode", choices=["online", "offline"], default="online")
    args = parser.parse_args()
    root = args.study.expanduser().resolve()
    invocations = [json.loads(line) for line in (root / "invocations.jsonl").read_text().split("\n") if line.strip()]
    config = invocations[-1]["config"]
    config["wandb"] = {"enabled": True, "project": args.project, "entity": args.entity,
                       "mode": args.mode}
    manifest = json.loads((root / "capabilities.json").read_text())
    import optuna

    study = optuna.load_study(study_name=root.name, storage="sqlite:///" + str(root / "optuna.sqlite"))
    with tracking(config, manifest, root) as tracker:
        for trial in study.trials:
            tracker.trial(study, trial)


if __name__ == "__main__":
    main()
