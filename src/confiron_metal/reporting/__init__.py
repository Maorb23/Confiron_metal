import json
import time
from pathlib import Path

from ..storage import immutable

METRICS = ("p95_e2e_s", "p95_ttft_s", "p95_tpot_s")


def pareto(rows):
    return [
        row
        for row in rows
        if not any(
            all(other[k] <= row[k] for k in METRICS) and any(other[k] < row[k] for k in METRICS)
            for other in rows
        )
    ]


def report(output):
    output = Path(output).resolve()
    groups = []
    for root in sorted(output.glob("*")):
        if not (root / "events.jsonl").exists():
            continue
        events = [json.loads(x) for x in (root / "events.jsonl").read_text().split("\n") if x.strip()]
        invocations = [json.loads(x) for x in (root / "invocations.jsonl").read_text().split("\n") if x.strip()]
        config = invocations[-1]["config"]
        successes = [
            e
            for e in events
            if e["status"] == "complete"
            and not e["heldout"]
            and e.get("phase") in {"baseline", "optimize"}
        ]
        baseline = [e["metrics"] for e in successes if e["baseline"]]
        comparison = []
        for event in successes:
            row = {
                "attempt": event["attempt"],
                "baseline": event["baseline"],
                "candidate": event["candidate"],
                **event["metrics"],
            }
            if baseline:
                row["baseline_ratios"] = {
                    key: row[key] / (sum(b[key] for b in baseline) / len(baseline))
                    for key in METRICS
                }
            comparison.append(row)
        validation = (
            [json.loads(x) for x in (root / "validation.jsonl").read_text().split("\n") if x.strip()]
            if (root / "validation.jsonl").exists()
            else []
        )
        trials = []
        if (root / "optuna.sqlite").exists():
            import optuna

            study = optuna.load_study(
                study_name=root.name, storage="sqlite:///" + str(root / "optuna.sqlite")
            )
            for trial in study.trials:
                if trial.state != optuna.trial.TrialState.COMPLETE:
                    continue
                evidence = trial.user_attrs.get("evidence", {})
                if evidence.get("status") != "complete":
                    continue
                baseline_metrics = trial.user_attrs["baseline_metrics"]
                metrics = evidence["metrics"]
                trials.append(
                    {
                        "trial": trial.number,
                        "candidate": trial.user_attrs["candidate_config"],
                        "constraints": trial.user_attrs["constraints"],
                        "feasible": max(trial.user_attrs["constraints"]) <= 0,
                        "baseline_metrics": baseline_metrics,
                        **metrics,
                        "baseline_ratios": {
                            k: metrics[k] / max(baseline_metrics[k], 1e-12) for k in METRICS
                        },
                    }
                )
        groups.append(
            {
                "experiment": root.name,
                "concurrency": config["workload"]["concurrency"],
                "scheduling": config["workload"]["scheduling"],
                "measurements": comparison,
                "trials": trials,
                "pareto": pareto([r for r in trials if r["feasible"]]),
                "failures": [e for e in events if e["status"] != "complete"],
                "validation": validation,
                "note": "Small smoke workloads do not establish tail-latency or accuracy non-inferiority",
            }
        )
    path = output / f"report-{time.time_ns()}.json"
    immutable(path, groups)
    markdown = path.with_suffix(".md")
    with markdown.open("x") as stream:
        stream.write(
            "# Confiron Metal results\n\nEach candidate is compared with its concurrency-specific baseline.\n\n"
        )
        stream.write(
            "| Concurrency | Baseline | E2E p95 s | TTFT p95 s | TPOT p95 s | Output tok/s | Accuracy | Scored requests |\n|---|---|---|---|---|---|---|---|\n"
        )
        for group in groups:
            for row in group["measurements"]:
                stream.write(
                    f"| {group['concurrency']} | {row['baseline']} | {row['p95_e2e_s']:.5f} | {row['p95_ttft_s']:.5f} | {row['p95_tpot_s']:.5f} | {row['output_tokens_per_s']:.2f} | {row.get('accuracy')} | {row.get('accuracy_n', 0)} |\n"
                )
    return {"json": str(path), "markdown": str(markdown), "experiments": len(groups)}
