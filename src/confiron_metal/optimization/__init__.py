"""Serial orchestration, independent restart replication and scoped Optuna state."""

import asyncio
import json
import statistics
from pathlib import Path

import optuna

from ..adapter import MemoryAdmissionError, engine, memory_preflight, resolve_request
from ..benchmark import measure
from ..benchmark.datasets import digest
from ..objectives import best, direction_for, maximize
from ..spaces import canonical_resolved, sample_candidate, validated_candidates
from ..storage import append, attempt, classify, immutable
from ..telemetry import collect
from ..wandb_tracking import log_trial


def progress(event, **values):
    print(json.dumps({"event": event, **values}, default=str), flush=True)


def aggregate(rows):
    keys = [
        k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    return {
        **{k: statistics.mean(r[k] for r in rows) for k in keys},
        "accuracy": None
        if any(r["accuracy"] is None for r in rows)
        else statistics.mean(r["accuracy"] for r in rows),
        "restart_count": len(rows),
        "restart_metrics": rows,
        "complete": True,
    }


async def admit_memory(config, requested, manifest, directory):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + config.get("memory_settle_timeout_s", 30)
    while True:
        try:
            return memory_preflight(config, requested, manifest)
        except MemoryAdmissionError as error:
            remaining = deadline - loop.time()
            append(
                directory / "memory_waits.jsonl",
                {"error": str(error), "remaining_s": max(0, remaining)},
            )
            if remaining <= 0:
                raise
            await asyncio.sleep(min(0.5, remaining))


async def evaluate(config, manifest, root, candidate=None, baseline=False, heldout=False):
    directory = attempt(root)
    progress("attempt_start", baseline=baseline, heldout=heldout,
             candidate=candidate or {}, attempt=str(directory))
    requested = resolve_request(config, candidate, baseline)
    immutable(directory / "requested.json", requested)
    stop = asyncio.Event()
    collector = asyncio.create_task(
        collect(directory / "telemetry.jsonl", stop, config.get("telemetry"))
    )
    try:
        immutable(
            directory / "memory_admission.json",
            await admit_memory(config, requested, manifest, directory),
        )
        async with engine(config, requested, directory) as url:
            metrics = await measure(config, url, directory, heldout)
            # Save server counters for cache/speculation/fallback evidence where exposed.
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.get(url + "/metrics") as response:
                    with (directory / "prometheus.txt").open("x") as stream:
                        stream.write(await response.text())
        resolved = json.loads((directory / "resolved.json").read_text())
        if (directory / "worker.jsonl").exists():
            worker = json.loads((directory / "worker.jsonl").read_text().rstrip("\n").split("\n")[-1])
            resolved["engine"].update(worker["engine"])
            resolved["worker_evidence"] = worker
        result = {
            "status": "complete",
            "attempt": str(directory),
            "candidate": candidate or {},
            "baseline": baseline,
            "heldout": heldout,
            "metrics": metrics,
            "resolved": resolved,
        }
    except Exception as error:
        log = (directory / "engine.log").read_text() if (directory / "engine.log").exists() else ""
        result = {
            "status": "failed",
            "attempt": str(directory),
            "candidate": candidate or {},
            "baseline": baseline,
            "heldout": heldout,
            "failure": classify(error, log),
            "error": str(error),
        }
    finally:
        stop.set()
        await collector
    result["phase"] = config.get("_phase", "test")
    if (directory / "dispatch.jsonl").exists():
        result["dispatch"] = [
            json.loads(line) for line in (directory / "dispatch.jsonl").read_text().split("\n") if line.strip()
        ]
    immutable(directory / "result.json", result)
    append(Path(root) / "events.jsonl", result)
    progress("attempt_end", status=result["status"], attempt=str(directory),
             metrics=result.get("metrics"), failure=result.get("failure"),
             error=result.get("error"))
    return result


async def replicate(
    config, manifest, root, candidate=None, baseline=False, heldout=False, repeats=None
):
    results = []
    for _ in range(repeats or config["optimization"]["repeats"]):
        result = await evaluate(config, manifest, root, candidate, baseline, heldout)
        if result["status"] != "complete":
            return result
        results.append(result)
    return {
        "status": "complete",
        "metrics": aggregate([r["metrics"] for r in results]),
        "replicas": results,
    }


def constraints(metrics, baseline, settings):
    violations = [
        metrics["p95_ttft_s"] / max(baseline["p95_ttft_s"], 1e-12)
        - 1
        - settings["ttft_regression"],
        metrics["p95_tpot_s"] / max(baseline["p95_tpot_s"], 1e-12)
        - 1
        - settings["tpot_regression"],
    ]
    margin = settings["accuracy_margin"]
    if margin is not None:
        if metrics["accuracy"] is None or baseline["accuracy"] is None:
            raise ValueError("Accuracy constraint requires scored examples")
        # Paired score evidence is retained; this is a point-estimate constraint, not a confidence claim.
        violations.append(baseline["accuracy"] - metrics["accuracy"] - margin)
    return violations


def trial_constraints(trial):
    return trial.user_attrs.get("constraints", [1.0])


def make_sampler(config):
    settings = config["optimization"]
    name = settings["sampler"]
    if name == "random":
        return optuna.samplers.RandomSampler(seed=config["seed"])
    if name == "gp":
        # GP fitting runs in the orchestrator on CPU, not in the Metal engine.
        # Check real imports before spending time on any baseline evaluation.
        import importlib
        import sys

        try:
            for dependency in ("scipy", "torch"):
                importlib.import_module(dependency)
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "sampler='gp' requires working SciPy and PyTorch in the optimizer "
                f"environment. Run uv pip install --python {sys.executable!r} -e '.[gp]' "
                "from the confiron_metal repository. No fallback sampler was used."
            ) from error
        return optuna.samplers.GPSampler(
            seed=config["seed"],
            independent_sampler=optuna.samplers.RandomSampler(seed=config["seed"]),
            n_startup_trials=settings["startup_trials"],
            deterministic_objective=False,  # Measurements contain noise.
            constraints_func=trial_constraints,
            warn_independent_sampling=True,
        )
    if name in {"tpe", "botorch"}:
        # The finite BoTorch workflow uses TPE only for its startup exploration.
        return optuna.samplers.TPESampler(
            seed=config["seed"],
            n_startup_trials=settings["startup_trials"],
            constraints_func=trial_constraints,
        )
    raise ValueError(f"Unknown sampler: {name}")


def open_study(root, config, candidates, sampler=None):
    if sampler is None:
        sampler = make_sampler(config)
    objective = config["optimization"]["objective"]
    direction = direction_for(objective)
    database = Path(root) / "optuna.sqlite"
    if database.exists():
        existing = optuna.load_study(study_name=Path(root).name,
                                     storage="sqlite:///" + str(database.resolve()))
        saved_objective = existing.user_attrs.get("objective")
        invocations = Path(root) / "invocations.jsonl"
        if invocations.exists():
            recorded = {json.loads(line)["config"]["optimization"]["objective"]
                        for line in invocations.read_text().splitlines() if line.strip()}
            if recorded - {objective}:
                raise ValueError("Existing study has an incompatible objective")
        if saved_objective is not None and saved_objective != objective:
            raise ValueError("Existing study has an incompatible objective")
        if existing.direction.name.lower() != direction:
            raise ValueError("Existing study has an incompatible direction")
    # Freeze either the finite candidates or the dimensional selection for resumability.
    immutable(Path(root) / "candidate_set.json", candidates)
    study = optuna.create_study(
        study_name=Path(root).name,
        direction=direction,
        sampler=sampler,
        storage="sqlite:///" + str(Path(root).resolve() / "optuna.sqlite"),
        load_if_exists=True,
    )
    study.set_user_attr("objective", objective)
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    progress("sampler_ready", sampler=config["optimization"]["sampler"],
             sampler_class=type(sampler).__name__, completed_trials=completed,
             startup_trials=config["optimization"]["startup_trials"])
    return study


async def optimize(config, manifest, root):
    progress("optimization_start", root=str(root),
             concurrency=config["workload"]["concurrency"],
             sampler=config["optimization"]["sampler"],
             proposals=config["optimization"]["trials"])
    dimensional = config.get("search_space", {}).get("mode") == "sample"
    if dimensional and config["optimization"]["sampler"] == "botorch":
        raise ValueError(
            "BoTorch requires a pre-probed finite candidate set; "
            "use random, tpe, or gp for dimension sampling"
        )
    # Validate optional GP dependencies before launching even the initial baseline.
    sampler = make_sampler(config)
    probes = (
        [json.loads(x) for x in (Path(root) / "probes.jsonl").read_text().split("\n") if x.strip()]
        if (Path(root) / "probes.jsonl").exists()
        else []
    )
    baseline = await replicate(config, manifest, root, baseline=True)
    if baseline["status"] != "complete":
        raise RuntimeError("Baseline failed; inspect append-only evidence")
    if dimensional:
        candidates, excluded = [], []
    else:
        candidates, excluded = validated_candidates(
            config, manifest, probes, baseline["replicas"][0]["resolved"]
        )
    for item in excluded:
        append(Path(root) / "exclusions.jsonl", item)
    if not dimensional and not candidates:
        raise ValueError("No effective locally probed candidates. Run doctor --probe first.")
    study = open_study(
        root, config, config["search_space"] if dimensional else candidates, sampler=sampler
    )
    for saved_trial in study.trials:
        if saved_trial.state.name in {"COMPLETE", "FAIL", "PRUNED"}:
            log_trial(study, saved_trial)
    # Recover interrupted work explicitly; never count running or failed trials as successes.
    for old in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        recovered = study.tell(old.number, state=optuna.trial.TrialState.FAIL)
        log_trial(study, recovered)
    completed_ids = {
        t.user_attrs.get("effective_id")
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    }
    rejected_ids = {
        t.user_attrs.get("effective_id")
        for t in study.trials
        if t.user_attrs.get("failure") in {"configuration_error", "oom"}
    }
    settings = config["optimization"]
    resolved_ids = {
        t.user_attrs["resolved_id"]
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and "resolved_id" in t.user_attrs
    }
    if dimensional:
        resolved_ids.add(digest(canonical_resolved(baseline["replicas"][0]["resolved"])))
    for index in range(settings["trials"]):
        if index and index % settings["baseline_interval"] == 0:
            fresh = await replicate(config, manifest, root, baseline=True)
            if fresh["status"] != "complete":
                raise RuntimeError("Interleaved baseline failed")
            baseline = fresh
        trial = study.ask()
        if dimensional:
            candidate = sample_candidate(trial, config, manifest)
        elif settings["sampler"] == "botorch" and len(completed_ids) >= settings["startup_trials"]:
            from .botorch import propose

            choice = propose(study, candidates, config["seed"] + trial.number)
            trial.suggest_categorical("candidate", list(range(len(candidates))))
            trial.set_user_attr("acquisition_candidate", choice)
        else:
            choice = trial.suggest_categorical("candidate", list(range(len(candidates))))
        if not dimensional:
            candidate = candidates[choice]
        trial.set_user_attr("candidate_config", candidate)
        progress("trial_start", trial=trial.number, parameters=candidate)
        effective_id = digest(candidate)
        trial.set_user_attr("effective_id", effective_id)
        if effective_id in completed_ids or effective_id in rejected_ids:
            trial.set_user_attr(
                "skip", "duplicate or rejected effective configuration within this experiment"
            )
            finished = study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            log_trial(study, finished)
            progress("trial_pruned", trial=trial.number,
                     reason="duplicate or previously rejected configuration")
            continue
        result = await replicate(config, manifest, root, candidate)
        trial.set_user_attr("evidence", result)
        if result["status"] != "complete":
            trial.set_user_attr("failure", result["failure"])
            if result["failure"] in {"configuration_error", "oom"}:
                rejected_ids.add(effective_id)
            finished = study.tell(trial, state=optuna.trial.TrialState.FAIL)
            log_trial(study, finished)
            progress("trial_failed", trial=trial.number, failure=result.get("failure"),
                     error=result.get("error"), attempt=result.get("attempt"))
            continue
        if dimensional:
            resolved_id = digest(canonical_resolved(result["replicas"][0]["resolved"]))
            trial.set_user_attr("resolved_id", resolved_id)
            trial.set_user_attr(
                "execution_evidence", "Measured trial; no separate dispatch probe requested"
            )
            if resolved_id in resolved_ids:
                trial.set_user_attr("skip", "duplicate after runtime normalization")
                finished = study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                log_trial(study, finished)
                progress("trial_pruned", trial=trial.number,
                         reason="duplicate after runtime normalization")
                continue
            resolved_ids.add(resolved_id)
        violations = constraints(result["metrics"], baseline["metrics"], settings)
        trial.set_user_attr("constraints", violations)
        if settings["accuracy_margin"] is not None and violations[-1] > 0:
            trial.set_user_attr("failure", "accuracy_failure")
        trial.set_user_attr("baseline_metrics", baseline["metrics"])
        finished = study.tell(trial, result["metrics"][settings["objective"]])
        log_trial(study, finished)
        completed_ids.add(effective_id)
        progress("trial_complete", trial=trial.number,
                 objective=result["metrics"][settings["objective"]],
                 constraints=violations, feasible=max(violations) <= 0,
                 metrics={k: v for k, v in result["metrics"].items()
                          if k != "restart_metrics"})
        # Optuna's best_trial raises when all completed trials are infeasible.
        # Keep the best raw objective separate from the best feasible result.
        best_raw = best(
            study, (row for row in study.trials
             if row.state == optuna.trial.TrialState.COMPLETE and row.value is not None),
            key=lambda row: row.value,
        )
        feasible_trials = [
            row for row in study.trials
            if row.state == optuna.trial.TrialState.COMPLETE
            and row.value is not None
            and max(row.user_attrs.get("constraints", [1.0])) <= 0
        ]
        best_feasible = best(study, feasible_trials, key=lambda row: row.value) if feasible_trials else None
        progress(
            "trial_result",
            trial=trial.number,
            value=result["metrics"][settings["objective"]],
            objective=settings["objective"],
            parameters=candidate,
            feasible=max(violations) <= 0,
            best_trial=best_raw.number,
            best_value=best_raw.value,
            best_parameters=best_raw.user_attrs.get("candidate_config", best_raw.params),
            best_feasible_trial=best_feasible.number if best_feasible else None,
            best_feasible_value=best_feasible.value if best_feasible else None,
            best_feasible_parameters=(
                best_feasible.user_attrs.get("candidate_config", best_feasible.params)
                if best_feasible else None
            ),
        )
        optuna.logging.get_logger(__name__).info(
            "Trial %s finished with value %s and parameters %s. "
            "Best trial is %s with value %s; best feasible trial is %s.",
            trial.number, result["metrics"][settings["objective"]], candidate,
            best_raw.number, best_raw.value, best_feasible.number if best_feasible else None,
        )
    return {
        "study": study.study_name,
        "trials": len(study.trials),
        "search_mode": "sample" if dimensional else "verified_candidates",
        "candidates": None if dimensional else len(candidates),
    }


async def validate(config, manifest, root, count=3):
    study = optuna.load_study(
        study_name=Path(root).name,
        storage="sqlite:///" + str(Path(root).resolve() / "optuna.sqlite"),
    )
    finalists = sorted(
        [
            t
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
            and max(t.user_attrs.get("constraints", [1])) <= 0
        ],
        key=lambda t: t.value, reverse=maximize(study),
    )[:count]
    if not finalists:
        raise ValueError("No feasible finalists")
    results = []
    for trial in finalists:
        baseline = await replicate(config, manifest, root, baseline=True, heldout=True)
        result = await replicate(
            config, manifest, root, trial.user_attrs["candidate_config"], heldout=True
        )
        evidence = {"trial": trial.number, "baseline": baseline, "candidate": result}
        if baseline["status"] == result["status"] == "complete":
            evidence["constraints"] = constraints(
                result["metrics"], baseline["metrics"], config["optimization"]
            )
        append(Path(root) / "validation.jsonl", evidence)
        results.append(evidence)
    return results
