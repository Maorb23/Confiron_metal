"""Serial orchestration, independent restart replication and scoped Optuna state."""

import asyncio
import json
import statistics
from pathlib import Path

import optuna

from ..adapter import MemoryAdmissionError, engine, memory_preflight, resolve_request
from ..benchmark import measure
from ..benchmark.datasets import digest
from ..spaces import validated_candidates
from ..storage import append, attempt, classify, immutable
from ..telemetry import collect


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
            worker = json.loads((directory / "worker.jsonl").read_text().splitlines()[-1])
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
            json.loads(line) for line in (directory / "dispatch.jsonl").read_text().splitlines()
        ]
    immutable(directory / "result.json", result)
    append(Path(root) / "events.jsonl", result)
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


def open_study(root, config, candidates):
    settings = config["optimization"]
    if settings["sampler"] == "random":
        sampler = optuna.samplers.RandomSampler(seed=config["seed"])
    else:
        sampler = optuna.samplers.TPESampler(
            seed=config["seed"],
            n_startup_trials=settings["startup_trials"],
            constraints_func=trial_constraints,
        )
    # Distribution is a fixed list of validated full configurations, including conditional branches.
    immutable(Path(root) / "candidate_set.json", candidates)
    return optuna.create_study(
        study_name=Path(root).name,
        direction="minimize",
        sampler=sampler,
        storage="sqlite:///" + str(Path(root).resolve() / "optuna.sqlite"),
        load_if_exists=True,
    )


async def optimize(config, manifest, root):
    probes = (
        [json.loads(x) for x in (Path(root) / "probes.jsonl").read_text().splitlines()]
        if (Path(root) / "probes.jsonl").exists()
        else []
    )
    baseline = await replicate(config, manifest, root, baseline=True)
    if baseline["status"] != "complete":
        raise RuntimeError("Baseline failed; inspect append-only evidence")
    candidates, excluded = validated_candidates(
        config, manifest, probes, baseline["replicas"][0]["resolved"]
    )
    for item in excluded:
        append(Path(root) / "exclusions.jsonl", item)
    if not candidates:
        raise ValueError("No effective locally probed candidates. Run doctor --probe first.")
    study = open_study(root, config, candidates)
    # Recover interrupted work explicitly; never count running or failed trials as successes.
    for old in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(old.number, state=optuna.trial.TrialState.FAIL)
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
    for index in range(settings["trials"]):
        if index and index % settings["baseline_interval"] == 0:
            fresh = await replicate(config, manifest, root, baseline=True)
            if fresh["status"] != "complete":
                raise RuntimeError("Interleaved baseline failed")
            baseline = fresh
        trial = study.ask()
        if settings["sampler"] == "botorch" and len(completed_ids) >= settings["startup_trials"]:
            from .botorch import propose

            choice = propose(study, candidates, config["seed"] + trial.number)
            trial.suggest_categorical("candidate", list(range(len(candidates))))
            trial.set_user_attr("acquisition_candidate", choice)
        else:
            choice = trial.suggest_categorical("candidate", list(range(len(candidates))))
        candidate = candidates[choice]
        trial.set_user_attr("candidate_config", candidate)
        effective_id = digest(candidate)
        trial.set_user_attr("effective_id", effective_id)
        if effective_id in completed_ids or effective_id in rejected_ids:
            trial.set_user_attr(
                "skip", "duplicate or rejected effective configuration within this experiment"
            )
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            continue
        result = await replicate(config, manifest, root, candidate)
        trial.set_user_attr("evidence", result)
        if result["status"] != "complete":
            trial.set_user_attr("failure", result["failure"])
            if result["failure"] in {"configuration_error", "oom"}:
                rejected_ids.add(effective_id)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        violations = constraints(result["metrics"], baseline["metrics"], settings)
        trial.set_user_attr("constraints", violations)
        if settings["accuracy_margin"] is not None and violations[-1] > 0:
            trial.set_user_attr("failure", "accuracy_failure")
        trial.set_user_attr("baseline_metrics", baseline["metrics"])
        study.tell(trial, result["metrics"][settings["objective"]])
        completed_ids.add(effective_id)
    return {"study": study.study_name, "trials": len(study.trials), "candidates": len(candidates)}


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
        key=lambda t: t.value,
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
