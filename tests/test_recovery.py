import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import optuna

import confiron_metal.optimization as optimization
from confiron_metal.config import DEFAULTS, merge
from confiron_metal.storage import append, immutable


def test_incomplete_measurement_has_no_success_statistics(tmp_path, monkeypatch):
    config = merge(DEFAULTS, {"model": "/unused", "_phase": "test"})
    monkeypatch.setattr(optimization, "memory_preflight", lambda *args: {})

    async def collector(path, stop, options):
        await stop.wait()

    @asynccontextmanager
    async def engine(config, request, directory):
        immutable(directory / "resolved.json", request)
        yield "http://unused"

    async def measure(config, url, directory, heldout):
        append(
            directory / "request_failures.jsonl", {"complete": False, "events": ["partial output"]}
        )
        raise TimeoutError("request timed out")

    monkeypatch.setattr(optimization, "collect", collector)
    monkeypatch.setattr(optimization, "engine", engine)
    monkeypatch.setattr(optimization, "measure", measure)
    first = asyncio.run(optimization.evaluate(config, {}, tmp_path))
    assert first["status"] == "failed" and first["failure"] == "timeout"
    assert "metrics" not in first
    assert (tmp_path / "events.jsonl").read_text().count('"status":"failed"') == 1
    assert (
        json.loads((Path(first["attempt"]) / "request_failures.jsonl").read_text())["complete"]
        is False
    )


def test_interrupted_optuna_trial_becomes_fail_on_resume(tmp_path, monkeypatch):
    config = merge(DEFAULTS, {"optimization": {"trials": 1, "repeats": 1}})
    manifest = {
        "model": {},
        "parameters": {"max_num_batched_tokens": {"accepted": True}},
        "hardware": {"chip": "Apple M4"},
    }
    candidate = {"max_num_batched_tokens": 256}
    resolved = {"engine": candidate, "env": {}}
    append(
        tmp_path / "probes.jsonl",
        {"candidate": candidate, "status": "effective", "resolved": resolved},
    )
    study = optimization.open_study(tmp_path, config, [candidate])
    study.ask()
    metrics = {"p95_e2e_s": 1.0, "p95_ttft_s": 1.0, "p95_tpot_s": 1.0, "accuracy": None}

    async def replicate(config, manifest, root, candidate=None, baseline=False, **kwargs):
        return {
            "status": "complete",
            "metrics": metrics,
            "replicas": [{"resolved": {"engine": {"max_num_batched_tokens": 512}, "env": {}}}],
        }

    monkeypatch.setattr(optimization, "replicate", replicate)
    asyncio.run(optimization.optimize(config, manifest, tmp_path))
    trials = study.get_trials()
    assert trials[0].state == optuna.trial.TrialState.FAIL
    assert trials[1].state == optuna.trial.TrialState.COMPLETE


def test_memory_admission_waits_for_release(tmp_path, monkeypatch):
    from confiron_metal.adapter import MemoryAdmissionError

    calls = []

    def preflight(*args):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryAdmissionError("Temporary memory pressure")
        return {"available_bytes": 123}

    monkeypatch.setattr(optimization, "memory_preflight", preflight)
    result = asyncio.run(optimization.admit_memory(DEFAULTS, {}, {}, tmp_path))
    assert result == {"available_bytes": 123}
    assert len(calls) == 2
    assert len((tmp_path / "memory_waits.jsonl").read_text().splitlines()) == 1


def test_memory_admission_deadline_is_transient(tmp_path, monkeypatch):
    import pytest

    from confiron_metal.adapter import MemoryAdmissionError
    from confiron_metal.storage import classify

    def preflight(*args):
        raise MemoryAdmissionError("Temporary memory pressure")

    monkeypatch.setattr(optimization, "memory_preflight", preflight)
    with pytest.raises(MemoryAdmissionError) as caught:
        asyncio.run(optimization.admit_memory({"memory_settle_timeout_s": 0}, {}, {}, tmp_path))
    assert classify(caught.value) == "transient_failure"
