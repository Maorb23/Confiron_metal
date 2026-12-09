import asyncio

import pytest

from confiron_metal.adapter import resolve_request
from confiron_metal.benchmark import percentile, waves
from confiron_metal.benchmark.datasets import adapt, held_out
from confiron_metal.benchmark.scorers import gpqa_score
from confiron_metal.cli import effect
from confiron_metal.config import DEFAULTS, identity, merge
from confiron_metal.optimization import constraints, open_study
from confiron_metal.reporting import pareto
from confiron_metal.spaces import DOMAINS, gates, validated_candidates
from confiron_metal.storage import append, classify


def fixture():
    config = merge(
        DEFAULTS,
        {"model": "/tmp/model", "model_revision": "a" * 40, "tokenizer_revision": "a" * 40},
    )
    manifest = {
        "identity": "runtime",
        "model": {"hybrid": False, "gqa": True, "head_dim": 128},
        "hardware": {"chip": "Apple M4 Pro"},
        "parameters": {k: {"accepted": True} for k in DOMAINS},
    }
    return config, manifest


def test_concurrency_identity_and_capacity():
    c, m = fixture()
    assert resolve_request(c, baseline=True)["engine"]["max_num_seqs"] == 1
    first = identity(c, m)
    c["workload"]["concurrency"] = 4
    assert resolve_request(c, baseline=True)["engine"]["max_num_seqs"] == 4
    assert identity(c, m) != first
    assert gates(c, m, {"max_num_seqs": 2})
    c["spaces"]["capacity"] = True
    assert not gates(c, m, {"max_num_seqs": 8})
    c["engine"]["max_num_seqs"] = 8
    assert resolve_request(c)["engine"]["max_num_seqs"] == 8
    assert resolve_request(c, baseline=True)["engine"]["max_num_seqs"] == 4


def test_conditional_space():
    c, m = fixture()
    assert gates(c, m, {"VLLM_METAL_NATIVE_SAMPLING": 1})
    assert gates(c, m, {"VLLM_METAL_GGUF_FAST_QMV": 1})
    assert gates(c, m, {"VLLM_METAL_GDN_LAZY_KERNELS": 1})
    assert gates(c, m, {"VLLM_METAL_DISABLE_NAX": 1})
    assert gates(c, m, {"enable_chunked_prefill": False, "max_num_batched_tokens": 256})
    c["workload"]["prefix"] = "reuse"
    assert not gates(c, m, {"enable_prefix_caching": True})
    assert gates(c, m, {"speculative_config": {"method": "ngram"}, "async_scheduling": True})


def test_normalization_and_effect():
    result = {"status": "complete", "resolved": {"engine": {"block_size": 512}, "env": {}}}
    assert effect({"block_size": 16}, result)[0] == "accepted"
    result["resolved"]["engine"]["block_size"] = 16
    assert effect({"block_size": 16}, result)[0] == "effective"
    c, m = fixture()
    probe = {"candidate": {"block_size": 16}, "status": "effective", "resolved": result["resolved"]}
    assert len(validated_candidates(c, m, [probe, probe])[0]) == 1


def test_wave_concurrency_order():
    async def run():
        active, peak = 0, 0

        async def task(i):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.001 * (5 - i))
            active -= 1
            return i

        assert await waves(list(range(5)), 2, task) == list(range(5))
        assert peak == 2

    asyncio.run(run())


def test_persistence_resume_and_identity_scope(tmp_path):
    c, m = fixture()
    candidates = [{"max_num_batched_tokens": 512}]
    study = open_study(tmp_path, c, candidates)
    t = study.ask()
    t.suggest_categorical("candidate", [0])
    t.set_user_attr("constraints", [0])
    study.tell(t, 1.0)
    assert len(open_study(tmp_path, c, candidates).trials) == 1
    with pytest.raises(ValueError):
        open_study(tmp_path, c, [{"max_num_batched_tokens": 1024}])
    append(tmp_path / "events.jsonl", {"failed": True})
    append(tmp_path / "events.jsonl", {"complete": True})
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2


def test_metrics_constraints_failures():
    assert percentile([1, 2, 3, 4]) == pytest.approx(3.85)
    baseline = {"p95_ttft_s": 1, "p95_tpot_s": 1, "accuracy": 1}
    assert max(constraints(baseline, baseline, DEFAULTS["optimization"])) <= 0
    settings = {**DEFAULTS["optimization"], "accuracy_margin": 0.01}
    assert constraints({**baseline, "accuracy": 0.9}, baseline, settings)[-1] > 0
    assert classify(ValueError("bad config")) == "configuration_error"
    assert classify(RuntimeError("out of memory")) == "oom"
    assert classify(ValueError("Invalid BLOOM model configuration")) == "configuration_error"
    assert classify(TimeoutError()) == "timeout"
    assert classify(RuntimeError("Connection reset")) == "transient_failure"
    assert classify(RuntimeError("segfault")) == "crash"


def test_extracted_accuracy_and_dataset():
    assert gpqa_score("Final answer: A", {"answer": "A"})["accuracy"] == 1
    assert gpqa_score("Final answer: A\nActually B", {"answer": "A"})["accuracy"] == 0
    examples = [
        adapt({"id": i, "messages": [{"role": "user", "content": str(i)}]}, "messages")
        for i in range(8)
    ]
    train, validation = held_out(examples, validation_count=2, seed=3)
    assert not {e.example_id for e in train} & {e.example_id for e in validation}


def test_pareto():
    rows = [
        {"p95_e2e_s": 1, "p95_ttft_s": 2, "p95_tpot_s": 1},
        {"p95_e2e_s": 2, "p95_ttft_s": 3, "p95_tpot_s": 2},
    ]
    assert pareto(rows) == rows[:1]
