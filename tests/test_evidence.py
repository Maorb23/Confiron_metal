import json

import pytest

from confiron_metal.benchmark.datasets import FrozenManifest, Sampling, adapt, freeze
from confiron_metal.benchmark.runtime import Generation
from confiron_metal.benchmark.scorers import extraction_score
from confiron_metal.cli import effect
from confiron_metal.config import DEFAULTS, merge
from confiron_metal.spaces import advanced, gates


def test_frozen_manifest_roundtrip_and_reference_tampering(tmp_path):
    examples = [
        adapt(
            {
                "id": str(i),
                "messages": [
                    {"role": "user", "content": f"Question {i}"},
                    {"role": "assistant", "content": "secret target"},
                ],
            },
            "messages",
        )
        for i in range(2)
    ]
    manifest = freeze(
        examples,
        dataset_id="local-fixture",
        revision="a" * 40,
        source_format="messages",
        split="train",
        generation=Generation(),
        sampling=Sampling(count=2),
        model="local-model",
        model_revision="b" * 40,
        tokenizer_revision="b" * 40,
        evaluation={"scorer": "conversation"},
    )
    directory = manifest.save(tmp_path)
    assert FrozenManifest.load(directory).signature == manifest.signature
    assert "secret target" not in manifest.document_json
    changed = json.loads(manifest.references_json)
    changed["0"]["target"] = "changed"
    with pytest.raises(ValueError, match="reference hash"):
        FrozenManifest(manifest.document_json, json.dumps(changed)).verify()


def test_advanced_domains_and_mla_exclusion():
    config = merge(
        DEFAULTS,
        {
            "spaces": {"turboquant": True, "speculative": True},
            "optimization": {"accuracy_margin": 0.0},
        },
    )
    manifest = {
        "model": {"head_dim": 128, "mla": False},
        "hardware": {"chip": "Apple M4"},
        "parameters": {
            name: {"accepted": True}
            for name in (
                "additional_config",
                "speculative_config",
                "async_scheduling",
                "VLLM_METAL_DECODE_PIPELINE",
            )
        },
    }
    candidates = advanced(config, manifest)
    pairs = [c for c in candidates if "additional_config" in c]
    specs = [c for c in candidates if "speculative_config" in c]
    assert len(pairs) == 6
    assert {c["speculative_config"]["num_speculative_tokens"] for c in specs} == {1, 2, 3, 5}
    assert all(not gates(config, manifest, c) for c in candidates)
    manifest["model"]["mla"] = True
    assert all("additional_config" not in c for c in advanced(config, manifest))
    assert gates(config, manifest, pairs[0])


def test_extraction_type_strictness_and_duplicate_key_rejection():
    reference = {
        "expected": {"sum": 5},
        "schema": {
            "type": "object",
            "properties": {"sum": {"type": "integer"}},
            "required": ["sum"],
        },
    }
    assert extraction_score('{"sum":5}', reference)["field_accuracy"] == 1
    assert extraction_score('{"sum":"5"}', reference)["field_accuracy"] == 0
    assert extraction_score('{"sum":5,"sum":6}', reference)["json_validity"] == 0


def test_proposer_construction_does_not_prove_execution():
    candidate = {"speculative_config": {"method": "ngram"}}
    evidence = {
        "status": "complete",
        "resolved": {"engine": {}, "env": {}},
        "metrics": {"accuracy": 1.0},
        "dispatch": [
            {"module": "v1/ngram_proposer.py", "function": "build", "result": "NgramProposer"}
        ],
    }
    assert effect(candidate, evidence)[0] == "accepted"
    evidence["dispatch"].append(
        {"module": "v1/ngram_proposer.py", "function": "propose", "proposed_tokens": 2}
    )
    assert effect(candidate, evidence)[0] == "effective"
