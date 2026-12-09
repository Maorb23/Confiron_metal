"""Provisional domains; only locally verified effective candidates enter studies."""

from itertools import product

from ..benchmark.datasets import digest

DOMAINS = {
    "max_num_seqs": [1, 2, 4, 8],
    "max_num_batched_tokens": [256, 512, 1024, 2048, 4096, 8192],
    "gpu_memory_utilization": [0.65, 0.75, 0.85, 0.92],
    "enable_prefix_caching": [True, False],
    "enable_chunked_prefill": [True, False],
    "async_scheduling": [True, False],
    "block_size": [16, 32, 64],
    "VLLM_METAL_DECODE_PIPELINE": [0, 1],
    "VLLM_METAL_COMPILED_MLP": [0, 1],
    "VLLM_METAL_DISABLE_GQA_DECODE": [0, 1],
    "MLX_MAX_OPS_PER_BUFFER": [256, 512, 1024, 2000, 4096],
    "MLX_MAX_MB_PER_BUFFER": [None, 256, 512, 1024, 2000],
    "VLLM_METAL_GDN_LAZY_KERNELS": [0, 1],
    "VLLM_METAL_NATIVE_SAMPLING": [0, 1],
    "VLLM_METAL_DISABLE_NAX": [0, 1],
    "VLLM_METAL_NAX_GQA_PREFILL": [0, 1],
    "VLLM_METAL_GGUF_FAST_QMV": [0, 1],
    "VLLM_METAL_MLA_KERNEL": [0, 1],
}
ENV_KEYS = {k for k in DOMAINS if k.isupper()}


def gates(config, manifest, candidate):
    """Return reasons, including unproven eligibility; fail closed."""
    reasons = []
    model = manifest["model"]
    engine = {**config["engine"], **{k: v for k, v in candidate.items() if k not in ENV_KEYS}}
    env = {**config["env"], **{k: v for k, v in candidate.items() if k in ENV_KEYS}}
    c = config["workload"]["concurrency"]
    capacity = engine.get("max_num_seqs", c)
    if capacity < c:
        reasons.append("sequence capacity below client concurrency")
    if "max_num_seqs" in candidate and not config["spaces"]["capacity"] and capacity != c:
        reasons.append("capacity search disabled")
    batch = engine.get("max_num_batched_tokens", 8192)
    if batch < capacity:
        reasons.append("token budget below sequence capacity")
    if engine.get("enable_chunked_prefill") is False and batch < config["context"]:
        reasons.append("unchunked prefill needs budget >= context")
    if "enable_prefix_caching" in candidate and config["workload"]["prefix"] != "reuse":
        reasons.append("prefix caching requires explicit reuse workload")
    for name in candidate:
        evidence = manifest["parameters"].get(name, {})
        if not evidence.get("schema_or_source_detected", evidence.get("accepted")):
            reasons.append(f"{name}: not found in installed schema/source")
    if "VLLM_METAL_GGUF_FAST_QMV" in candidate:
        reasons.append(
            "GGUF_FAST_QMV absent in inspected 0.33.0; explicit version re-verification required"
        )
    if "VLLM_METAL_GDN_LAZY_KERNELS" in candidate and not model.get("gdn"):
        reasons.append("GDN model required")
    if "VLLM_METAL_NATIVE_SAMPLING" in candidate and config["generation"]["temperature"] == 0:
        reasons.append("native sampling inactive for greedy generation")
    if "VLLM_METAL_MLA_KERNEL" in candidate and not (
        model.get("mla")
        and model.get("kv_lora_rank") == 512
        and model.get("qk_rope_head_dim") == 64
        and model.get("dtype") in {"float16", "bfloat16"}
        and engine.get("block_size", 16) in {16, 32}
    ):
        reasons.append("MLA specialization/dtype/block eligibility not established")
    if any(k in candidate for k in ("VLLM_METAL_DISABLE_NAX", "VLLM_METAL_NAX_GQA_PREFILL")):
        if "M5" not in manifest["hardware"].get("chip", "") or model.get("head_dim") not in {
            128,
            256,
        }:
            reasons.append("NAX chip/head geometry not eligible")
    if "VLLM_METAL_NAX_GQA_PREFILL" in candidate:
        if env.get("VLLM_METAL_DISABLE_NAX", 0) == 1 or c != 1 or not model.get("gqa"):
            reasons.append("grouped NAX requires enabled NAX and single-sequence GQA")
    if "VLLM_METAL_DISABLE_GQA_DECODE" in candidate:
        # Context thresholds depend on geometry and installed kernel. Require probe witness too.
        if not model.get("gqa") or config["context"] < 256:
            reasons.append("GQA decode geometry/context ineligible")
    spec = engine.get("speculative_config")
    additional = engine.get("additional_config") or {}
    if additional.get("turboquant"):
        if not config["spaces"]["turboquant"]:
            reasons.append("TurboQuant branch is opt-in")
        if model.get("mla") or model.get("head_dim") not in {64, 128, 256, 512}:
            reasons.append("TurboQuant architecture/head dimension ineligible")
        if additional.get("k_quant") not in {"q8_0", "q5_0", "q4_0"} or additional.get(
            "v_quant"
        ) not in {"q3_0", "q4_0"}:
            reasons.append("TurboQuant pair outside canonical validated space")
        if config["optimization"]["accuracy_margin"] is None:
            reasons.append("TurboQuant requires an accuracy non-inferiority constraint")
    if spec:
        if not config["spaces"]["speculative"]:
            reasons.append("speculation branch is opt-in")
        if config["optimization"]["accuracy_margin"] is None:
            reasons.append("speculation requires an accuracy non-inferiority constraint")
        if spec.get("num_speculative_tokens") not in {1, 2, 3, 5}:
            reasons.append("speculative width outside provisional space")
        if (
            engine.get("async_scheduling") is not False
            or env.get("VLLM_METAL_DECODE_PIPELINE", 0) != 0
        ):
            reasons.append("speculation requires synchronous scheduling and decode pipeline off")
        if model.get("hybrid") and (
            spec.get("method") != "ngram"
            or not model.get("gdn")
            or env.get("VLLM_METAL_GDN_LAZY_KERNELS", 1) != 1
        ):
            reasons.append("hybrid speculation requires ngram and lazy GDN")
    return reasons


def advanced(config, manifest):
    result = []
    model = manifest["model"]
    if (
        config["spaces"]["turboquant"]
        and not model.get("mla")
        and model.get("head_dim") in {64, 128, 256, 512}
    ):
        for k, v in product(["q8_0", "q5_0", "q4_0"], ["q3_0", "q4_0"]):
            result.append({"additional_config": {"turboquant": True, "k_quant": k, "v_quant": v}})
    if config["spaces"]["speculative"]:
        for width in [1, 2, 3, 5]:
            result.append(
                {
                    "speculative_config": {
                        "method": "ngram",
                        "num_speculative_tokens": width,
                        "prompt_lookup_min": 1,
                        "prompt_lookup_max": 5,
                    },
                    "async_scheduling": False,
                    "VLLM_METAL_DECODE_PIPELINE": 0,
                }
            )
        # Draft and MTP entries must be explicit immutable model pairs, never guessed.
        for spec in config["spaces"].get("verified_model_pairs", []):
            if not spec.get("model") or not spec.get("revision"):
                raise ValueError("Draft/MTP configurations require pinned model pairs")
            from ..benchmark.datasets import pinned_revision

            pinned_revision(spec["revision"])
            for width in [1, 2, 3, 5]:
                result.append(
                    {
                        "speculative_config": {**spec, "num_speculative_tokens": width},
                        "async_scheduling": False,
                        "VLLM_METAL_DECODE_PIPELINE": 0,
                    }
                )
    return result


def provisional(config, manifest):
    c = config["workload"]["concurrency"]
    domains = {
        **DOMAINS,
        "max_num_seqs": [c, 2 * c, 4 * c] if config["spaces"]["capacity"] else [c],
    }
    return [{k: v} for k, values in domains.items() for v in values] + advanced(config, manifest)


def canonical_resolved(resolved):
    # Keep effective scheduler/cache settings, normalized environment and advanced configs.
    return {k: resolved[k] for k in ("engine", "env")}


def validated_candidates(config, manifest, probes, baseline_resolved=None):
    """Full configurations, validated as combinations; never Cartesian-compose witnesses."""
    accepted, excluded, seen = [], [], set()
    if baseline_resolved is not None:
        seen.add(digest(canonical_resolved(baseline_resolved)))
    for probe in probes:
        candidate = probe["candidate"]
        reasons = gates(config, manifest, candidate)
        if probe.get("status") != "effective":
            reasons.append("execution effect not established")
        if reasons:
            excluded.append(
                {"candidate": candidate, "reasons": reasons, "probe": probe.get("attempt")}
            )
            continue
        key = digest(canonical_resolved(probe["resolved"]))
        if key not in seen:
            accepted.append(candidate)
            seen.add(key)
        else:
            excluded.append(
                {
                    "candidate": candidate,
                    "reasons": ["redundant after effective configuration normalization"],
                    "probe": probe.get("attempt"),
                }
            )
    return accepted, excluded
