"""Provisional domains; only locally verified effective candidates enter studies."""

from itertools import product
from math import prod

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


def selected_candidates(config):
    """Check selected dimensions and optionally expand a finite candidate list."""
    selection = config.get("search_space")
    if selection is None:
        return None  # Preserve the original provisional-domain discovery behavior.
    if not isinstance(selection, dict) or set(selection) - {
        "parameters",
        "mode",
        "candidates",
        "max_candidates",
        "include_advanced",
    }:
        raise ValueError("Invalid search_space fields")
    parameters = selection.get("parameters", {})
    mode = selection.get("mode", "single")
    explicit = selection.get("candidates", [])
    limit = selection.get("max_candidates", 256)
    if mode not in {"single", "grid", "sample"}:
        raise ValueError("search_space.mode must be single, grid or sample")
    if type(limit) is not int or not 1 <= limit <= 10000:
        raise ValueError("search_space.max_candidates must be between 1 and 10000")
    if not isinstance(parameters, dict) or not isinstance(explicit, list):
        raise ValueError("Search parameters must be an object and candidates a list")

    def validate_value(name, value):
        if name not in DOMAINS:
            raise ValueError(f"Unknown search parameter: {name}")
        if name == "max_num_seqs":
            valid = type(value) is int and value > 0
        elif name in {
            "max_num_batched_tokens", "block_size",
            "MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER",
        }:
            valid = (name == "MLX_MAX_MB_PER_BUFFER" and value is None) or (
                type(value) is int and value > 0
            )
        elif name == "gpu_memory_utilization":
            valid = type(value) in {int, float} and 0 < value < 1
        else:
            valid = any(type(value) is type(v) and value == v for v in DOMAINS[name])
        if not valid:
            raise ValueError(f"{name}: value {value!r} outside provisional domain")

    for name, values in parameters.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name}: select a nonempty list of values")
        for value in values:
            validate_value(name, value)
    for candidate in explicit:
        if not isinstance(candidate, dict) or not candidate:
            raise ValueError("Explicit search candidates must be nonempty objects")
        for name, value in candidate.items():
            if name in {"additional_config", "speculative_config"}:
                if not isinstance(value, dict):
                    raise ValueError(f"{name} must be an object")
            else:
                validate_value(name, value)
    if mode == "sample":
        if explicit:
            raise ValueError("Use grid/single mode for explicit complete candidates")
        return []  # Sample dimensions per trial; never enumerate the Cartesian product.
    count = (
        (prod(map(len, parameters.values())) if parameters else 0)
        if mode == "grid"
        else sum(map(len, parameters.values()))
    )
    if count + len(explicit) > limit:
        raise ValueError(f"Selected search space exceeds max_candidates={limit}")
    candidates = (
        [dict(zip(parameters, values)) for values in product(*parameters.values())]
        if mode == "grid" and parameters
        else [{name: value} for name, values in parameters.items() for value in values]
    )
    unique = {digest(c): c for c in candidates + explicit}
    return list(unique.values())


def provisional(config, manifest):
    selected = selected_candidates(config)
    if selected is not None:
        selection = config["search_space"]
        if selection.get("mode") == "sample":
            # A compact value catalog for doctor, not a Cartesian candidate list.
            return [
                {name: value}
                for name, values in selection.get("parameters", {}).items()
                for value in values
            ] + (advanced(config, manifest) if selection.get("include_advanced", True) else [])
        candidates = selected + (
            advanced(config, manifest) if selection.get("include_advanced", True) else []
        )
        if len(candidates) > selection.get("max_candidates", 256):
            raise ValueError("Selected space including advanced candidates exceeds max_candidates")
        return list({digest(candidate): candidate for candidate in candidates}.values())
    c = config["workload"]["concurrency"]
    domains = {
        **DOMAINS,
        "max_num_seqs": [c, 2 * c, 4 * c] if config["spaces"]["capacity"] else [c],
    }
    return [{k: v} for k, values in domains.items() for v in values] + advanced(config, manifest)


def sample_candidate(trial, config, manifest):
    """Suggest enabled dimensions directly; check compatibility before engine launch."""
    selection = config["search_space"]
    forced = {}
    branches = advanced(config, manifest) if selection.get("include_advanced", True) else []
    if branches:
        branch = trial.suggest_categorical("advanced_branch", ["base", "advanced"])
        if branch == "advanced":
            choice = trial.suggest_categorical("advanced_candidate", list(range(len(branches))))
            forced = branches[choice]
    return {
        **{
            name: trial.suggest_categorical(name, values)
            for name, values in selection.get("parameters", {}).items()
            if name not in forced
        },
        **forced,
    }


def canonical_resolved(resolved):
    # Keep effective scheduler/cache settings, normalized environment and advanced configs.
    return {k: resolved[k] for k in ("engine", "env")}


def validated_candidates(config, manifest, probes, baseline_resolved=None):
    """Full configurations, validated as combinations; never Cartesian-compose witnesses."""
    accepted, excluded, seen = [], [], set()
    if baseline_resolved is not None:
        seen.add(digest(canonical_resolved(baseline_resolved)))
    allowed = (
        {digest(c) for c in provisional(config, manifest)}
        if config.get("search_space") is not None
        else None
    )
    for probe in probes:
        candidate = probe["candidate"]
        reasons = []
        if allowed is not None and digest(candidate) not in allowed:
            reasons.append("candidate outside selected search_space")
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
