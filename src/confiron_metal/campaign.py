"""Terminal campaign configuration and saved-study inspection."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

from .benchmark.datasets import digest
from .config import load, merge, pinned_revision
from .storage import immutable


def settings_file(path):
    path = Path(path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location("metal_experiment_settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_parameters(settings, concurrency):
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    parameters = copy.deepcopy({
        **settings.BASE_SPACES[1 if concurrency == 1 else 128]["vllm_metal"],
        **settings.EXPANDED_CHOICES["vllm_metal"],
        **settings.EXTRA_SPACES["vllm_metal"],
    })
    if concurrency == 1:
        parameters.pop("max_num_seqs", None)
    elif "max_num_seqs" in parameters:
        parameters["max_num_seqs"] = [v for v in parameters["max_num_seqs"] if v >= concurrency]
    for name, choices in parameters.items():
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{name} needs a nonempty list of choices")
    return parameters


def select_requests(source, count, label, output, gpqa_config=None, instruction=None):
    if type(count) is not int or count < 1:
        raise ValueError("Request count must be a positive integer")
    rows = [json.loads(line) for line in Path(source).read_text(encoding="utf-8").split("\n") if line.strip()]
    if count > len(rows):
        raise ValueError(f"{label}: requested {count}, but only {len(rows)} available")
    selected = rows[:count]
    if gpqa_config is not None and instruction is not None:
        from .benchmark.gpqa import rewrite_gpqa_rows
        selected = rewrite_gpqa_rows(selected, gpqa_config, instruction)
    signature = digest(selected)
    path = Path(output) / "selected-workloads" / f"{label}-{signature}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing workload differs: {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return str(path.resolve()), signature


def model_metadata(settings):
    path = Path(settings.MODEL_PATH).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"Model must be a local directory: {path}")
    for revision in (settings.MODEL_REVISION, settings.TOKENIZER_REVISION):
        pinned_revision(revision)
    metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return path, {key: metadata.get(key) for key in ("model_type", "quantization", "quantization_config")}


def prepare_config(settings, concurrency):
    from .spaces import ENV_KEYS
    model, metadata = model_metadata(settings)
    parameters = active_parameters(settings, concurrency)
    if settings.DATASET not in {"sharegpt", "gpqa"}:
        raise ValueError("DATASET must be sharegpt or gpqa")
    gpqa = settings.DATASET == "gpqa"
    selected_base = settings.GPQA_CONFIG if gpqa else settings.SHAREGPT_CONFIG
    setting = "GPQA_CONFIG" if gpqa else "SHAREGPT_CONFIG"
    if selected_base is None:
        raise ValueError(f"Prepare {settings.DATASET} first and set {setting} to the printed config path")
    selected_base = Path(selected_base).expanduser()
    if not selected_base.is_file():
        raise FileNotFoundError(f"{setting} does not point to a prepared config: {selected_base}")
    base = copy.deepcopy(load(selected_base, concurrency))
    counts = settings.GPQA_REQUESTS_PER_CONCURRENCY if gpqa else settings.REQUESTS_PER_CONCURRENCY
    heldout = settings.GPQA_HELDOUT_REQUESTS_PER_CONCURRENCY if gpqa else settings.HELDOUT_REQUESTS_PER_CONCURRENCY
    if concurrency not in counts or concurrency not in heldout:
        raise ValueError(f"Define both request counts for concurrency={concurrency}")
    for name in parameters:
        base["env" if name in ENV_KEYS else "engine"].pop(name, None)
    base["engine"].pop("max_num_seqs", None)
    config = merge(base, {
        "model": str(model), "model_revision": settings.MODEL_REVISION,
        "tokenizer_revision": settings.TOKENIZER_REVISION, "context": settings.CONTEXT_LENGTH,
        "baseline_gpu_memory_utilization": settings.BASELINE_GPU_MEMORY_UTILIZATION,
        "campaign_tag": getattr(settings, "CAMPAIGN_TAG", "notebook-dimensional-search-v1"),
        "search_space": {"mode": "sample", "parameters": parameters,
                         "include_advanced": settings.ENABLE_TURBOQUANT or settings.ENABLE_SPECULATIVE},
        "spaces": {"capacity": "max_num_seqs" in parameters, "turboquant": settings.ENABLE_TURBOQUANT,
                   "speculative": settings.ENABLE_SPECULATIVE},
        "workload": {"concurrency": concurrency, "prefix": settings.PREFIX_MODE},
        "optimization": {"sampler": settings.SAMPLER, "trials": settings.TRIALS,
                         "startup_trials": settings.STARTUP_TRIALS, "repeats": settings.REPEATS,
                         "accuracy_margin": settings.ACCURACY_MARGIN, "objective": settings.OBJECTIVE,
                         "ttft_regression": settings.TTFT_REGRESSION, "tpot_regression": settings.TPOT_REGRESSION,
                         "baseline_interval": settings.BASELINE_INTERVAL},
        "chat_template_kwargs": {"enable_thinking": settings.THINKING},
        "wandb": {"enabled": settings.WANDB_ENABLED, "project": settings.WANDB_PROJECT,
                  "entity": settings.WANDB_ENTITY, "mode": settings.WANDB_MODE,
                  "group": settings.WANDB_GROUP or getattr(settings, "CAMPAIGN_TAG", None),
                  "name": settings.WANDB_RUN_NAME},
        "telemetry": copy.deepcopy(settings.TELEMETRY),
    })
    if settings.MAX_OUTPUT_TOKENS is not None:
        config["generation"]["max_tokens"] = settings.MAX_OUTPUT_TOKENS
    if settings.WARMUP_WAVES is not None:
        config["workload"]["warmup"] = settings.WARMUP_WAVES
    for key, count, label in (("dataset", counts[concurrency], "train"), ("heldout", heldout[concurrency], "heldout")):
        config[key], config[key + "_sha256"] = select_requests(
            config[key], count, label, settings.OUTPUT, config if gpqa else None, settings.GPQA_ANSWER_INSTRUCTION)
    if gpqa and settings.GPQA_ANSWER_INSTRUCTION is not None:
        config["gpqa_answer_instruction"] = settings.GPQA_ANSWER_INSTRUCTION.strip()
    path = Path(settings.OUTPUT) / "notebook-configs" / f"{digest(config)}.json"
    immutable(path, config)
    load(path, concurrency)  # Validate overrides before launching a subprocess.
    print(json.dumps({"model": str(model), "model_revision": settings.MODEL_REVISION,
        "tokenizer_revision": settings.TOKENIZER_REVISION, "model_metadata": metadata,
        "dataset": settings.DATASET, "prepared_config": str(selected_base),
        "requests": counts[concurrency], "heldout_requests": heldout[concurrency],
        "concurrency": concurrency, "generation": config["generation"],
        "thinking": settings.THINKING, "warmup_waves": config["workload"]["warmup"],
        "baseline_gpu_memory_utilization": settings.BASELINE_GPU_MEMORY_UTILIZATION,
        "baseline_interval": settings.BASELINE_INTERVAL, "repeats": settings.REPEATS,
        "campaign_tag": config["campaign_tag"], "sampler": settings.SAMPLER,
        "trials": settings.TRIALS, "startup_trials": settings.STARTUP_TRIALS,
        "search_parameters": parameters,
        "wandb": config["wandb"], "config": str(path)}, indent=2), flush=True)
    return path


def run_cli(settings, command, concurrency, config, extra=()):
    args = [sys.executable, "-u", "-m", "confiron_metal.cli", command,
            "--config", str(config), "--output", str(settings.OUTPUT),
            "--concurrency", str(concurrency), *extra]
    print("Running:", shlex.join(args), flush=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    process = subprocess.Popen(args, cwd=settings.ROOT, env=env, start_new_session=True)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        # asyncio.run handles SIGINT by cancelling the task, allowing engine cleanup.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            import psutil
            try:
                children = psutil.Process(process.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            for child in reversed(children):
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, args)


def read_study(path):
    import optuna

    from .objectives import best
    root = Path(path).expanduser().resolve()
    if not (root / "optuna.sqlite").is_file():
        raise FileNotFoundError(root / "optuna.sqlite")
    study = optuna.load_study(study_name=root.name, storage="sqlite:///" + str(root / "optuna.sqlite"))
    rows = []
    for trial in study.trials:
        attrs = trial.user_attrs
        evidence = attrs.get("evidence", {})
        constraints = attrs.get("constraints")
        rows.append({"trial": trial.number, "state": trial.state.name, "objective": trial.value,
                     "constraints": constraints, "feasible": max(constraints) <= 0 if constraints else None,
                     "metrics": evidence.get("metrics", {}), "baseline": attrs.get("baseline_metrics", {}),
                     "parameters": attrs.get("candidate_config", trial.params),
                     "reason": attrs.get("skip") or attrs.get("failure") or evidence.get("error")})
    feasible = [r for r in rows if r["state"] == "COMPLETE" and r["feasible"] and r["objective"] is not None]
    return {"study": str(root), "best_feasible": best(study, feasible, key=lambda r: r["objective"]) if feasible else None,
            "trials": rows}


# Explicit flags override --set, which overrides the Python settings file.
OVERRIDE_FLAGS = {
    "campaign_tag": "CAMPAIGN_TAG", "wandb_run_name": "WANDB_RUN_NAME",
    "wandb_project": "WANDB_PROJECT", "wandb_entity": "WANDB_ENTITY",
    "wandb_group": "WANDB_GROUP", "wandb_mode": "WANDB_MODE",
    "wandb_enabled": "WANDB_ENABLED", "dataset": "DATASET",
    "gpqa_config": "GPQA_CONFIG", "sharegpt_config": "SHAREGPT_CONFIG",
    "model_path": "MODEL_PATH", "model_revision": "MODEL_REVISION",
    "tokenizer_revision": "TOKENIZER_REVISION", "context_length": "CONTEXT_LENGTH",
    "output": "OUTPUT", "sampler": "SAMPLER", "trials": "TRIALS",
    "startup_trials": "STARTUP_TRIALS", "repeats": "REPEATS",
    "baseline_interval": "BASELINE_INTERVAL",
    "baseline_gpu_memory_utilization": "BASELINE_GPU_MEMORY_UTILIZATION",
    "objective": "OBJECTIVE", "accuracy_margin": "ACCURACY_MARGIN",
    "ttft_regression": "TTFT_REGRESSION", "tpot_regression": "TPOT_REGRESSION",
    "max_output_tokens": "MAX_OUTPUT_TOKENS", "warmup_waves": "WARMUP_WAVES",
    "thinking": "THINKING", "gpqa_answer_instruction": "GPQA_ANSWER_INSTRUCTION",
    "prefix_mode": "PREFIX_MODE", "finalists": "FINALISTS",
}
PATH_SETTINGS = {"ROOT", "OUTPUT", "MODEL_PATH", "GPQA_CONFIG", "SHAREGPT_CONFIG"}


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def nullable_float(value):
    if value.lower() in {"none", "null"}:
        return None
    return float(value)


def json_assignment(value):
    name, separator, raw = value.partition("=")
    if not separator or not name.strip():
        raise ValueError("Expected NAME=JSON, for example TRIALS=20")
    def reject_constant(token):
        raise ValueError(f"Invalid JSON constant: {token}")

    try:
        parsed = json.loads(raw, parse_constant=reject_constant)
    except ValueError as error:
        raise ValueError(f"Invalid JSON for {name}: {error}") from error
    return name.strip(), parsed


def add_overrides(parser):
    group = parser.add_argument_group("experiment overrides (settings file remains unchanged)")
    options = {"default": argparse.SUPPRESS}
    for flag in ("campaign-tag", "wandb-run-name", "wandb-project", "wandb-entity", "wandb-group",
                 "model-revision", "tokenizer-revision", "gpqa-answer-instruction"):
        group.add_argument("--" + flag, **options)
    for flag in ("gpqa-config", "sharegpt-config", "model-path", "output"):
        group.add_argument("--" + flag, type=Path, **options)
    group.add_argument("--dataset", choices=["sharegpt", "gpqa"], **options)
    group.add_argument("--sampler", choices=["random", "tpe", "gp", "botorch"], **options)
    group.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], **options)
    group.add_argument("--prefix-mode", choices=["fresh", "reuse"], **options)
    from .objectives import OBJECTIVES
    group.add_argument("--objective", choices=list(OBJECTIVES), **options)
    for flag in ("trials", "startup-trials", "repeats", "baseline-interval", "context-length",
                 "max-output-tokens", "warmup-waves", "requests", "heldout-requests", "finalists"):
        group.add_argument("--" + flag, type=positive_int, **options)
    for flag in ("accuracy-margin", "baseline-gpu-memory-utilization"):
        group.add_argument("--" + flag, type=nullable_float, **options)
    for flag in ("ttft-regression", "tpot-regression"):
        group.add_argument("--" + flag, type=float, **options)
    for flag in ("thinking", "wandb-enabled"):
        group.add_argument("--" + flag, action=argparse.BooleanOptionalAction, **options)
    group.add_argument("--set", dest="setting_overrides", action="append", default=[],
                       metavar="SETTING=JSON", help="Override an exposed uppercase setting; repeatable")
    group.add_argument("--param", dest="parameter_overrides", action="append", default=[],
                       metavar="NAME=JSON_LIST", help="Override named search choices; repeatable")


def apply_overrides(settings, args):
    from .spaces import DOMAINS

    for item in args.setting_overrides:
        name, value = json_assignment(item)
        if not name.isupper() or not hasattr(settings, name):
            raise ValueError(f"Unknown experiment setting: {name}")
        if name in PATH_SETTINGS and value is not None:
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a path string or null")
            value = Path(value).expanduser()
        # Per-concurrency count maps use integer keys in Python settings.
        if name.endswith("REQUESTS_PER_CONCURRENCY"):
            if not isinstance(value, dict):
                raise ValueError(f"{name} must be an object mapping concurrency to request count")
            value = {int(key): count for key, count in value.items()}
        setattr(settings, name, value)
        # Replacing these list variables must also update the base dictionary references.
        if name in {"PREFILL_BUDGETS", "TOKEN_BUDGETS"}:
            regime = 1 if name == "PREFILL_BUDGETS" else 128
            settings.BASE_SPACES[regime]["vllm_metal"]["max_num_batched_tokens"] = value
    for flag, name in OVERRIDE_FLAGS.items():
        if hasattr(args, flag):
            value = getattr(args, flag)
            if name in PATH_SETTINGS and value is not None:
                value = Path(value).expanduser()
            setattr(settings, name, value)
    tag = getattr(settings, "CAMPAIGN_TAG", "notebook-dimensional-search-v1")
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("CAMPAIGN_TAG must be nonempty text")
    settings.CAMPAIGN_TAG = tag
    for item in args.parameter_overrides:
        name, choices = json_assignment(item)
        if name not in DOMAINS:
            raise ValueError(f"Unknown search parameter: {name}")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{name} requires a nonempty JSON list")
        # Last dictionary wins in active_parameters(), including over EXTRA_SPACES.
        settings.EXTRA_SPACES["vllm_metal"][name] = choices
    return settings


def override_request_counts(settings, args, levels):
    prefix = "GPQA_" if settings.DATASET == "gpqa" else ""
    for flag, suffix in (("requests", "REQUESTS_PER_CONCURRENCY"),
                         ("heldout_requests", "HELDOUT_REQUESTS_PER_CONCURRENCY")):
        if hasattr(args, flag):
            counts = copy.deepcopy(getattr(settings, prefix + suffix))
            for level in levels:
                counts[level] = getattr(args, flag)
            setattr(settings, prefix + suffix, counts)


def _main(argv, *, prog):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("command", choices=["preview", "doctor", "baseline", "optimize", "validate", "report", "inspect"])
    parser.add_argument("--settings", default="experiments/metal_settings.py")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--concurrency", type=positive_int)
    selection.add_argument("--all-levels", action="store_true")
    parser.add_argument("--study", help="Study directory for inspect")
    add_overrides(parser)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        if not args.study:
            parser.error("inspect requires --study")
        print(json.dumps(read_study(args.study), indent=2, ensure_ascii=False))
        return
    settings = settings_file(args.settings)
    try:
        settings = apply_overrides(settings, args)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    if args.command == "report":
        run_cli(settings, "report", settings.CONCURRENCY, "")
        return
    levels = settings.LEVELS if args.all_levels else [args.concurrency if args.concurrency is not None else settings.CONCURRENCY]
    override_request_counts(settings, args, levels)
    for level in levels:
        config = prepare_config(settings, level)
        if args.command != "preview":
            extra = ("--finalists", str(settings.FINALISTS)) if args.command == "validate" else ()
            run_cli(settings, args.command, level, config, extra)


def main(argv=None, *, prog=None):
    try:
        _main(argv, prog=prog)
    except KeyboardInterrupt:
        print("\nInterrupted; CLI and engine shutdown requested.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
