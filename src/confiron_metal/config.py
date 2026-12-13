from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from .benchmark.datasets import digest, pinned_revision
from .objectives import OBJECTIVES

DEFAULTS = {
    "seed": 0,
    "engine": {},
    "baseline_gpu_memory_utilization": None,
    "env": {},
    "chat_template_kwargs": {"enable_thinking": False},
    "wandb": {"enabled": False, "project": "local-inference", "entity": None,
              "mode": "online", "group": None, "name": None},
    "context": 1024,
    "workload": {"concurrency": 1, "scheduling": "waves", "prefix": "fresh", "warmup": 2},
    "generation": {"max_tokens": 32, "temperature": 0.0, "top_p": 1.0, "seed": 0},
    "optimization": {
        "sampler": "tpe",
        "trials": 10,
        "repeats": 2,
        "startup_trials": 5,
        "baseline_interval": 3,
        "objective": "p95_e2e_s",
        "ttft_regression": 0.10,
        "tpot_regression": 0.10,
        "accuracy_margin": None,
    },
    "spaces": {"capacity": False, "turboquant": False, "speculative": False},
    "timeout_s": 300,
    "memory_settle_timeout_s": 30,
    "headroom_bytes": 2147483648,
    "scorer": {},
    "accuracy_metric": "accuracy",
    "telemetry": {"gpu": False, "power": False},
}


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def load(path, concurrency=None):
    path = Path(path).resolve()
    config = merge(DEFAULTS, json.loads(path.read_text()))
    if "model" in config:
        config["model"] = str(Path(config["model"]).expanduser())
    installation = Path(__file__).resolve().parents[2] / "installation.json"
    if not config.get("runtime_python"):
        config["runtime_python"] = (
            json.loads(installation.read_text())["runtime"]
            if installation.exists()
            else sys.executable
        )
    config["runtime_python"] = str(Path(config["runtime_python"]).expanduser().absolute())
    from .spaces import DOMAINS, ENV_KEYS, selected_candidates

    selected_candidates(config)  # Validate bounded selection before launching an engine.

    allowed_engine = (set(DOMAINS) - ENV_KEYS) | {
        "additional_config",
        "speculative_config",
        "dtype",
    }
    if set(config["engine"]) - allowed_engine or set(config["env"]) - ENV_KEYS:
        raise ValueError(
            "Unknown engine/environment setting; only local Metal settings are supported"
        )
    baseline_memory = config.get("baseline_gpu_memory_utilization")
    if baseline_memory is not None and (
        type(baseline_memory) not in (int, float) or not 0 < baseline_memory <= 1
    ):
        raise ValueError("baseline_gpu_memory_utilization must be None or a number in (0, 1]")
    tracking = config["wandb"]
    if not isinstance(tracking, dict) or type(tracking.get("enabled")) is not bool:
        raise ValueError("wandb.enabled must be a boolean")
    if tracking.get("mode") not in {"online", "offline", "disabled"}:
        raise ValueError("wandb.mode must be online, offline, or disabled")
    if not isinstance(tracking.get("project"), str) or not tracking["project"].strip():
        raise ValueError("wandb.project must be nonempty")
    template = config["chat_template_kwargs"]
    if not isinstance(template, dict) or type(template.get("enable_thinking")) is not bool:
        raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
    if concurrency is not None:
        config["workload"]["concurrency"] = concurrency
    w = config["workload"]
    if type(w["concurrency"]) is not int or w["concurrency"] < 1:
        raise ValueError("workload.concurrency must be a positive integer")
    if w["scheduling"] != "waves" or w["prefix"] not in {"fresh", "reuse"}:
        raise ValueError("Supported schedule: waves; prefix: fresh/reuse")
    if w["warmup"] < 1 or config["context"] < 1 or config["timeout_s"] <= 0:
        raise ValueError("Positive context, warmup and timeout required")
    if config["memory_settle_timeout_s"] < 0:
        raise ValueError("memory_settle_timeout_s must be nonnegative")
    for key in ("model_revision", "tokenizer_revision"):
        pinned_revision(config[key])
    for key in ("dataset", "heldout"):
        p = (path.parent / config[key]).resolve()
        config[key] = str(p)
        rows = [json.loads(line) for line in p.read_text().split("\n") if line.strip()]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Nonempty dataset with unique IDs required")
        config[key + "_sha256"] = digest(rows)
    train = [json.loads(x) for x in Path(config["dataset"]).read_text().split("\n") if x.strip()]
    heldout = [json.loads(x) for x in Path(config["heldout"]).read_text().split("\n") if x.strip()]
    if {digest(r["messages"]) for r in train} & {digest(r["messages"]) for r in heldout}:
        raise ValueError("Held-out prompts overlap training prompts")
    if config["engine"].get("max_num_seqs", w["concurrency"]) < w["concurrency"]:
        raise ValueError("Engine max_num_seqs must be >= client concurrency")
    if config["optimization"]["objective"] not in OBJECTIVES:
        raise ValueError("Unknown objective")
    if config["generation"]["max_tokens"] < 2:
        raise ValueError("At least two output tokens needed for TPOT")
    settings = config["optimization"]
    if settings["sampler"] not in {"random", "tpe", "gp", "botorch"}:
        raise ValueError("Unknown sampler; choose random, tpe, gp, or botorch")
    if any(
        type(settings[k]) is not int or settings[k] < 1
        for k in ("trials", "repeats", "startup_trials", "baseline_interval")
    ):
        raise ValueError(
            "Trial, repeat, startup and baseline interval counts must be positive integers"
        )
    margin = settings["accuracy_margin"]
    if margin is not None and (type(margin) not in (int, float) or not 0 <= margin <= 1):
        raise ValueError("accuracy_margin must be None or a score drop in [0, 1]")
    if any(settings[k] < 0 for k in ("ttft_regression", "tpot_regression")):
        raise ValueError("Regression limits must be nonnegative")
    return config


def identity(config, manifest):
    # Campaign budget and sampler can change on resume; evidence and conditions cannot.
    frozen = {k: v for k, v in config.items() if k not in {"optimization", "dataset", "heldout", "wandb"}}
    frozen["constraints"] = {
        k: config["optimization"][k]
        for k in ("objective", "ttft_regression", "tpot_regression", "accuracy_margin")
    }
    return digest({"config": frozen, "runtime": manifest["identity"], "schema": 1})
