"""Installed source evidence is distinct from acceptance and observed dispatch."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import psutil

from ..benchmark.datasets import digest
from ..spaces import DOMAINS
from ..telemetry import command

DOCS = [
    "https://docs.vllm.ai/projects/vllm-metal/en/latest/" + p + "/"
    for p in ("configuration", "installation", "turboquant", "speculative_decoding")
]


def inspect(config):
    selected = config.get("runtime_python") or sys.executable
    if selected != sys.executable:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "MLX_"))}
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        program = "import json,sys; from confiron_metal.capabilities import _inspect_local; print(json.dumps(_inspect_local(json.load(sys.stdin))))"
        process = subprocess.run(
            [selected, "-c", program],
            input=json.dumps(config),
            text=True,
            capture_output=True,
            env=env,
            timeout=120,
            check=True,
        )
        manifest = json.loads(process.stdout)
    else:
        manifest = _inspect_local(config)
    manifest.pop("identity", None)
    manifest["orchestrator_packages"] = {
        dist.metadata["Name"]: importlib.metadata.version(dist.metadata["Name"])
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    }
    manifest["identity"] = digest(manifest)
    return manifest


def _inspect_local(config):
    packages = {}
    roots = {}
    for package, module in [("vllm-metal", "vllm_metal"), ("vllm", "vllm"), ("mlx", "mlx")]:
        packages[package] = importlib.metadata.version(package)
        spec = importlib.util.find_spec(module)
        roots[module] = Path(list(spec.submodule_search_locations)[0])
    hashes, texts = {}, {}
    for module, root in roots.items():
        paths = (
            [p for p in root.rglob("*") if p.suffix in {".py", ".metal", ".so"}]
            if module != "vllm"
            else list((root / "config").rglob("*.py")) + [root / "engine" / "arg_utils.py"]
        )
        for path in sorted(paths):
            key = module + "/" + str(path.relative_to(root))
            data = path.read_bytes()
            hashes[key] = hashlib.sha256(data).hexdigest()
            if path.suffix == ".py":
                texts[key] = data.decode(errors="replace")
    parameters = {}
    for name in list(DOMAINS) + ["additional_config", "speculative_config"]:
        hits = [
            {"file": path, "line": i, "text": line.strip()[:300], "sha256": hashes[path]}
            for path, text in texts.items()
            for i, line in enumerate(text.splitlines(), 1)
            if name in line
        ]
        # Presence is schema/source evidence only, never an effectiveness assertion.
        parameters[name] = {
            "schema_or_source_detected": bool(hits),
            "accepted": None,
            "effective": "unproven",
            "evidence": hits[:30],
            "provisional_values": DOMAINS.get(name, "separate opt-in branch"),
        }
    raw = json.loads((Path(config["model"]).expanduser() / "config.json").read_text())
    model = raw.get("text_config", raw)
    model = {
        **model,
        "hybrid": "linear_attention" in model.get("layer_types", []),
        "gdn": "qwen3_5" in model.get("model_type", "")
        or "qwen3_next" in model.get("model_type", ""),
        "mla": bool(model.get("kv_lora_rank")),
        "gqa": model.get("num_attention_heads", 0) > model.get("num_key_value_heads", 0),
    }
    hardware = {
        "chip": command(["sysctl", "-n", "machdep.cpu.brand_string"])["output"],
        "memory_bytes": psutil.virtual_memory().total,
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
    }
    assets = {}
    for path in sorted(Path(config["model"]).expanduser().iterdir()):
        if path.is_file() and path.suffix in {".json", ".jinja", ".txt", ".safetensors", ".gguf"}:
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    hasher.update(chunk)
            assets[path.name] = hasher.hexdigest()
    application = {
        str(p.relative_to(Path(__file__).parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parents[1].rglob("*.py"))
    }
    manifest = {
        "schema": 1,
        "packages": packages,
        "python": sys.version,
        "hardware": hardware,
        "source_hashes": hashes,
        "parameters": parameters,
        "model": model,
        "model_assets": assets,
        "application_sources": application,
        "environment_packages": {
            dist.metadata["Name"]: importlib.metadata.version(dist.metadata["Name"])
            for dist in importlib.metadata.distributions()
            if dist.metadata["Name"]
        },
        "documentation": [
            {"url": x, "role": "reference; latest may differ from installed"} for x in DOCS
        ],
    }
    manifest["identity"] = digest(manifest)
    return manifest
