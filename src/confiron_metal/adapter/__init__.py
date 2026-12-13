import asyncio
import json
import os
import signal
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp
import psutil

from ..spaces import ENV_KEYS
from ..storage import immutable


async def stream_engine_log(path, stop):
    """Mirror the append-only engine file to CLI stdout as it is written."""
    with path.open() as reader:
        while True:
            chunk = reader.read(65536)
            if chunk:
                print(chunk, end="", flush=True)
            elif stop.is_set():
                return
            else:
                await asyncio.sleep(0.2)


def resolve_request(config, candidate=None, baseline=False):
    candidate = candidate or {}
    engine = {} if baseline else dict(config["engine"])
    baseline_memory = config.get("baseline_gpu_memory_utilization")
    if baseline and baseline_memory is not None:
        engine["gpu_memory_utilization"] = baseline_memory
    engine.setdefault("max_num_seqs", config["workload"]["concurrency"])
    engine.update({k: v for k, v in candidate.items() if k not in ENV_KEYS})
    env = {} if baseline else dict(config["env"])
    env.update({k: v for k, v in candidate.items() if k in ENV_KEYS})
    return {"engine": engine, "env": env}


class MemoryAdmissionError(RuntimeError):
    failure_kind = "transient_failure"


def memory_preflight(config, request, manifest):
    model = manifest["model"]
    c = request["engine"].get("max_num_seqs", config["workload"]["concurrency"])
    # Dense KV lower-bound, conservatively counting hybrid layers as full attention.
    kv = (
        2
        * 2
        * model.get("num_hidden_layers", 0)
        * model.get("num_key_value_heads", 0)
        * model.get("head_dim", 0)
        * config["context"]
        * c
    )
    weights = sum(
        p.stat().st_size
        for p in __import__("pathlib").Path(config["model"]).expanduser().glob("*.safetensors")
    )
    fraction = request["engine"].get("gpu_memory_utilization", 0.9)
    memory = psutil.virtual_memory()
    total = memory.total
    available = memory.available
    if weights + kv + config["headroom_bytes"] > total * fraction:
        raise ValueError("insufficient memory: conservative weights/KV/headroom check")
    if total * (1 - fraction) < config["headroom_bytes"]:
        raise ValueError("insufficient memory headroom for requested utilization")
    if weights + kv + config["headroom_bytes"] > available:
        raise MemoryAdmissionError(
            f"Temporary memory pressure: available={available}, "
            f"required={weights + kv + config['headroom_bytes']} bytes"
        )
    return {
        "weights_bytes": weights,
        "kv_upper_estimate_bytes": kv,
        "capacity": c,
        "headroom_bytes": config["headroom_bytes"],
        "fraction": fraction,
        "available_bytes": available,
        "note": "Admission estimate; engine profile and telemetry are authoritative",
    }


@asynccontextmanager
async def engine(config, request, directory):
    env = {
        k: v for k, v in os.environ.items() if not (k.startswith("VLLM_") or k.startswith("MLX_"))
    }
    for key, value in request["env"].items():
        if value is not None:
            env[key] = str(value)
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "CONFIRON_RESOLVED": str(directory / "resolved.json"),
            "CONFIRON_ENV_KEYS": json.dumps(sorted(ENV_KEYS)),
            "HF_HUB_OFFLINE": "1",
            "VLLM_METAL_MULTIMODAL_MODE": "text-only",
            "VLLM_SERVER_DEV_MODE": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        }
    )
    if config.get("_phase") == "doctor":
        env["CONFIRON_PROBE"] = "1"
    # Bind only localhost; reserve an ephemeral port until immediately before launch.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        config.get("runtime_python") or sys.executable,
        "-m",
        "confiron_metal.adapter.serve",
        "serve",
        str(config["model"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "experiment",
        "--revision",
        config["model_revision"],
        "--tokenizer-revision",
        config["tokenizer_revision"],
        "--worker-cls",
        "confiron_metal.adapter.worker.EvidenceWorker",
        "--max-model-len",
        str(config["context"]),
        "--seed",
        str(config["seed"]),
    ]
    for key, value in request["engine"].items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            args.append(flag if value else "--no-" + key.replace("_", "-"))
        elif value is not None:
            args.extend([flag, json.dumps(value) if isinstance(value, dict) else str(value)])
    immutable(
        directory / "launch.json",
        {
            "argv": args,
            "environment": {
                k: v
                for k, v in env.items()
                if k
                in ENV_KEYS
                | {"HF_HUB_OFFLINE", "VLLM_METAL_MULTIMODAL_MODE", "VLLM_SERVER_DEV_MODE"}
            },
        },
    )
    with (directory / "engine.log").open("x") as log:
        process = await asyncio.create_subprocess_exec(
            *args, env=env, stdout=log, stderr=log, start_new_session=True
        )
        immutable(directory / "process.json", {"pid": process.pid})
        log_stop = asyncio.Event()
        log_task = asyncio.create_task(stream_engine_log(directory / "engine.log", log_stop))
        print(f"[engine] pid={process.pid} log={directory / 'engine.log'}", flush=True)
        url = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as session:
                async with asyncio.timeout(config["timeout_s"]):
                    while True:
                        if process.returncode is not None:
                            raise RuntimeError(f"Engine exited {process.returncode}")
                        try:
                            async with session.get(url + "/health") as response:
                                if response.status == 200:
                                    break
                        except (aiohttp.ClientError, TimeoutError):
                            pass
                        await asyncio.sleep(0.25)
            if not (directory / "resolved.json").exists():
                raise ValueError("Runtime did not expose resolved configuration")
            yield url
        finally:
            # The process group includes engine workers. Always reap it, even after parent exit.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), 10)
            except TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            # A parent can exit before a worker finishes its shutdown handler.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            log_stop.set()
            await log_task
