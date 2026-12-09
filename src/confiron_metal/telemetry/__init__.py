import asyncio
import subprocess
import time

import psutil

from ..storage import append


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=3)
        return {
            "status": "available" if result.returncode == 0 else "unavailable",
            "output": result.stdout.strip(),
            "reason": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"status": "unavailable", "reason": str(error)}


def snapshot(options=None):
    options = options or {}
    result = {
        "time_ns": time.time_ns(),
        "memory": psutil.virtual_memory()._asdict(),
        "swap": psutil.swap_memory()._asdict(),
        "compression": command(["vm_stat"]),
        "pressure": command(["sysctl", "kern.memorystatus_vm_pressure_level"]),
        "swap_detail": command(["sysctl", "vm.swapusage"]),
        "gpu_utilization": {
            "status": "unavailable",
            "reason": "No unprivileged stable collector configured",
        },
        "power": {"status": "unavailable", "reason": "powermetrics requires privileges"},
        "thermal": command(["pmset", "-g", "therm"]),
    }
    if options.get("gpu"):
        result["gpu_utilization"] = command(["ioreg", "-r", "-c", "IOAccelerator", "-l"])
        result["gpu_utilization"]["note"] = (
            "Raw driver counters; schema varies by chip/macOS. No invented percentage."
        )
    if options.get("power"):
        result["power"] = command(
            ["powermetrics", "--samplers", "gpu_power", "-n", "1", "-i", "100"]
        )
    return result


async def collect(path, stop, options=None):
    while not stop.is_set():
        append(path, await asyncio.to_thread(snapshot, options))
        try:
            await asyncio.wait_for(stop.wait(), timeout=1)
        except TimeoutError:
            pass
