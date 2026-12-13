import asyncio
import subprocess
import time

import psutil

from ..storage import append


def command(args, timeout_s=3):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s)
        return {
            "status": "available" if result.returncode == 0 else "unavailable",
            "output": result.stdout.strip(),
            "reason": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"status": "unavailable", "reason": str(error)}


def snapshot(options=None):
    options = options or {}

    def run_command(args):
        return command(args, timeout_s=options.get("timeout_s", 3))

    result = {
        "time_ns": time.time_ns(),
        "memory": psutil.virtual_memory()._asdict(),
        "swap": psutil.swap_memory()._asdict(),
        "compression": run_command(["vm_stat"]),
        "pressure": run_command(["sysctl", "kern.memorystatus_vm_pressure_level"]),
        "swap_detail": run_command(["sysctl", "vm.swapusage"]),
        "gpu_utilization": {
            "status": "unavailable",
            "reason": "No unprivileged stable collector configured",
        },
        "power": {"status": "unavailable", "reason": "powermetrics requires privileges"},
        "thermal": run_command(["pmset", "-g", "therm"]),
    }
    if options.get("gpu"):
        result["gpu_utilization"] = run_command(["ioreg", "-r", "-c", "IOAccelerator", "-l"])
        result["gpu_utilization"]["note"] = (
            "Raw driver counters; schema varies by chip/macOS. No invented percentage."
        )
    if options.get("power"):
        result["power"] = run_command(
            ["powermetrics", "--samplers", "gpu_power", "-n", "1", "-i", "100"]
        )
    return result


async def collect(path, stop, options=None):
    options = options or {}
    if options.get("enabled", True) is False:
        append(path, {"status": "disabled", "time_ns": time.time_ns()})
        return
    while not stop.is_set():
        append(path, await asyncio.to_thread(snapshot, options))
        try:
            await asyncio.wait_for(stop.wait(), timeout=options.get("interval_s", 1))
        except TimeoutError:
            pass
