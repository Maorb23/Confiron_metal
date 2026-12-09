"""Serial on-device smoke campaign. No downloads or hosted repository operations."""

import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--levels", nargs="+", type=int, default=[1])
p.add_argument("--config", default="examples/smoke.json")
p.add_argument("--output", default="runs")
args = p.parse_args()
root = Path(__file__).resolve().parents[1]
for level in args.levels:

    def run(command, *extra):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "confiron_metal.cli",
                command,
                "--config",
                args.config,
                "--output",
                args.output,
                "--concurrency",
                str(level),
                *extra,
            ],
            cwd=root,
            check=True,
        )

    run("doctor")
    run("baseline")
    for budget in (256, 1024):
        run("doctor", "--probe", "--parameter", "max_num_batched_tokens", "--value", str(budget))
    run("doctor", "--probe", "--parameter", "MLX_MAX_OPS_PER_BUFFER", "--value", "256")
    run("optimize")
    run("validate", "--finalists", "1")
    run("report")
