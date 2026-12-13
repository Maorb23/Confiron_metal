"""Create an isolated application environment over a supported Metal installation."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--runtime", required=True)
p.add_argument(
    "--extra", action="append",
    choices=["notebook", "gp", "botorch", "dev", "datasets", "wandb"], default=[],
)
args = p.parse_args()
root = Path(__file__).resolve().parents[1]
runtime = Path(args.runtime).expanduser().absolute()
if shutil.which("uv") is None:
    p.error("uv is required. Install it and make sure it is on PATH.")
if not runtime.is_file():
    p.error(f"No runtime Python at {runtime}. Pass the Python from your vLLM Metal installation.")
info = json.loads(
    subprocess.check_output(
        [
            str(runtime),
            "-c",
            "import json,sys,importlib.metadata as m; from pathlib import Path; import vllm_metal; print(json.dumps({'site':str(Path(vllm_metal.__file__).parent.parent),'versions':{x:m.version(x) for x in ['vllm-metal','vllm','mlx']},'python':list(sys.version_info[:2])}))",
        ],
        text=True,
    ).splitlines()[-1]
)
if info["python"] != [3, 12]:
    raise SystemExit("Select a supported Python 3.12 runtime")
subprocess.run(["uv", "venv", "--python", str(runtime), str(root / ".venv")], check=True)
python = root / ".venv/bin/python"
site = subprocess.check_output(
    [str(python), "-c", "import site; print(site.getsitepackages()[0])"], text=True
).strip()
Path(site, "metal-runtime.pth").write_text(info["site"] + "\n")
extras = f"[{','.join(args.extra)}]" if args.extra else ""
subprocess.run(
    ["uv", "pip", "install", "--python", str(python), "-e", "." + extras],
    cwd=root,
    check=True,
)
subprocess.run(
    [
        str(python),
        "-c",
        "import confiron_metal,aiohttp,optuna,importlib.metadata as m; print({x:m.version(x) for x in ['confiron-metal','vllm-metal','vllm','mlx']})",
    ],
    check=True,
)
(root / "installation.json").write_text(
    json.dumps({"runtime": str(runtime), **info}, indent=2) + "\n"
)
