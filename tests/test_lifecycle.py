import asyncio
import json

from confiron_metal.adapter import engine
from confiron_metal.config import DEFAULTS, merge


def test_restart_isolation_and_cleanup(tmp_path, monkeypatch):
    fake = tmp_path / "fake.py"
    fake.write_text("""import http.server,json,os,sys
from pathlib import Path
Path(os.environ['CONFIRON_RESOLVED']).write_text(json.dumps({'engine':{},'env':{k:v for k,v in os.environ.items() if k.startswith(('VLLM_','MLX_'))}}))
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
 def log_message(self,*args): pass
http.server.HTTPServer(('127.0.0.1',int(sys.argv[1])),Handler).serve_forever()
""")
    actual = asyncio.create_subprocess_exec
    children = []

    async def spawn(*args, **kwargs):
        port = args[args.index("--port") + 1]
        child = await actual(args[0], str(fake), port, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "9999")
    monkeypatch.setenv("VLLM_METAL_COMPILED_MLP", "1")
    monkeypatch.setenv("HF_TOKEN", "secret-sentinel")
    config = merge(
        DEFAULTS,
        {
            "model": "/tmp/model",
            "model_revision": "a" * 40,
            "tokenizer_revision": "a" * 40,
            "timeout_s": 5,
        },
    )

    async def run():
        for i in range(2):
            directory = tmp_path / str(i)
            directory.mkdir()
            request = {
                "engine": {"max_num_seqs": 1},
                "env": {"MLX_MAX_MB_PER_BUFFER": None, "MLX_MAX_OPS_PER_BUFFER": 256 + i},
            }
            try:
                async with engine(config, request, directory):
                    resolved = json.loads((directory / "resolved.json").read_text())
                    assert "MLX_MAX_MB_PER_BUFFER" not in resolved["env"]
                    assert "VLLM_METAL_COMPILED_MLP" not in resolved["env"]
                    assert resolved["env"]["MLX_MAX_OPS_PER_BUFFER"] == str(256 + i)
                    assert "secret-sentinel" not in (directory / "launch.json").read_text()
                    if i == 1:
                        raise RuntimeError("measurement failed")
            except RuntimeError as error:
                assert str(error) == "measurement failed"
        assert children[0].pid != children[1].pid
        assert all(child.returncode is not None for child in children)

    asyncio.run(run())
