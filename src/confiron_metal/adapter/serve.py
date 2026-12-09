"""Executed in a fresh interpreter, before importing MLX or the Metal plugin."""

import json
import os
import runpy
from pathlib import Path


def main():
    from vllm.engine.arg_utils import EngineArgs

    original = EngineArgs.create_engine_config

    def capture(self, *args, **kwargs):
        config = original(self, *args, **kwargs)
        from vllm_metal import envs

        names = json.loads(os.environ["CONFIRON_ENV_KEYS"])
        env = {
            name: (str(getattr(envs, name, None)) if name.startswith("VLLM_") else os.getenv(name))
            for name in names
        }
        fields = (
            "max_num_seqs",
            "max_num_batched_tokens",
            "async_scheduling",
            "enable_chunked_prefill",
        )
        engine = {key: getattr(config.scheduler_config, key, None) for key in fields}
        engine.update(
            {
                key: getattr(config.cache_config, key, None)
                for key in (
                    "block_size",
                    "gpu_memory_utilization",
                    "enable_prefix_caching",
                    "mamba_cache_mode",
                    "mamba_block_size",
                )
            }
        )
        engine["additional_config"] = config.additional_config
        engine["speculative_config"] = (
            str(config.speculative_config) if config.speculative_config else None
        )
        evidence = {
            "engine": engine,
            "env": env,
            "stage": "EngineArgs.create_engine_config after platform normalization; worker changes remain in logs",
        }
        path = Path(os.environ["CONFIRON_RESOLVED"])
        with path.open("w") as stream:
            json.dump(evidence, stream, sort_keys=True, default=str)
        return config

    EngineArgs.create_engine_config = capture
    runpy.run_module("vllm.entrypoints.cli.main", run_name="__main__")


if __name__ == "__main__":
    main()
