"""Worker-side evidence; optional probe tracing never runs in timed trials."""

import json
import os
import sys
from pathlib import Path

from vllm_metal.v1.worker import MetalWorker


class EvidenceWorker(MetalWorker):
    def init_device(self):
        super().init_device()
        self._witnesses = set()
        self._new_witnesses = []
        if os.getenv("CONFIRON_PROBE") == "1":
            sys.setprofile(self._profile)

    def _profile(self, frame, event, result):
        if event != "return":
            return
        filename = frame.f_code.co_filename
        if "/vllm_metal/" not in filename:
            return
        module = filename.split("/vllm_metal/", 1)[1]
        name = frame.f_code.co_name
        if name.startswith("<") or name in {"__getattr__", "parse"}:
            return
        record = {
            "module": module,
            "function": name,
            "result": result
            if isinstance(result, (bool, str))
            else ("none" if result is None else type(result).__name__),
        }
        if name == "evaluate_gate" and hasattr(result, "eligible"):
            record.update(eligible=result.eligible, reason=result.reason)
        if name == "propose" and hasattr(result, "draft_token_ids"):
            record["proposed_tokens"] = sum(len(tokens) for tokens in result.draft_token_ids)
        key = json.dumps(record, sort_keys=True)
        if key not in self._witnesses:
            self._witnesses.add(key)
            self._new_witnesses.append(key)

    def _flush(self):
        if self._new_witnesses:
            with (Path(os.environ["CONFIRON_RESOLVED"]).parent / "dispatch.jsonl").open(
                "a"
            ) as stream:
                stream.write("\n".join(self._new_witnesses) + "\n")
            self._new_witnesses.clear()

    def initialize_from_config(self, kv_cache_config):
        result = super().initialize_from_config(kv_cache_config)
        config = self.vllm_config
        evidence = {
            "pid": os.getpid(),
            "engine": {
                k: getattr(config.cache_config, k, None)
                for k in (
                    "block_size",
                    "mamba_block_size",
                    "mamba_cache_mode",
                    "enable_prefix_caching",
                    "gpu_memory_utilization",
                )
            },
            "kv_cache_config": str(kv_cache_config),
        }
        from vllm_metal.attention.block_tables import pick_kernel_block_size

        evidence["engine"]["kernel_block_size"] = pick_kernel_block_size(
            config.cache_config.block_size
        )
        with (Path(os.environ["CONFIRON_RESOLVED"]).parent / "worker.jsonl").open("a") as stream:
            stream.write(json.dumps(evidence, default=str) + "\n")
        self._flush()
        return result

    def execute_model(self, scheduler_output):
        try:
            return super().execute_model(scheduler_output)
        finally:
            self._flush()

    def sample_tokens(self, grammar_output):
        try:
            return super().sample_tokens(grammar_output)
        finally:
            self._flush()
