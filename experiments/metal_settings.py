"""Editable settings for the local Metal campaign."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs"
CAMPAIGN_TAG = "notebook-dimensional-search-v1"  # Change for a fresh study; keep to resume.
MODEL_PATH = ROOT / "models/Qwen3.5-4B-MXFP8"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOKENIZER_REVISION = MODEL_REVISION
CONTEXT_LENGTH = 4096
DATASET = "sharegpt"
SHAREGPT_CONFIG = None  # Path printed by scripts/prepare_sharegpt.py
GPQA_CONFIG = None
GPQA_ANSWER_INSTRUCTION = (
    "Choose the single best answer.\n"
    "Respond with exactly one line: Final answer: <LETTER>\n"
    "Replace LETTER with A, B, C, or D.\n"
    "Do not include explanations, calculations, or repeat the question."
)
THINKING = False
MAX_OUTPUT_TOKENS = None
WARMUP_WAVES = None
CONCURRENCY = 1
LEVELS = [1, 2, 4, 8]
REQUESTS_PER_CONCURRENCY = {1: 256, 2: 256, 4: 256, 8: 256}
HELDOUT_REQUESTS_PER_CONCURRENCY = {1: 128, 2: 128, 4: 128, 8: 128}
GPQA_REQUESTS_PER_CONCURRENCY = {1: 16, 2: 16, 4: 16, 8: 16}
GPQA_HELDOUT_REQUESTS_PER_CONCURRENCY = {1: 64, 2: 64, 4: 64, 8: 64}

PREFILL_BUDGETS = [256, 512, 1024, 2048, 4096, 8192]
TOKEN_BUDGETS = [256, 512, 1024, 2048, 4096, 8192]
CAPACITIES = [1, 2, 4, 8, 16, 32, 64, 128]
BASE_SPACES = {
    1: {"vllm_metal": {"max_num_batched_tokens": PREFILL_BUDGETS,
                       "gpu_memory_utilization": [0.65, 0.75, 0.85, 0.92]}},
    128: {"vllm_metal": {"max_num_batched_tokens": TOKEN_BUDGETS,
                         "gpu_memory_utilization": [0.65, 0.75, 0.85, 0.92]}},
}
EXPANDED_CHOICES = {"vllm_metal": {
    "max_num_seqs": CAPACITIES,
    "gpu_memory_utilization": [0.65, 0.75, 0.85, 0.92],
    "enable_prefix_caching": [True, False],
    "enable_chunked_prefill": [True, False],
    "async_scheduling": [True, False],
    "block_size": [16, 32, 64],
}}
EXTRA_SPACES = {"vllm_metal": {
    "VLLM_METAL_DECODE_PIPELINE": [0, 1],
    "VLLM_METAL_COMPILED_MLP": [0, 1],
    "MLX_MAX_OPS_PER_BUFFER": [256, 512, 1024, 2000, 4096],
    "MLX_MAX_MB_PER_BUFFER": [None, 256, 512, 1024, 2000],
}}
SAMPLER = "tpe"
TRIALS = 30  # Additional proposals per optimize invocation.
STARTUP_TRIALS = 10
REPEATS = 2
OBJECTIVE = "p95_e2e_s"  # Latencies minimize; output_tokens_per_s maximizes aggregate throughput.
# Throughput depends on generated output lengths as well as performance.
TTFT_REGRESSION = 0.10
TPOT_REGRESSION = 0.10
ACCURACY_MARGIN = None
BASELINE_INTERVAL = 3
BASELINE_GPU_MEMORY_UTILIZATION = 0.65
PREFIX_MODE = "fresh"
TELEMETRY = {"enabled": True, "interval_s": 0.5, "timeout_s": 0.25,
             "gpu": False, "power": False}
ENABLE_TURBOQUANT = False
ENABLE_SPECULATIVE = False
FINALISTS = 2
WANDB_ENABLED = False
WANDB_PROJECT = "local-inference"
WANDB_ENTITY = None
WANDB_MODE = "online"
WANDB_GROUP = None
WANDB_RUN_NAME = None
