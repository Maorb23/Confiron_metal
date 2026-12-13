# Confiron Metal

Confiron Metal benchmarks and tunes **vLLM Metal on Apple Silicon**. If you serve models from a Mac, use it to see how engine settings affect response time and output throughput on your own workload. It runs settings against a baseline, checks for regressions, and saves the measurements locally so you can inspect the tradeoffs.

## Run your first local benchmark

Use an Apple Silicon Mac with macOS 15 or later, Homebrew, and a local checkout. Run these commands from the checkout root. Homebrew supplies the Python 3.12 Metal runtime, and the installer creates a separate `.venv` for Confiron Metal. [vLLM Metal installation guide](https://docs.vllm.ai/projects/vllm-metal/en/latest/installation/) · [Homebrew formula](https://github.com/vllm-project/vllm-metal/blob/main/Formula/vllm-metal.rb)

```sh
brew install uv
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
METAL_PYTHON="$(brew --prefix vllm-metal)/libexec/bin/python"
"$METAL_PYTHON" scripts/install.py --runtime "$METAL_PYTHON"
source .venv/bin/activate
```

Download the pinned Qwen3.5-0.8B model once. The cache location below matches the example configs. The small synthetic prompt sets are included in the checkout, and W&B is off by default. [Pinned model snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli)

```sh
uvx --from huggingface-hub hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --cache-dir "$HOME/.cache/huggingface/hub"

confiron-metal doctor --config examples/smoke.json --output runs/quickstart
confiron-metal baseline --config examples/smoke.json --output runs/quickstart
```

`doctor` checks the chosen runtime and records its capabilities. The baseline starts two independent engines and measures eight prompts per restart, one request at a time. Look for `result.status: complete` in the final JSON. Under `result.metrics`, a value of `0.30` for `p95_e2e_s` would mean a 300 ms mean of the two restart-level p95 response times. `output_tokens_per_s` is measured output throughput. The `root` field points to the study directory and `result.attempts` points to the individual measurements.

If the model is elsewhere, set `model` in both example configs to its local directory. For different model or tokenizer assets, update their pinned revisions too. If the runtime moves or is upgraded, rerun the installer with its Python. It records the selected executable in `installation.json`. If a benchmark fails, check the attempt directory for engine logs and memory admission details. Free unified memory or choose a smaller model or context if the machine cannot admit the run.

## Tune settings and compare

`confiron-metal` is the installed command for running a saved JSON config.
Use `confiron-metal campaign`
for a prepared workload when you want to set the model, trial budget, objective,
and search ranges on the command line.

### Tune output throughput on GPQA Diamond

This example uses a local Qwen3.5-4B MXFP8 checkpoint, one concurrent request,
and Optuna's GP sampler. The study proposes 20 configurations, with 10 completed
trials required before GP-guided sampling starts. Each measurement uses one
engine restart and 16 GPQA questions for tuning. Finalist validation uses 64
held-out questions per candidate and baseline. Thinking is disabled and output is
capped at 512 tokens.

First prepare the local checkpoint and [GPQA workload](docs/gpqa.md), then set
`GPQA_CONFIG` to the config printed by the preparer. From the checkout root,
activate the environment from setup and add the optional GP and dataset dependencies.

```sh
source .venv/bin/activate
uv pip install --python .venv/bin/python -e '.[gp,datasets]'

MODEL_PATH="models/Qwen3.5-4B-MXFP8"
GPQA_CONFIG="data/gpqa/prepared/YOUR_PREPARATION_ID/config.json"

gpqa_campaign() {
  confiron-metal campaign "$@" \
    --model-path "$MODEL_PATH" \
    --dataset gpqa --gpqa-config "$GPQA_CONFIG" \
    --campaign-tag qwen4b-gp-terminal-01 \
    --sampler gp --concurrency 1 \
    --trials 20 --startup-trials 10 --repeats 1 \
    --requests 16 --heldout-requests 64 \
    --context-length 4096 --max-output-tokens 512 --no-thinking \
    --objective output_tokens_per_s --accuracy-margin none \
    --baseline-interval 2 --baseline-gpu-memory-utilization 0.65 \
    --param 'enable_chunked_prefill=[true]' \
    --param 'max_num_batched_tokens=[256,512,1024,2048,4096]' \
    --param 'MLX_MAX_MB_PER_BUFFER=[null,256,512,1024]'
}

gpqa_campaign preview
gpqa_campaign optimize
gpqa_campaign validate --finalists 2
confiron-metal report --output runs
```

Preview writes the resolved config and prints every active search dimension.
The three `--param` flags override those ranges in
[the default campaign settings](experiments/metal_settings.py), whose remaining
dimensions stay active. Optimization measures its own baseline and refreshes
it every two trial proposals. The shared command keeps the study conditions
consistent for validation. If you want W&B tracking, install the extra and
authenticate first. Then use this invocation in place of the local optimize
command. [W&B setup and uploaded fields](docs/wandb.md)

```sh
gpqa_campaign optimize --wandb-enabled --wandb-mode online \
  --wandb-entity YOUR_WANDB_ENTITY --wandb-project local-inference \
  --wandb-run-name qwen4b-gp-terminal-01-c1
```

Keep one `--objective` per command. `output_tokens_per_s` maximizes throughput.
Use `p95_e2e_s` instead to minimize end-to-end latency in a separate study.
Both objectives keep the default 10% regression limits for p95 time to first
token and time per output token. `--accuracy-margin none` records GPQA accuracy
without using it to reject candidates. Compare accuracy and output lengths
alongside throughput.

The campaign prints a study directory under `runs/`. In the report JSON,
find its entry by study ID. Compare each feasible trial's
`output_tokens_per_s` with `baseline_metrics.output_tokens_per_s`, then
check `validation` for the paired held-out metrics and constraints.
To inspect just that study, run
`confiron-metal campaign inspect --study runs/YOUR_STUDY_ID`.

### Try the search on the bundled prompts

Use the [small tuning config](examples/tune.json) from the quickstart to check
the workflow with four proposals on the bundled synthetic prompts.

```sh
confiron-metal optimize --config examples/tune.json --output runs/quickstart
confiron-metal validate --config examples/tune.json --output runs/quickstart --finalists 2
confiron-metal report --output runs/quickstart
```

The saved [smoke results](docs/results/SUMMARY.md) show why held-out checks matter. With Qwen3.5-0.8B on an M4 Pro, vLLM Metal 0.33.0, vLLM 0.33.0+cpu and MLX 0.32.4, the concurrency-2 finalist lowered held-out E2E p95 from 420.5 to 399.8 ms. The concurrency-1 finalist regressed from 305.5 to 542.0 ms. Those are means from two independent restarts on eight held-out prompts with a 512-token context and 16-token output cap. Treat them as workflow evidence from that machine and workload.

## Bring your own workload

- Prepare [ShareGPT](docs/sharegpt.md) for conversational latency or [GPQA Diamond](docs/gpqa.md) for scored answers. Preparation takes local model/tokenizer files and produces a config plus separate training and held-out workload files.
- Use the [campaign notebook](notebooks/metal_campaign.ipynb) or [terminal campaign runner](experiments/README.md) to select a prepared workload, request counts, search dimensions and run controls.
- For the notebook, run `uv pip install --python .venv/bin/python -e '.[notebook,gp]'` from the checkout root and select `.venv/bin/python` as the kernel. Set the sampler to `"random"` or `"tpe"` if you install only the notebook extra.
- Read [workloads, measurements and constraints](docs/architecture.md) for wave scheduling, latency and throughput definitions, and [search spaces](docs/search-space.md) for sampled and pre-probed campaigns. [GP sampling](docs/gp-sampler.md) and [advanced Metal branches](docs/advanced.md) are optional.
- Use [W&B tracking](docs/wandb.md) only if you want it. Offline mode records locally. Online mode requires authentication and sends study metrics, settings and summary artifacts.

## License and provenance

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [source provenance](docs/PROVENANCE.md) for the Confiron code this project builds on. Any hosted repository must be private.
