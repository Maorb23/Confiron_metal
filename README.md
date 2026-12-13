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

The [small tuning config](examples/tune.json) uses the same model, prompts and generation settings. It makes four seeded proposals across two settings: how many tokens the engine can batch and how many operations MLX can put in a command buffer. Optimization measures and refreshes its own baseline under the same configuration. Repeat the command with the same settings to make additional proposals in the saved study.

```sh
confiron-metal optimize --config examples/tune.json --output runs/quickstart
confiron-metal validate --config examples/tune.json --output runs/quickstart --finalists 2
confiron-metal report --output runs/quickstart
```

Open the JSON path printed by `report`. In the tuning study’s `trials`, compare each candidate with its `baseline_metrics`. A `baseline_ratios.p95_e2e_s` of `0.95` would mean a 5% lower p95 response time. Look for `feasible: true`, then check `validation` for the paired results on held-out prompts. The example minimizes p95 end-to-end latency and allows up to 10% regression in p95 time to first token and p95 time per output token. The Markdown report gives a per-restart overview. The JSON also includes failures and held-out results.

By default, commands save to `runs/<study-id>/`. The quickstart uses `runs/quickstart/<study-id>/` so its report groups only those runs. Each study holds its own `optuna.sqlite` once optimization starts, plus per-attempt metrics, request traces and logs. Changing concurrency, measurement settings, or the runtime can create a separate study. Keep the same config and output directory across optimization and validation.

The saved [smoke results](docs/results/SUMMARY.md) show why held-out checks matter. With Qwen3.5-0.8B on an M4 Pro, vLLM Metal 0.33.0, vLLM 0.33.0+cpu and MLX 0.32.4, the concurrency-2 finalist lowered held-out E2E p95 from 420.5 to 399.8 ms. The concurrency-1 finalist regressed from 305.5 to 542.0 ms. Those are means from two independent restarts on eight held-out prompts with a 512-token context and 16-token output cap. Treat them as workflow evidence from that machine and workload.

## Bring your own workload

- Prepare [ShareGPT](docs/sharegpt.md) for conversational latency or [GPQA Diamond](docs/gpqa.md) for scored answers. Preparation takes local model/tokenizer files and produces a config plus separate training and held-out workload files.
- Use the [campaign notebook](notebooks/metal_campaign.ipynb) or [terminal campaign runner](experiments/README.md) to select a prepared workload, request counts, search dimensions and run controls.
- For the notebook, run `uv pip install --python .venv/bin/python -e '.[notebook,gp]'` from the checkout root and select `.venv/bin/python` as the kernel. Set the sampler to `"random"` or `"tpe"` if you install only the notebook extra.
- Read [workloads, measurements and constraints](docs/architecture.md) for wave scheduling, latency and throughput definitions, and [search spaces](docs/search-space.md) for sampled and pre-probed campaigns. [GP sampling](docs/gp-sampler.md) and [advanced Metal branches](docs/advanced.md) are optional.
- Use [W&B tracking](docs/wandb.md) only if you want it. Offline mode records locally. Online mode requires authentication and sends study metrics, settings and summary artifacts.

## License and provenance

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [source provenance](docs/PROVENANCE.md) for the Confiron code this project builds on. Any hosted repository must be private.
