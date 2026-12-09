# Confiron Metal

Standalone local optimization of **vLLM Metal on Apple Silicon**. The first experiment uses client concurrency **1** and engine `max_num_seqs=1`. Each other concurrency is a separate experiment and Optuna study. This repository has no hosted remote and contains no publishing or remote orchestration code.

## Install

Use the [supported Metal installation route](https://docs.vllm.ai/projects/vllm-metal/en/latest/installation/): Apple Silicon, macOS 15+, Python 3.12, and the Homebrew distribution or official installation script. Direct `pip install vllm-metal` is unsupported. This checkout was developed against vllm-metal **0.33.0**, vLLM **0.33.0+cpu**, MLX **0.32.4**. `doctor` inspects the selected environment again; documentation for `latest` is not proof of installed support.

```sh
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
# Requires uv on PATH. Does not modify the Homebrew environment.
python3 scripts/install.py --runtime /opt/homebrew/opt/vllm-metal/libexec/bin/python
source .venv/bin/activate
confiron-metal doctor --config examples/smoke.json
```

The installer makes an isolated optimizer environment and adds the selected supported runtime's site-packages through a `.pth` file. Engine processes launch with the original supported interpreter, recorded in `installation.json`; set `runtime_python` explicitly to select another runtime. Capability inspection runs in that interpreter and records optimizer dependencies separately. The application and optional extras use an Apple Silicon macOS-only `uv.lock` (including no Linux CUDA dependencies); `docs/inspected-runtime.freeze.txt` records the complete observed runtime, including development wheels that must come through the supported distribution. A freeze inventory is evidence, not a promise that PyPI can recreate those wheels. `installation.json` records the runtime path and versions. Use `--extra notebook` or `--extra botorch` to opt in; the core environment does not install BoTorch. Move the checkout and rerun the installer to update editable paths.

## Run

Edit `examples/smoke.json` to use a locally cached model snapshot and its immutable model/tokenizer commit. The supplied path points to the inspected machine's cached Qwen3.5-0.8B snapshot. Remote model downloading is deliberately separate from measurement. Train and held-out JSONL files have immutable content identities and disjoint prompts. Each row has `id`, `messages`, and optional `task` / `reference` for the extracted accuracy scorers.

```sh
confiron-metal doctor --config examples/smoke.json
# Small targeted execution probes first; each launches a fresh engine.
confiron-metal doctor --probe --parameter max_num_batched_tokens --value 256
confiron-metal doctor --probe --parameter max_num_batched_tokens --value 1024
confiron-metal baseline
confiron-metal optimize
confiron-metal validate --finalists 2
confiron-metal report
```

`doctor --probe` without a parameter executes all provisionally eligible candidates and can take a long time. Unsupported/inactive cases are recorded with exclusion reasons. Acceptance, successful execution, normalization and effective dispatch are distinct evidence states. Conditional environment switches stay excluded until a dispatch witness proves their path. MLX buffer values each need their own execution probe. Unset `MLX_MAX_MB_PER_BUFFER` is JSON `null`, which removes any inherited override and permits the plugin default.

Set `workload.concurrency` in JSON or pass `--concurrency`. Run the same workflow separately with `1`, `2`, `4`, and `8`. The notebook exposes the same field. Engine `max_num_seqs` defaults to client concurrency; `spaces.capacity=true` allows locally probed larger values. Changing capacity, schedule, prefix mode, context, model/tokenizer, datasets, generation, runtime source, seed or constraints changes experiment identity. Memory admission and capability gates are evaluated for each condition. `memory_settle_timeout_s` (default 30) allows a bounded wait for available unified memory to recover between engine restarts. A persistent availability shortfall is recorded as a transient failure; statically infeasible configurations remain rejected.

Wave scheduling starts up to `concurrency` requests in fixed dataset order and waits for that wave before starting the next. It deliberately includes neither adaptive refill nor a load-dependent arrival process. Generation seeds are frozen; changing concurrency may still change floating-point behavior. Compilation warmup uses dedicated prompts and is saved separately. Fresh workloads reset prefix cache after warmup; reuse workloads explicitly prime the measured prompts. Full traces include text and reasoning, server token usage, finish status and SSE event times.

## Optimization and evidence

The default minimizes p95 E2E latency, with 10% p95 TTFT and TPOT regression limits against the corresponding interleaved baseline. Configure `optimization.objective` as `p95_ttft_s` or `p95_tpot_s` for dedicated studies. `accuracy_margin` enables a score-drop constraint; missing scores fail the constraint. It is a point-estimate admission rule, not a statistical confidence claim. Use a sufficiently sized, representative scored workload for accuracy claims; the tiny synthetic smoke dataset establishes plumbing only.

Seeded random exploration and TPE operate over validated complete discrete configurations. This preserves conditional branch validity and never crosses independent per-setting probes into an untested combination. To test an interaction, save the complete candidate as a JSON object and run `doctor --probe --candidate-file candidate.json`. `sampler="botorch"` optionally fits a noisy scalar qLogNEI GP over one-hot verified choices, with no continuous rounding. Quality and latency limits remain post-evaluation feasibility constraints; this acquisition is not a constrained or multiobjective acquisition. The report separately computes the three-metric latency Pareto frontier.

Trials replicate across fresh processes, interleave engine-default baseline restarts, and resume from SQLite. Finalists use held-out prompts and independent restarts. The candidate list is frozen when a study starts; to expand it after probing new combinations, start a new experiment with a distinct top-level `campaign_tag` in the configuration. Requests, outputs, scores, logs, telemetry, requested/resolved configuration, launch arguments, package/source hashes and failures are append-only artifacts. Only complete measured runs contribute successful metrics. Averages of restart p95 values are labeled as such in study evidence; they are not pooled-request quantiles. Failure classes distinguish configuration, OOM, crash, timeout, accuracy and transient failures. Rejections are scoped to experiment identity; transient failures can be retried.

Configure `telemetry.gpu=true` for raw accessible IOAccelerator counters and `telemetry.power=true` to try unprivileged powermetrics; permission failures remain explicit unavailable values. Telemetry includes unified memory, `vm_stat` compression counters, pressure, swap and thermal availability. GPU utilization and power explicitly report unavailable unless an accessible collector is configured. No CUDA or NVML packages are imported by this project.

## Advanced spaces

Both are opt-in, separately gated branches. See [advanced spaces](docs/advanced.md). TurboQuant starts with K `q8_0/q5_0/q4_0` and V `q3_0/q4_0`; MLA is excluded and supported head dimensions are checked. Every pair needs local execution and accuracy comparison against the uncompressed baseline. `examples/scored.json` supplies a small extraction/scorer smoke fixture; `examples/turboquant.json` and `examples/speculative.json` opt into the advanced branches with an explicit quality constraint. These synthetic fixtures are not a representative quality evaluation. Speculation starts with n-gram widths `1,2,3,5`; draft/MTP pairs must be explicit, pinned and validated. Synchronous scheduling and decode-pipeline restrictions are enforced. Prometheus snapshots preserve whatever acceptance, fallback and cache counters the selected runtime exposes; absent metrics must not be treated as zero.

Open [the campaign notebook](notebooks/metal_campaign.ipynb) and select `.venv/bin/python` as its kernel after installing the notebook extra.

Run all six canonical compression pairs explicitly with `.venv/bin/python scripts/advanced_probe.py --space turboquant`. For verified n-gram widths use `--space speculative`. The runner interleaves scored uncompressed baselines and writes `advanced_comparison.jsonl`, raw acceptance/fallback counters where available, memory telemetry, and an execution/accuracy outcome for each candidate. Repeat with `--concurrency 2` (or another level) to establish separate evidence.

## Development

```sh
.venv/bin/python -m pytest -q
```

See [provenance](docs/PROVENANCE.md), [architecture](docs/architecture.md), and [on-device evidence](docs/ON_DEVICE.md). Source attribution and Apache-2.0 licensing are preserved. The original Confiron checkout is never a runtime dependency. Any future hosted repository must be created **private**.

