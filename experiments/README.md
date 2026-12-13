# Terminal campaign

Run from the checkout root after [base setup](../README.md#run-your-first-local-benchmark)
and activate `.venv`. Edit
`experiments/metal_settings.py`; copy it to make another experiment and pass its
path with `--settings`. Python settings files execute as Python, so use trusted files.
The default model is the local MXFP8 directory, with the notebook's pinned revision
labels. The runner requires a local directory and never resolves a remote revision
or falls back to another checkpoint. The revision labels identify the configured
inputs; they do not prove the provenance of local files. Model quantization metadata
is printed before each launch.

Prepared datasets must already exist at the paths in the settings. Preview freezes
source-order subsets and writes content-addressed workload and config files under
`runs/`; it does not start inference. GPQA prompt overrides require the already
installed local tokenizer and recount tokens locally. Source prepared files are not
changed.

```sh
source .venv/bin/activate
python -m confiron_metal.campaign preview
python -m confiron_metal.campaign preview --settings experiments/metal_settings.py --concurrency 2
python -m confiron_metal.campaign preview --all-levels
python -m confiron_metal.campaign doctor --concurrency 1
python -m confiron_metal.campaign baseline --concurrency 1
python -m confiron_metal.campaign optimize --concurrency 1
python -m confiron_metal.campaign optimize --all-levels
python -m confiron_metal.campaign validate --concurrency 1
python -m confiron_metal.campaign report
python -m confiron_metal.campaign inspect --study runs/YOUR_STUDY_ID
```

Use a real directory in place of `runs/YOUR_STUDY_ID`. `inspect` reads the saved Optuna
study and prints trial states, named parameters, metrics, matched baselines,
constraints, accuracy and the best feasible trial, without inference. `report`
reads saved evidence across the output directory and writes report files. Doctor is
non-probing; no pre-probe is required. Ctrl+C requests CLI cancellation and engine
worker cleanup. Existing package scheduling, independent engine restarts, baseline
refresh, scoring and aggregation remain in charge.

The runner merges all three search dictionaries, with later dictionaries
overriding earlier choices; edit/remove dimensions in those dictionaries directly.
At concurrency 1 capacity is fixed to 1; at higher concurrency capacity choices
below client concurrency are removed. Random, TPE and GP sample named dimensions directly.
TurboQuant and speculation default off. The objective remains single-objective;
constraints apply separately. `TRIALS` is the number of additional proposals per
optimize invocation, not a total study budget. Source or runtime changes can create
a new study identity. W&B uses the package's stable per-study run, charts and result
artifacts; tracking errors do not stop the local experiment. Its online destination
is printed before launch when tracking is enabled. Tracking is off by default.

To optimize aggregate measured output throughput, use `--objective output_tokens_per_s`.
Higher is better. It is total generated output tokens divided by measured request-phase
wall time, averaged across independent restarts. Differences in output lengths affect
this metric. TTFT, TPOT, and any configured accuracy constraints still apply; the
three-latency Pareto report remains separate. The default objective is `p95_e2e_s`.

## Command-line overrides

Settings file values are defaults. Repeatable `--set SETTING=JSON` overrides
exposed uppercase settings; explicit flags override `--set`. Repeatable
`--param NAME=JSON_LIST` takes precedence over all search dictionaries for that
parameter. No settings file is modified. Use `--help` for the full option list.
Paths passed as overrides are relative to the terminal working directory.

`CAMPAIGN_TAG` / `--campaign-tag` is written at the top level of the campaign
config and changes study identity. Reuse a tag and matching measurement settings
to resume; choose a distinct tag for a fresh study. `WANDB_RUN_NAME` /
`--wandb-run-name` only changes the display name. W&B group defaults to the
campaign tag unless `WANDB_GROUP` / `--wandb-group` is set.

Preview a GPQA GP campaign with reduced ranges. Set `GPQA_CONFIG` below to the
path printed by [GPQA preparation](../docs/gpqa.md).

```sh
GPQA_CONFIG="data/gpqa/prepared/YOUR_PREPARATION_ID/config.json"
python -m confiron_metal.campaign preview \
  --campaign-tag qwen4b-gp-fresh-02 \
  --wandb-run-name qwen4b-gp-fresh-02-c1 \
  --dataset gpqa \
  --gpqa-config "$GPQA_CONFIG" \
  --sampler gp --concurrency 1 --trials 20 --repeats 1 \
  --requests 16 --heldout-requests 64 \
  --baseline-interval 2 --baseline-gpu-memory-utilization 0.65 \
  --param 'enable_chunked_prefill=[true]' \
  --param 'max_num_batched_tokens=[256,512,1024,2048,4096]' \
  --param 'MLX_MAX_MB_PER_BUFFER=[null,256,512]'
```

Replace `preview` with `optimize` when ready to launch using exactly those flags.
`--requests` and `--heldout-requests` apply to the selected dataset and selected
concurrency levels. Counts are per engine restart, not per client. `--all-levels`
uses the configured `LEVELS`; override them with `--set 'LEVELS=[1,2,4]'`.

Other direct flags include `--model-path`, `--context-length`,
`--startup-trials`, `--objective`, `--accuracy-margin`, `--max-output-tokens`,
`--warmup-waves`, `--thinking` / `--no-thinking`, `--gpqa-answer-instruction`,
`--wandb-mode`, and `--wandb-enabled` / `--no-wandb-enabled`. Nullable numeric
flags accept `none`, for example `--accuracy-margin none`.

For additional settings, use JSON values:

```sh
python -m confiron_metal.campaign preview \
  --set 'GPQA_REQUESTS_PER_CONCURRENCY={"1":16,"2":32}' \
  --set 'TELEMETRY={"enabled":false}' \
  --set 'MAX_OUTPUT_TOKENS=64'
```

Overrides do not change the existing measured workload, scheduler, scoring,
feasibility, restart, or sampler semantics. Saved configs and local results remain
content-addressed. Fresh versus resumed status is still determined by study
identity, not the display name or experiment settings filename.
