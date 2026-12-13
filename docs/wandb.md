# W&B study tracking

The standalone tracker adapts the failure-isolated pattern from
`llm-optimizer-trt`. It has no dependency on that repository. Local SQLite and
append-only attempt evidence remain authoritative.

Tracking is optional and disabled by default. Install it from the checkout root.
Sign in if you plan to use online mode.

```bash
uv pip install --python .venv/bin/python -e '.[wandb]'
.venv/bin/wandb login
```

Notebook controls:

```python
WANDB_ENABLED = True
WANDB_PROJECT = "local-inference"
WANDB_ENTITY = None  # Account/team; None uses W&B's configured default
WANDB_MODE = "online"  # offline or disabled also supported
WANDB_GROUP = None  # Defaults to campaign_tag
```

Equivalent config:

```json
{"wandb": {"enabled": true, "project": "local-inference", "entity": null,
           "mode": "online", "group": null, "name": null}}
```

Online mode uses one stable W&B run ID per study, shared by optimization,
baseline and validation invocations. Changing concurrency changes the study.
Tracking settings are excluded from experiment identity. Online resumes skip
trial numbers already logged; saved terminal trials can be replayed. Trial number
is a hidden custom axis: it remains available for plots without a standalone panel.
Offline invocations save separate local segments; W&B does not resume offline
runs. For one consolidated online history, import the final saved study instead
of treating offline segments as resumable runs.

During execution, scalar history includes current objective, best objective,
best feasible objective, parameters, state, feasibility, failure reason, accuracy,
scored count, latency, throughput and matched-baseline metrics. Speedup is matched
baseline E2E divided by candidate E2E. It is reported only for completed trials.
Individual engine attempts are retained locally, but no `attempt/*` metrics are
sent to W&B. Trial logging happens after measurement, outside the request timing loop.

At shutdown, the run receives:

- Objective/best-feasible progress, candidate-versus-baseline latency, accuracy,
  throughput, speedup, accuracy/latency and latency tradeoff charts.
- A summary/report artifact retaining all trial results and a feasible
  three-latency-metric Pareto table. No `results/trials` dashboard table is logged.
  This is postprocessing, not multiobjective optimization.
- Model path, quantization metadata, model asset/source hashes, runtime/hardware,
  dataset identities, scorer version, request counts, repeats, generation controls,
  selected search dimensions and baseline settings in run configuration.

Custom chart backing tables and their metadata are marked hidden to avoid
extra automatic panels; interactive charts remain visible. W&B may retain old
panels in existing workspaces: removing a logging key does not delete saved
workspace panels. Changes apply to newly launched processes, including imports.

Existing studies can be uploaded without inference:

```bash
.venv/bin/confiron-metal-wandb \
  --study runs/YOUR_STUDY_ID --project local-inference
```

Replace `YOUR_STUDY_ID` with the saved directory name. Add `--entity <account-or-team>` if needed, or `--mode offline` for local logging.
The importer reads saved configs/capabilities/SQLite; it does not inspect a new
runtime, modify trials, start an engine, or download a model/dataset.

Offline files live below `runs/<study-id>/wandb/`. Upload a chosen offline run
later with `wandb sync <offline-run-directory>`.

Dependencies are optional. Initialization, logging, artifact or shutdown failures
warn and preserve the local campaign. No raw dataset rows, prompts, generated
answers, model weights, engine logs or API keys are included in uploaded artifacts.
This implementation does not change project visibility or repository hosting.

API references: [W&B SDK](https://github.com/wandb/wandb),
[line-series charts](https://github.com/wandb/wandb/blob/main/wandb/plot/line_series.py),
[offline logging](https://github.com/wandb/docs/blob/main/docs/models/ref/cli/wandb-offline.mdx).
