# Architecture and reproducibility contract

`capabilities` inspects the selected installed packages and source; `spaces` defines provisional domains and eligibility. `adapter` controls fresh server process groups and captures normalized settings after vLLM's platform checks. Worker cache alignment can change later; retain logs and worker evidence when making kernel-size claims. `benchmark` owns deterministic waves, streamed measurements, dataset manifests and scoring. `optimization` owns serial Optuna ask/tell, constraints, noisy acquisition and independent restart replication. `storage`, `telemetry` and `reporting` preserve evidence.

The experiment directory hash scopes SQLite, rejected configurations, baseline conditions and immutable artifacts. Invocation budgets are append-only and may change on resume; model/workload/runtime identities may not. Optuna execution is serial even when the workload has multiple concurrent requests. Interrupted RUNNING trials become FAIL on resume. Deterministic orchestration means frozen request ordering and seeded proposals within a run; restarting an Optuna sampler can restart its RNG stream, so exact uninterrupted-versus-resumed proposal equivalence is not asserted. Completed effective candidates are deduplicated.

Server E2E is measured from client dispatch to stream completion. TTFT starts at dispatch and ends at the first nonempty content or reasoning delta. TPOT uses `(last_content_arrival-first_content_arrival)/(completion_tokens-1)` with authoritative server usage; role-only chunks do not count as tokens. It is an average within-request decode token time. SSE coalescing and hidden tokens can limit precision; raw events are retained. Empty, incomplete, single-token or missing-usage streams are failed rather than assigned an invented TPOT. Throughput uses total completed output tokens over measured wave wall time. Warmup and priming are excluded.

The memory preflight reserves explicit OS headroom and estimates dense KV requirements conservatively, counting hybrid layers as full attention. Actual engine allocation/profile, memory pressure, compression and swap remain authoritative. A candidate that starts but produces pressure or swapping is evidence, not automatically a memory-safe optimum.

## Workloads and campaign objectives

A workload config points to training and held-out JSONL files. Each row has a unique
`id` and chat `messages`. Add `task` and `reference` for a supported scorer. The
runner hashes both files’ parsed contents and rejects prompts shared by the two
splits. Relative dataset paths resolve from the config directory. Model paths
refer to a prepared local directory, with separate pinned model and tokenizer
revisions. See [ShareGPT](sharegpt.md) and [GPQA](gpqa.md) for preparation examples.

The fixed wave scheduler dispatches up to the configured client concurrency in
dataset order and waits for each wave to finish. Fresh-prefix workloads clear the
prefix cache after warmup. Reuse workloads prime the measured prompts. The
throughput denominator is elapsed time across all measured waves, including the
wait for slower requests in each wave. The numerator is server-reported
completion tokens. Output length can affect throughput, so compare output token
counts and hold generation settings fixed when comparing configurations.

Choose one objective per study. `p95_e2e_s`, `p95_ttft_s` and `p95_tpot_s` are
minimized. `output_tokens_per_s` is maximized. Each measurement averages the
metrics from independent engine restarts, so an aggregate p95 in a report is
the mean of restart-level p95s. TTFT and TPOT regression limits default to 10%
against the matched baseline. `accuracy_margin` optionally limits the absolute
score drop and requires scores for every measured request. A constraint pass
describes the measured point estimates. Finalist validation repeats the paired
comparison on held-out prompts.

## Installation and saved state

The checkout installer installs the editable package from `pyproject.toml`
and points the optimizer environment at the selected Metal runtime's
site-packages. Engine processes use the original runtime executable.
Add optional dependencies with `uv pip install --python .venv/bin/python -e '.[EXTRA]'`
from the checkout, replacing `EXTRA` with the extra name. The checked-in
`uv.lock` predates the GP, datasets and W&B extras and records an earlier
dependency resolution. The installer resolves current metadata directly.
`inspected-runtime.freeze.txt` records the dependencies of the original measured
Metal runtime.

SQLite holds trial state. Per-attempt directories retain requests, scores,
logs, telemetry and resolved engine settings. Source, model assets, workloads
and measurement conditions participate in study identity. Run budgets and
tracking settings can change on resume. Keep local artifacts private when they
contain prompts, responses or machine details.
