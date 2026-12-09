# Results from the completed smoke experiments

Qwen/Qwen3.5-0.8B ran on the Apple M4 Pro GPU through MLX/Metal (vllm-metal 0.33.0, vLLM 0.33.0+cpu, MLX 0.32.4). These are small workflow checks, not a completed broad optimization campaign.

## Search actually run

| Knob | Values execution-probed |
|---|---|
| `max_num_batched_tokens` | 256, 1024 |
| `MLX_MAX_OPS_PER_BUFFER` | 256 |
| Client concurrency (separate studies) | 1, 2 |
| Engine `max_num_seqs` | Fixed to concurrency; not searched |

Each candidate changed one knob relative to runtime defaults; combinations were not searched. Each study made three Optuna proposals, yielding two complete trials and one duplicate-pruned proposal. At concurrency 1, the evaluated choices were token budget 1024 and MLX buffer 256. At concurrency 2, they were MLX buffer 256 and token budget 256; token budget 1024 resolved to the baseline and was excluded. Other provisional knobs and concurrency 4/8 were not searched.

Eight training prompts and eight disjoint held-out prompts used a 512-token context and 16-token output budget. Each measured configuration had two independent engine restarts, dedicated warmup, fresh-prefix measurement, and interleaved baseline repetitions. The main latency fixture was unscored.

## Held-out results

![Held-out comparisons](heldout.png)

| Concurrency | Finalist | E2E p95, baseline → candidate | TTFT change | TPOT change | Throughput change | Decision |
|---|---|---|---|---|---|---|
| 1 | `max_num_batched_tokens=1024` | 305.5 → 542.0 ms (+77.4%) | +30.6% | +90.4% | −19.6% | Rejected |
| 2 | `MLX_MAX_OPS_PER_BUFFER=256` | 420.5 → 399.8 ms (−4.9%) | −8.7% | −4.6% | +2.0% | Passed smoke limits |

Latency reductions are better; throughput increases are better. Bars show mean restart-level metrics; dots show the individual restart values, not confidence intervals. The concurrency-1 finalist exceeded the 10% TTFT/TPOT regression limits. The concurrency-2 finalist warrants a larger confirmation experiment. Restart variability is substantial and eight prompts cannot establish reliable p95 improvement.

## What we did with TurboQuant

TurboQuant compresses the key/value cache; model weights were unchanged. We explicitly tested every pair from K = {q8_0, q5_0, q4_0} and V = {q3_0, q4_0}, at concurrency 1 only.

For each pair we started a fresh engine, captured effective cache/dispatch evidence, warmed up, generated answers to eight scored JSON extraction tasks, and compared field accuracy against an uncompressed baseline with a zero score-drop margin. Baselines used two independent restarts and were repeated between groups of two pairs; each compressed pair received one execution probe.

All six pairs executed and scored 100%, matching their corresponding baselines. These were execution/accuracy probes with dispatch profiling, not held-out performance validation. We did not establish latency improvements, controlled memory savings, or quality on representative datasets. No best TurboQuant pair was selected.

![Advanced probe outcomes](advanced.png)

Separately, n-gram speculative widths 1, 2, 3, 5 ran with synchronous scheduling and decode pipeline disabled. They drafted 11, 21, 31, 51 tokens respectively but accepted zero. All matched baseline field accuracy on the fixture; no speculative speedup was demonstrated. Draft-model and MTP configurations were not run.

## Files and reproduction

- Main raw export: `docs/evidence/studies.json`
- Advanced raw export: `docs/evidence/advanced.json`
- Full artifacts and source snapshots: `docs/evidence/`
- Regenerate these plots without running inference: `.venv/bin/python scripts/plot_results.py` (requires the notebook extra's matplotlib and NumPy).
