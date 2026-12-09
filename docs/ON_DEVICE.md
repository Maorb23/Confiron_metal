# On-device verification — 2026-12-09

The model ran on the Apple GPU through MLX/Metal on an Apple M4 Pro with 48 GiB unified memory and macOS 27.0. Engine logs confirm `MLX device set to: Device(gpu, 0)`. The core package label `vLLM 0.33.0+cpu` does not describe the Metal plugin's model execution device. Versions: vllm-metal 0.33.0, vLLM 0.33.0+cpu, MLX 0.32.4.

Model: **Qwen/Qwen3.5-0.8B**, model/tokenizer revision `2fc06364715b967f1860aea9cf38778875588b17`. Model and tokenizer asset hashes, package inventories, installed source/kernel hashes, launch arguments and normalized worker cache layouts are preserved in the manifests. Weights are not bundled.

## Baseline, optimization and held-out validation

Separate studies ran at client concurrency 1 and 2. Engine sequence capacity matched client concurrency. Each study used 8 synthetic training prompts, 8 disjoint held-out prompts, a 512-token context, greedy seeded generation with a 16-token output budget, dedicated warmup at the selected concurrency, fresh-prefix measurement, two independent restarts per configuration, and interleaved baseline repetitions. These latency-only studies did not enable the optional accuracy constraint.

| Concurrency | Finalist | Baseline E2E p95 (s) | Candidate E2E p95 (s) | Baseline output tok/s | Candidate output tok/s | Held-out TTFT/TPOT limits |
|---|---|---:|---:|---:|---:|---|
| 1 | `{"max_num_batched_tokens": 1024}` | 0.30549 | 0.54203 | 66.98 | 53.87 | Rejected |
| 2 | `{"MLX_MAX_OPS_PER_BUFFER": 256}` | 0.42049 | 0.39980 | 95.50 | 97.39 | Passed |

Values are means of restart-level p95 values, not pooled-request quantiles. The concurrency-1 training finalist regressed on held-out examples and was rejected. The concurrency-2 finalist passed the configured 10% TTFT/TPOT regression limits on this small fixture. This is a workflow smoke result, not a general performance recommendation or an accuracy claim.

![Matched held-out baseline comparison](evidence/concurrency.png)

Each study persisted two complete trials and pruned one duplicate proposal. At concurrency 2 the explicit 1024-token budget normalized to the baseline and was excluded. Hybrid logical cache blocks resolved to 544 tokens with a 32-token kernel block; requested block sizes alone were therefore insufficient configuration identities. Training Pareto frontiers and held-out outcomes are separate evidence.

## Opt-in advanced probes

The scored fixture contains eight small JSON extraction tasks, uses an explicit zero score-drop margin, and compares against interleaved uncompressed, nonspeculative baselines. All six canonical TurboQuant K/V pairs were executed locally at concurrency 1. The observed field-accuracy score was 1.0 for each pair and its baseline. This does not establish quality on a representative corpus. Probe profiling is excluded from optimization statistics and should not be used to infer speedups.

| Advanced candidate | Execution status | Field accuracy | Drafted / accepted tokens during measurement |
|---|---|---:|---|
| n-gram width 1 | effective | 1.0 | 11.0 / 0.0 |
| n-gram width 2 | effective | 1.0 | 21.0 / 0.0 |
| n-gram width 3 | effective | 1.0 | 31.0 / 0.0 |
| n-gram width 5 | effective | 1.0 | 51.0 / 0.0 |
| TurboQuant q4_0 / q3_0 | effective | 1.0 | not applicable |
| TurboQuant q4_0 / q4_0 | effective | 1.0 | not applicable |
| TurboQuant q5_0 / q3_0 | effective | 1.0 | not applicable |
| TurboQuant q5_0 / q4_0 | effective | 1.0 | not applicable |
| TurboQuant q8_0 / q3_0 | effective | 1.0 | not applicable |
| TurboQuant q8_0 / q4_0 | effective | 1.0 | not applicable |

An intermediate nonspeculative baseline was refused by the available-memory/headroom admission check before an engine launched; that failure is retained. Verified n-gram probes proposed tokens but obtained no accepted draft tokens on this short fixture; no speculative speedup is claimed. Raw before/after counters are retained, and the runtime's absent fallback counter is explicitly marked unavailable. Draft-model and MTP pairs were not executed and require their own pinned, eligible pairs and local probes. Advanced configurations are not validated at concurrency 2, 4 or 8 by these results.

## Evidence and tests

* [Study/trial and finalist export](evidence/studies.json)
* [Advanced comparisons](evidence/advanced.json)
* [Complete request, score, log, telemetry, failure and SQLite artifacts](evidence/experiment-artifacts.tar.gz)
* [Campaign Python source](evidence/campaign-source.tar.gz), [advanced-probe source](evidence/advanced-source.tar.gz), [admission-retry source](evidence/admission-retry-source.tar.gz), and [final repository source](evidence/final-source.tar.gz)
* [Verification record](evidence/verification.json) and [artifact checksums](evidence/SHA256SUMS)

Source snapshots preserve the exact code used for each experiment; subsequent changes tightened advanced dispatch witnesses, CLI summaries, and launch-metadata recording. A bounded memory-admission wait now permits macOS to release memory between restarts; persistent pressure is classified as transient rather than permanently rejecting a candidate. Earlier admission failures are retained with their original classifications. The final launch metadata uses an allowlist so inherited authentication variables are not recorded. Existing experiment launch records contained no credential fields.

20 tests passed, covering conditional domains, normalization and deduplication, streaming and incomplete-stream rejection, bounded concurrency, independent process environments and cleanup, persistence/resume, interrupted-trial recovery, failure evidence, immutable manifests, scoring, optional scalar BoTorch acquisition, and notebook code compilation. Ruff checks passed. The supported Homebrew runtime and locked optimizer installation were tested. The runtime interpreter remains separate from optional optimizer/notebook dependencies.

The original Confiron source files retain their inspected hashes. This repository is local, its directory permissions are 0700, and it has no remote. Any future hosted repository must be private.
