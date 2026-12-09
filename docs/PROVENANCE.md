# Source and extraction

Derived from Confiron / llm-optimizer-trt at revision `d1fb04cbf5aee0873b710bc449e34d75817a2ce8`. Exact source repository URL, committed hashes, extracted working-file hashes and dirty-state flags are in `provenance.json`. Existing uncommitted changes in the source checkout were not edited.

* `benchmark/datasets.py`: extracted v4 canonical serialization, immutable dataset manifests, source adapters, sampling, deduplication and held-out partitioning. Retains original behavior (with formatting changes) and the attribution to `hf_validator/web/infiro_platform/workloads.py` in its module documentation.
* `benchmark/scorers.py`: extracted v4 strict final-answer, JSON extraction, container-isolated code evaluation and aggregate quality scorers. Code evaluation still requires an explicitly digest-pinned CPU container; generated code is never executed on the host.
* `benchmark/runtime.py`: extracted only `Generation` and `Completion` dataclasses from v4 runtime. Engine adapters and launch/telemetry dependencies were removed.
* `optimization/botorch.py`: adapted scalar qLogNEI from `experiment/lab.py`. Uses verified one-hot discrete choices instead of continuous acquisition optimization; preserves inferred observation noise, standardized outcomes and scalar objective semantics. Constraints are evaluated after measurement.
* Streaming/metrics, persistence, configuration identity, failure handling, replication and reporting were rewritten around the reusable Confiron contracts to remove CUDA/NVML, remote and multi-GPU orchestration, other engine adapters and their configuration assumptions. These modules are not copied GPU adapters with renamed flags.

All modifications in this standalone repository are marked by this document and its git history. The upstream Apache-2.0 LICENSE is included unchanged. No upstream NOTICE file was found. The user requested a private local repository; no remote is configured.

