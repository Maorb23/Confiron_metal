# Opt-in advanced branches

References: [TurboQuant](https://docs.vllm.ai/projects/vllm-metal/en/latest/turboquant/), [speculative decoding](https://docs.vllm.ai/projects/vllm-metal/en/latest/speculative_decoding/). These pages can be newer than the selected runtime.

Set `spaces.turboquant=true` to expose six canonical K/V pairs, subject to non-MLA architecture and head dimensions 64/128/256/512. Set `spaces.speculative=true` to expose n-gram widths 1/2/3/5. Probe each full configuration at every concurrency using `doctor --probe --candidate-file pair.json`. Both branches require a scored workload and an explicit `optimization.accuracy_margin`. Never infer pair support from individual accepted JSON keys. Baselines omit compression and speculation. Compare scored output accuracy against that uncompressed, nonspeculative baseline, on held-out prompts and independent restarts.

`spaces.verified_model_pairs` accepts explicit speculative dictionaries containing `method`, `model`, and immutable `revision`. No draft or MTP pair is inferred from model names. Installed configuration creation is authoritative for method support. Hybrid targets in the inspected installation only support n-gram speculation on GDN with lazy kernels; other target/method combinations are rejected. Width is `num_speculative_tokens`, not client concurrency. All speculative candidates force `async_scheduling=false` and `VLLM_METAL_DECODE_PIPELINE=0`.

Successful startup is insufficient for advanced eligibility. Until dispatch, cache format, acceptance/fallback and accuracy evidence exists, these branches remain accepted/unproven and do not enter optimization. Keep absent acceptance or fallback counters explicitly unavailable. Do not fabricate acceptance from output speed. The initial smoke campaign exercises the basic scheduler/buffer space; it makes no TurboQuant, speculative speedup, or accuracy claims.

