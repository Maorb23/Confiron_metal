# Provisional search domains

These are candidates to inspect and probe, not a runtime support declaration. The per-experiment capability manifest records installed-source/schema evidence and source hashes. Probe records distinguish rejection, acceptance, normalization and execution evidence. Full effective configurations are deduplicated after worker normalization.

| Parameter | Provisional values |
|---|---|
| `max_num_seqs` | `[1, 2, 4, 8]` |
| `max_num_batched_tokens` | `[256, 512, 1024, 2048, 4096, 8192]` |
| `gpu_memory_utilization` | `[0.65, 0.75, 0.85, 0.92]` |
| `enable_prefix_caching` | `[true, false]` |
| `enable_chunked_prefill` | `[true, false]` |
| `async_scheduling` | `[true, false]` |
| `block_size` | `[16, 32, 64]` |
| `VLLM_METAL_DECODE_PIPELINE` | `[0, 1]` |
| `VLLM_METAL_COMPILED_MLP` | `[0, 1]` |
| `VLLM_METAL_DISABLE_GQA_DECODE` | `[0, 1]` |
| `MLX_MAX_OPS_PER_BUFFER` | `[256, 512, 1024, 2000, 4096]` |
| `MLX_MAX_MB_PER_BUFFER` | `[null, 256, 512, 1024, 2000]` |
| `VLLM_METAL_GDN_LAZY_KERNELS` | `[0, 1]` |
| `VLLM_METAL_NATIVE_SAMPLING` | `[0, 1]` |
| `VLLM_METAL_DISABLE_NAX` | `[0, 1]` |
| `VLLM_METAL_NAX_GQA_PREFILL` | `[0, 1]` |
| `VLLM_METAL_GGUF_FAST_QMV` | `[0, 1]` |
| `VLLM_METAL_MLA_KERNEL` | `[0, 1]` |

Client concurrency is an experiment condition, not a sampled parameter. Capacity search is opt-in. The built-in finite space proposes concurrency, twice concurrency and four times concurrency, subject to local probes. In a sampled space, supply your own capacity values. Batch budgets require enough sequence slots and unchunked prefills must fit the context. Memory admission reserves explicit headroom against total and currently available unified memory. Hybrid logical block sizes can normalize upward; worker evidence captures logical and effective kernel sizes.

Prefix caching is evaluated only with explicitly primed reuse workloads. Native sampling requires nongreedy generation. GDN, MLA, GQA and NAX switches are architecture/geometry gated and need dispatch witnesses. NAX is excluded on the inspected M4 Pro. GGUF_FAST_QMV is excluded from this inspected installation regardless of newer documentation. Advanced compression and speculation use separate opt-in branches and require scored quality constraints.

The initial verified space consists of the specific full configurations in each experiment’s `probes.jsonl`; no Cartesian product is inferred. Source/schema detection alone leaves `accepted` unknown and `effective` unproven in the immutable manifest. A probe adds evidence rather than rewriting history.

## Choose a workflow

Use `search_space.mode: "sample"` to sample named categorical dimensions
directly, as in [the tuning example](../examples/tune.json). Random, TPE and GP
support this mode. No separate probe sweep is required. Invalid or unsupported
combinations can fail at execution, and successful settings still need a dispatch
witness to establish which optional kernel ran.

For a finite search, use `single` for one-knob changes or `grid` for combinations.
Add complete configurations with `search_space.candidates`. Run
`confiron-metal doctor --probe --config YOUR_CONFIG` to probe the selected set or
add `--parameter NAME --value JSON` for a single setting. Use
`--candidate-file candidate.json` with `--probe` for one complete configuration.
Reuse the same config, concurrency and output directory for optimization.
BoTorch works with the finite, locally verified candidate set. Set
`campaign_tag` to start a fresh study when revising the verified candidate set.
