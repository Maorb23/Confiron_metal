# Prepare a real ShareGPT latency workload

The dataset is the ShareGPT Vicuna JSON referenced in the [official vLLM benchmarking documentation](https://docs.vllm.ai/en/latest/benchmarking/cli/). Preparation is explicit and does not launch inference.

After the [base setup](../README.md#run-your-first-local-benchmark), run from the
repository root. This example uses the same pinned model as the quickstart. Change
`MODEL` and `REVISION` together to use a different prepared snapshot.

```sh
uv pip install --python .venv/bin/python -e '.[datasets]'
uvx --from huggingface-hub hf download --repo-type dataset anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json --revision d0b3d00ce89feef10007c44035ed3bf2d0992c74 --local-dir data/sharegpt/raw

REVISION=2fc06364715b967f1860aea9cf38778875588b17
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/$REVISION"
.venv/bin/python scripts/prepare_sharegpt.py \
  --input data/sharegpt/raw/ShareGPT_V3_unfiltered_cleaned_split.json \
  --model "$MODEL" --revision "$REVISION" \
  --train 256 --heldout 128 --context 4096 \
  --min-prompt-tokens 32 --max-prompt-tokens 2048 --max-output-tokens 128
```

Use the printed `config` path with `confiron-metal baseline --config PATH`, or
set `SHAREGPT_CONFIG` in the [notebook](../notebooks/metal_campaign.ipynb). If
you use the notebook, set its model path and both revisions to match the
prepared tokenizer. Keep `CONTEXT_LENGTH=4096`, `PREFIX_MODE='fresh'`, and `ACCURACY_MARGIN=None`. The generated config uses eight workload warmup waves, greedy sampling, and a 128-token maximum output budget; ensure notebook overrides do not replace these unintentionally. Recreate the notebook functions/config before launching a campaign. Use `run('baseline', CONCURRENCY)` to inspect restart variability before spending time on an optimization sweep.

Selection uses a seeded permutation and the first user turn of conversations beginning with a user/assistant pair. It deduplicates prompt messages before splitting, counts model chat-template tokens with thinking disabled, and filters instead of truncating. The reference assistant answer is not passed to the model or scored. This is a single-turn latency workload, not conversation replay or an accuracy benchmark. Actual output lengths can be shorter than the cap because EOS is allowed; request outputs and authoritative token counts remain evidence.

Prepared JSONL, source/tokenizer hashes, counts, length statistics, seed and configuration are stored under a content-addressed directory. Raw/prepared data are ignored by git. A larger workload reduces small-sample quantile noise but does not itself eliminate memory pressure or system interference. At concurrency one, generation can dominate campaign duration; inspect one baseline group before choosing the full trial budget.
