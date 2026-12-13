# GPQA Diamond campaigns

This is a scored reasoning workload. ShareGPT remains available for conversational
latency measurements. Preparation and inference are separate; nothing downloads
or runs automatically.

Use the original GPQA Diamond CSV (or a JSON array/JSONL export with `Question`,
`Correct Answer`, and `Incorrect Answer 1`, `2`, `3`). Main is not substituted for
Diamond. Source membership is supplied by your explicit local export; the
preparer records its hash and declared config, rather than verifying it remotely.

Prepare from the repository root after [base setup](../README.md#run-your-first-local-benchmark).
Put your GPQA Diamond export at the path below. The example uses the quickstart
model. Change the model path and revision together to use another checkpoint.

```bash
uv pip install --python .venv/bin/python -e '.[datasets]'
REVISION=2fc06364715b967f1860aea9cf38778875588b17
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/$REVISION"
.venv/bin/python scripts/prepare_gpqa.py \
  --input data/gpqa/raw/gpqa_diamond.csv \
  --model "$MODEL" \
  --revision "$REVISION" \
  --train 128 --heldout 64 \
  --context 4096 --max-prompt-tokens 2048 --max-output-tokens 512 \
  --no-thinking --seed 0
```

The preparation script loads the tokenizer and GPQA export from local files.

The script prints a content-addressed `config.json` under `data/gpqa/prepared/`.
The manifest pins source bytes (or a supplied `--source-revision`), tokenizer
assets, seeded question selection, choice ordering, scorer version and workload
budgets. It removes duplicate question text before shuffling choices and
partitioning. Each question appears in exactly one partition. Both splits are
immutable. Tokenizer/chat-template filtering reserves the output budget.
Diamond has 198 questions; the default 128/64 split uses up to 192 eligible
questions. Filtering may leave fewer: reduce the requested counts if needed.
These partitions support tuning and held-out checks, not a full-set GPQA score.

Use the printed path with `confiron-metal baseline --config PATH`. To tune from
the [notebook](../notebooks/metal_campaign.ipynb), set these controls.

```python
DATASET = "gpqa"
GPQA_CONFIG = ROOT / "data/gpqa/prepared/<printed-digest>/config.json"
GPQA_REQUESTS_PER_CONCURRENCY = {1: 16, 2: 16, 4: 16, 8: 16}
GPQA_HELDOUT_REQUESTS_PER_CONCURRENCY = {1: 64, 2: 64, 4: 64, 8: 64}
MAX_OUTPUT_TOKENS = None  # Retain prepared 512-token limit
THINKING = False
ACCURACY_MARGIN = 0.0  # No measured score drop; None logs accuracy without a constraint
```

Set `MODEL_PATH`, `MODEL_REVISION`, and `TOKENIZER_REVISION` to the checkpoint
used for preparation. Rerun the settings and run-helper cells before launching. Changing thinking or
output budgets changes the workload; for larger budgets reprepare with matching
length limits. Each run stores those controls in its config and identity.

The checker is adapted from `llm-optimizer-trt`: it accepts a standalone choice
or an explicit final-answer line. Examples: `C`, `**C**`, `<c>`, `(C)`,
`Final answer: **C**`, `Final answer: <c>`. Choice labels are case insensitive.
It does not scan arbitrary reasoning for letters. Conflicting final answers,
missing answers and text after an explicit final answer score zero. Invalid
answers remain in the denominator; scorer infrastructure errors fail the attempt.
Generated reasoning is not used as the answer. `scores.jsonl` retains predicted
choices and per-request accuracy beside `requests.jsonl`.

The notebook, reports and W&B show `accuracy` (0–1) and `accuracy_n`. Restart
aggregation reports mean accuracy and mean scored count per restart. Constraints
compare candidate and matched-baseline point estimates after generation; they
do not stop generation or establish statistical non-inferiority. At 16 questions,
one answer changes accuracy by 6.25 percentage points. Check finalists on the
held-out partition with larger counts and repeats.

## Answer instruction

`GPQA_ANSWER_INSTRUCTION` in the notebook campaign settings exposes the full
final instruction. The default asks for exactly `Final answer: <LETTER>` with
no explanation. Set it to `None` to keep the instruction in the prepared source.
When you launch, `prepare_config()` creates new immutable selected-workload files
with the edited instruction and recounts token lengths using the local tokenizer.
It preserves the original question order, choices, references and source files.
The resulting dataset hashes and recorded `gpqa_answer_instruction` create a new
study identity. Existing prepared sources work without rerunning CSV preparation.

The standalone preparation script also accepts `--answer-instruction "your text"`
and records the instruction in its frozen manifest and config. New preparations
use the same concise default. For fast direct-answer campaigns, set the notebook
`MAX_OUTPUT_TOKENS = 64` and keep `THINKING = False`. Prompt compliance is not
guaranteed; inspect final answers and truncation before interpreting accuracy.
