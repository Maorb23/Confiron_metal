"""Prepare a local GPQA Diamond CSV/JSON/JSONL into frozen scored workloads.

No downloads or inference. Uses the original repository's seeded choice adapter.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
from collections import Counter
from pathlib import Path

from confiron_metal.benchmark.datasets import adapt, canonical, digest, pinned_revision
from confiron_metal.benchmark.gpqa import DEFAULT_ANSWER_INSTRUCTION, replace_answer_instruction
from confiron_metal.benchmark.scorers import SCORER_VERSION
from confiron_metal.storage import immutable


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_rows(path):
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON array of original GPQA rows")
        return rows
    raise ValueError("Use a local GPQA CSV, JSON array, or JSONL export")


def prepare(args):
    from transformers import AutoTokenizer

    if args.dataset_config != "gpqa_diamond":
        raise ValueError("Select gpqa_diamond explicitly; main is not a Diamond substitute")
    if min(args.train, args.heldout, args.warmup) < 1 or args.max_output_tokens < 2:
        raise ValueError("Positive counts/warmup and at least two output tokens required")
    if not 1 <= args.max_prompt_tokens <= args.context - args.max_output_tokens:
        raise ValueError("Prompt and output budgets must fit context")
    if args.accuracy_margin is not None and not 0 <= args.accuracy_margin <= 1:
        raise ValueError("accuracy-margin must be a score drop in [0, 1]")
    source = Path(args.input).expanduser().resolve()
    model = Path(args.model).expanduser().resolve()
    source_sha = file_hash(source)
    revision = pinned_revision(args.revision)
    source_revision = pinned_revision(args.source_revision or "sha256:" + source_sha)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True,
                                              trust_remote_code=False)
    originals = read_rows(source)
    # Deduplicate question text BEFORE choice shuffling and partitioning.
    unique, seen = [], set()
    excluded = Counter()
    for row in originals:
        question = row.get("Question")
        fields = [question, row.get("Correct Answer")] + [row.get(f"Incorrect Answer {i}")
                                                        for i in range(1, 4)]
        if not all(isinstance(value, str) and value.strip() for value in fields):
            raise ValueError("GPQA rows require Question, Correct Answer, Incorrect Answer 1/2/3")
        signature = digest(question.strip())
        if signature in seen:
            excluded["duplicate_question"] += 1
            continue
        seen.add(signature)
        unique.append((signature, row))
    unique.sort(key=lambda item: item[0])
    random.Random(args.seed).shuffle(unique)
    selected, lengths = [], []
    for signature, row in unique:
        example = adapt(row, "gpqa_diamond", example_id="gpqa-" + signature, seed=args.seed)
        messages = replace_answer_instruction(example.payload["messages"], args.answer_instruction)
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=args.thinking, return_dict=False)
        if not 1 <= len(tokens) <= args.max_prompt_tokens:
            excluded["prompt_length"] += 1
            continue
        selected.append({"id": example.example_id, "messages": messages,
                         "task": "gpqa_diamond", "reference": example.reference,
                         "prompt_tokens": len(tokens)})
        lengths.append(len(tokens))
        if len(selected) == args.train + args.heldout:
            break
    if len(selected) != args.train + args.heldout:
        raise ValueError(f"Only {len(selected)} eligible unique questions; requested "
                         f"{args.train + args.heldout}. Reduce split sizes. Exclusions: {dict(excluded)}")
    train, heldout = selected[:args.train], selected[args.train:]
    manifest = {
        "schema": 1, "preparer": "gpqa-diamond-v2", "answer_instruction": args.answer_instruction.strip(), "dataset": args.dataset_id,
        "dataset_config": args.dataset_config, "source": str(source),
        "source_sha256": source_sha, "source_revision": source_revision,
        "seed": args.seed, "model": str(model), "tokenizer_revision": revision,
        "tokenizer_asset_hashes": {
            str(path.relative_to(model)): file_hash(path)
            for path in sorted(model.rglob("*")) if path.is_file()
            and ("token" in path.name or "template" in path.name or path.name == "config.json")
            and path.suffix in {".json", ".jinja", ".model", ".txt"}
        },
        "transformers": importlib.metadata.version("transformers"), "scorer_version": SCORER_VERSION,
        "selection": "Deduplicate question text, sort by hash, seeded permutation, then partition",
        "choice_order": "random.Random(seed:stable-question-id); frozen per question",
        "context": args.context, "max_prompt_tokens": args.max_prompt_tokens,
        "max_output_tokens": args.max_output_tokens, "thinking": args.thinking,
        "warmup": args.warmup, "accuracy_margin": args.accuracy_margin, "train_count": len(train), "heldout_count": len(heldout),
        "train_sha256": digest(train), "heldout_sha256": digest(heldout),
        "observed_prompt_tokens": {"min": min(lengths), "max": max(lengths),
                                   "mean": sum(lengths) / len(lengths)},
        "excluded": dict(excluded), "accuracy": "Exact final-choice accuracy; ambiguous/missing = 0",
        "base_config_sha256": file_hash(Path(args.base_config)),
    }
    output = Path(args.output).expanduser().resolve() / digest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        path = output / name
        content = "".join(canonical(row) + "\n" for row in rows)
        if path.exists():
            if path.read_text() != content:
                raise ValueError(f"Frozen workload differs: {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)
    immutable(output / "manifest.json", manifest)
    base = json.loads(Path(args.base_config).read_text())
    base.update({"model": str(model), "model_revision": revision, "tokenizer_revision": revision,
                 "context": args.context, "dataset": str(output / "train.jsonl"),
                 "heldout": str(output / "heldout.jsonl"), "scorer": {}, "accuracy_metric": "accuracy",
                 "dataset_provenance": {"dataset": args.dataset_id, "config": args.dataset_config,
                                        "revision": source_revision, "manifest_sha256": digest(manifest)},
                 "gpqa_answer_instruction": args.answer_instruction.strip(),
                 "chat_template_kwargs": {"enable_thinking": args.thinking}, "seed": args.seed})
    base.setdefault("generation", {}).update({"max_tokens": args.max_output_tokens,
                                               "temperature": 0.0, "seed": args.seed})
    base.setdefault("workload", {}).update({"prefix": "fresh", "warmup": args.warmup})
    base.setdefault("optimization", {})["accuracy_margin"] = args.accuracy_margin
    immutable(output / "config.json", base)
    print(json.dumps({"config": str(output / "config.json"), "manifest": manifest}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Existing local GPQA Diamond CSV/JSON/JSONL")
    parser.add_argument("--model", required=True, help="Local model/tokenizer directory")
    parser.add_argument("--revision", required=True, help="Pinned model/tokenizer source revision")
    parser.add_argument("--dataset-id", default="Idavidrein/gpqa")
    parser.add_argument("--dataset-config", default="gpqa_diamond", choices=["gpqa_diamond"])
    parser.add_argument("--source-revision", help="Pinned source revision; defaults to local file SHA256")
    parser.add_argument("--base-config", default="examples/smoke.json")
    parser.add_argument("--output", default="data/gpqa/prepared")
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--heldout", type=int, default=64)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--answer-instruction", default=DEFAULT_ANSWER_INSTRUCTION,
                        help="Final instruction appended to each GPQA question")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--accuracy-margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
