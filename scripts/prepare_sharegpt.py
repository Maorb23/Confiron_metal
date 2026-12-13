"""Prepare frozen single-turn ShareGPT latency workloads; never launch inference."""

import argparse
import hashlib
import importlib.metadata
import json
import random
import re
from collections import Counter
from pathlib import Path

from confiron_metal.benchmark.datasets import canonical, digest
from confiron_metal.storage import immutable


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare(args):
    from transformers import AutoTokenizer

    source = Path(args.input).expanduser().resolve()
    model = Path(args.model).expanduser().resolve()
    revision = args.revision or model.name
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Supply --revision with the pinned 40-character model/tokenizer commit")
    if min(args.train, args.heldout, args.min_prompt_tokens, args.max_output_tokens) < 1:
        raise ValueError("Sample counts and token budgets must be positive")
    if args.max_prompt_tokens < args.min_prompt_tokens:
        raise ValueError("max-prompt-tokens must be >= min-prompt-tokens")
    if args.max_prompt_tokens + args.max_output_tokens > args.context:
        raise ValueError("Prompt plus output budgets must fit context")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model), local_files_only=True, trust_remote_code=False,
    )
    records = json.loads(source.read_text())
    if not isinstance(records, list):
        raise ValueError("Expected the original ShareGPT JSON array")
    indices = list(range(len(records)))
    random.Random(args.seed).shuffle(indices)
    selected, lengths, seen = [], [], set()
    excluded = Counter()
    for index in indices:
        record = records[index]
        conversation = record.get("conversations", []) if isinstance(record, dict) else []
        if (
            len(conversation) < 2
            or not all(isinstance(turn, dict) for turn in conversation[:2])
            or conversation[0].get("from") not in {"human", "user"}
            or conversation[1].get("from") not in {"gpt", "assistant"}
        ):
            excluded["not_initial_user_assistant_pair"] += 1
            continue
        prompt = conversation[0].get("value")
        if not isinstance(prompt, str) or not prompt.strip():
            excluded["empty_or_nontext_prompt"] += 1
            continue
        messages = [{"role": "user", "content": prompt}]
        signature = digest(messages)
        if signature in seen:
            excluded["duplicate_prompt"] += 1
            continue
        tokens = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        if not args.min_prompt_tokens <= len(tokens) <= args.max_prompt_tokens:
            excluded["prompt_length"] += 1
            continue
        seen.add(signature)
        selected.append({"id": f"sharegpt-{index}-{signature[:12]}", "messages": messages})
        lengths.append(len(tokens))
        if len(selected) == args.train + args.heldout:
            break
    if len(selected) < args.train + args.heldout:
        raise ValueError(
            f"Only {len(selected)} eligible unique prompts; "
            f"requested {args.train + args.heldout}. Exclusions: {dict(excluded)}"
        )
    train, heldout = selected[:args.train], selected[args.train:]
    manifest = {
        "schema": 1,
        "source": str(source), "source_sha256": file_hash(source),
        "dataset": "anon8231489123/ShareGPT_Vicuna_unfiltered",
        "seed": args.seed, "model": str(model), "tokenizer_revision": revision,
        "transformers": importlib.metadata.version("transformers"),
        "tokenizer_asset_hashes": {
            str(p.relative_to(model)): file_hash(p)
            for p in sorted(model.rglob("*")) if p.is_file()
            and ("token" in p.name or "template" in p.name or p.name == "config.json")
            and p.suffix in {".json", ".jinja", ".model", ".txt"}
        },
        "selection": "Seeded source-order permutation; first user turn only; unique prompts",
        "min_prompt_tokens": args.min_prompt_tokens,
        "max_prompt_tokens": args.max_prompt_tokens,
        "observed_prompt_tokens": {
            "min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths),
        },
        "context": args.context, "max_output_tokens": args.max_output_tokens,
        "train_count": len(train), "heldout_count": len(heldout),
        "train_sha256": digest(train), "heldout_sha256": digest(heldout),
        "excluded_in_scanned_records": dict(excluded),
        "accuracy": "Not scored; reference answers are not accuracy ground truth",
        "output_length": "Fixed maximum budget; early EOS is allowed",
    }
    output = Path(args.output).expanduser().resolve() / digest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        path = output / name
        content = "".join(canonical(row) + "\n" for row in rows)
        if path.exists():
            if path.read_text() != content:
                raise ValueError(f"Frozen dataset mismatch: {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)
    immutable(output / "manifest.json", manifest)
    base = json.loads(Path(args.base_config).read_text())
    base.update({
        "model": str(model), "model_revision": revision, "tokenizer_revision": revision,
        "context": args.context, "dataset": str(output / "train.jsonl"),
        "heldout": str(output / "heldout.jsonl"), "scorer": {},
    })
    base.setdefault("generation", {}).update({
        "max_tokens": args.max_output_tokens, "temperature": 0.0, "seed": args.seed,
    })
    base.setdefault("workload", {}).update({"prefix": "fresh", "warmup": 8})
    base.setdefault("optimization", {})["accuracy_margin"] = None
    base["seed"] = args.seed
    immutable(output / "config.json", base)
    print(json.dumps({"config": str(output / "config.json"), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True, help="Local pinned model/tokenizer snapshot")
    parser.add_argument("--revision")
    parser.add_argument("--base-config", default="examples/smoke.json")
    parser.add_argument("--output", default="data/sharegpt/prepared")
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--heldout", type=int, default=128)
    parser.add_argument("--min-prompt-tokens", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    prepare(parser.parse_args())
