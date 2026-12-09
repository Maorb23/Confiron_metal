"""Opt-in local execution and accuracy checks for every advanced discrete candidate."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from confiron_metal.capabilities import inspect
from confiron_metal.cli import effect
from confiron_metal.config import identity, load
from confiron_metal.optimization import constraints, evaluate, replicate
from confiron_metal.spaces import advanced, gates
from confiron_metal.storage import append, immutable


def counters(path):
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, value = line.split()[:2]
        base = name.split("{", 1)[0]
        if any(
            term in base for term in ("spec_decode", "draft", "accepted", "fallback")
        ) and base.endswith("_total"):
            result[base] = result.get(base, 0.0) + float(value)
    return result


async def run(args):
    config_path = Path(args.config or f"examples/{args.space}.json")
    config = load(config_path, args.concurrency)
    if not config["spaces"][args.space] or config["optimization"]["accuracy_margin"] is None:
        raise ValueError("Explicitly opt into this space and set an accuracy margin")
    manifest = inspect(config)
    root = Path(args.output).resolve() / identity(config, manifest)
    root.mkdir(parents=True, exist_ok=True)
    immutable(root / "capabilities.json", manifest)
    immutable(
        root / "advanced_executor.json",
        {"sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    )
    append(
        root / "invocations.jsonl",
        {"command": "advanced-probes", "config": config, "selected_widths": args.widths},
    )
    for key in ("dataset", "heldout"):
        immutable(
            root / (key + ".json"),
            [json.loads(x) for x in Path(config[key]).read_text().splitlines() if x.strip()],
        )
    candidates = [
        c
        for c in advanced(config, manifest)
        if ("additional_config" in c) == (args.space == "turboquant")
    ]
    if args.widths:
        if args.space != "speculative":
            raise ValueError("--widths applies only to speculative decoding")
        candidates = [
            c
            for c in candidates
            if c["speculative_config"]["num_speculative_tokens"] in args.widths
        ]
    if not candidates:
        raise ValueError("No eligible advanced candidates for this architecture")
    baseline = None
    results = []
    for index, candidate in enumerate(candidates):
        if index % config["optimization"]["baseline_interval"] == 0:
            config["_phase"] = "baseline"
            baseline = await replicate(config, manifest, root, baseline=True)
            if baseline["status"] != "complete":
                raise RuntimeError("Uncompressed nonspeculative baseline failed")
        reasons = gates(config, manifest, candidate)
        if reasons:
            append(root / "exclusions.jsonl", {"candidate": candidate, "reasons": reasons})
            continue
        config["_phase"] = "doctor"
        evidence = await evaluate(config, manifest, root, candidate)
        status, reasons = effect(candidate, evidence)
        comparison = {
            "candidate": candidate,
            "attempt": evidence["attempt"],
            "status": status,
            "reasons": reasons,
        }
        if evidence["status"] == "complete":
            violations = constraints(
                evidence["metrics"], baseline["metrics"], config["optimization"]
            )
            comparison.update(
                metrics=evidence["metrics"],
                baseline_metrics=baseline["metrics"],
                constraints=violations,
                accuracy_noninferior=violations[-1] <= 0,
            )
            if violations[-1] > 0:
                status = "accuracy_failure"
                comparison["status"] = status
            directory = Path(evidence["attempt"])
            before = counters(directory / "prometheus_before_measurement.txt")
            after = counters(directory / "prometheus_after_measurement.txt")
            comparison["speculation_counters"] = {k: after[k] - before.get(k, 0) for k in after}
            comparison["fallback_availability"] = (
                "available"
                if any("fallback" in k for k in after)
                else "unavailable: runtime exposed no fallback counter"
            )
            comparison["acceptance_availability"] = (
                "available"
                if any("accepted" in k for k in after)
                else "unavailable: runtime exposed no acceptance counter"
            )
        append(root / "probes.jsonl", {**evidence, "status": status, "effect_reasons": reasons})
        append(root / "advanced_comparison.jsonl", comparison)
        results.append(comparison)
        print(
            json.dumps(
                {
                    "candidate": candidate,
                    "status": status,
                    "accuracy_noninferior": comparison.get("accuracy_noninferior"),
                    "root": str(root),
                }
            ),
            flush=True,
        )
    print(json.dumps({"root": str(root), "checked": len(results)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", choices=["turboquant", "speculative"], required=True)
    parser.add_argument("--config")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--output", default="runs")
    parser.add_argument(
        "--widths",
        nargs="+",
        type=int,
        choices=[1, 2, 3, 5],
        help="Probe selected widths, e.g. resume with --widths 3 5",
    )
    asyncio.run(run(parser.parse_args()))
