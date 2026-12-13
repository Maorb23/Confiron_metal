import argparse
import asyncio
import json
import sys
from pathlib import Path

from .capabilities import inspect
from .config import identity, load
from .optimization import evaluate, optimize, replicate, validate
from .reporting import report
from .spaces import DOMAINS, ENV_KEYS, provisional
from .storage import append, immutable


def effect(candidate, result):
    """A resolved value proves normalization, not a conditional kernel dispatch."""
    if result["status"] != "complete":
        return "failed", [result.get("error")]
    resolved = result["resolved"]
    dispatch = result.get("dispatch", [])

    def called(module, function=None):
        return any(
            module in r["module"] and (function is None or r["function"] == function)
            for r in dispatch
        )

    reasons = []
    for name, value in candidate.items():
        if name in ENV_KEYS:
            observed = resolved["env"].get(name)
            expected = (
                str(bool(value))
                if name.startswith("VLLM_")
                else (None if value is None else str(value))
            )
            if observed != expected:
                reasons.append(f"{name}: requested {value}, resolved {observed}")
            witnessed = {
                "VLLM_METAL_COMPILED_MLP": value == 1
                and called("compiled_mlp.py", "dispatch_compiled"),
                "VLLM_METAL_DECODE_PIPELINE": any(
                    r["function"] == "evaluate_gate"
                    and (r.get("eligible") if value else r.get("reason") == "pipeline disabled")
                    for r in dispatch
                ),
                "VLLM_METAL_GDN_LAZY_KERNELS": any(
                    "gdn_lazy.py" in r["module"]
                    and r["function"].startswith("try_recurrent")
                    and ((r["result"] != "none") if value else r["result"] == "none")
                    for r in dispatch
                ),
                "VLLM_METAL_NATIVE_SAMPLING": (
                    called("sampling_batch.py", "_native_random_tokens")
                    if value == 1
                    else called("sampling_batch.py", "make_sampling_metadata")
                ),
                "VLLM_METAL_MLA_KERNEL": value == 1
                and called("metal/__init__.py", "metal_mla_paged_attention"),
            }.get(name, False)
            if name.startswith("VLLM_") and not witnessed:
                reasons.append(
                    f"{name}: resolved switch; conditional dispatch needs execution witness"
                )
        elif name in {"additional_config", "speculative_config"}:
            witnessed = (
                (called("caches/turboquant.py") and called("impls/sdpa.py", "quantized_attention"))
                if name == "additional_config"
                else any(
                    r["function"] == "propose" and r.get("proposed_tokens", 0) > 0 for r in dispatch
                )
            )
            if not witnessed or result["metrics"].get("accuracy") is None:
                reasons.append(f"{name}: advanced execution/quality witness required")
        elif name == "block_size" and resolved["engine"].get("kernel_block_size") in {16, 32, 64}:
            # Hybrid cache alignment may increase the logical size while retaining a valid kernel size.
            pass
        elif resolved["engine"].get(name) != value:
            reasons.append(f"{name}: normalized to {resolved['engine'].get(name)}")
    return ("accepted" if reasons else "effective"), reasons


async def run(args):
    if args.command == "report":
        print(json.dumps(report(args.output), indent=2))
        return
    config = load(args.config, args.concurrency)
    model = Path(config["model"])
    if not (model / "config.json").is_file():
        raise SystemExit(
            f"No model config.json at {model}. Prepare a local model snapshot "
            f"and set 'model' in {args.config}. See the README setup instructions."
        )
    manifest = inspect(config)
    root = Path(args.output).resolve() / identity(config, manifest)
    config["_phase"] = args.command
    root.mkdir(parents=True, exist_ok=True)
    immutable(root / "capabilities.json", manifest)
    # Campaign budget is permitted to change; record every invocation append-only.
    append(root / "invocations.jsonl", {"command": args.command, "config": config})
    for key in ("dataset", "heldout"):
        immutable(
            root / (key + ".json"),
            [json.loads(x) for x in Path(config[key]).read_text().split("\n") if x.strip()],
        )
    from contextlib import nullcontext

    from .wandb_tracking import tracking

    context = (tracking(config, manifest, root)
               if args.command in {"baseline", "optimize", "validate"} else nullcontext())
    with context:
        if args.command == "doctor":
            exclusions = [
                {"candidate": c, "reasons": []}
                for c in provisional(config, manifest)
            ]
            immutable(root / "provisional-space.json", exclusions)
            result = {
                "space": {
                    "candidates": len(exclusions),
                    "eligible": sum(not row["reasons"] for row in exclusions),
                    "plan": str(root / "provisional-space.json"),
                },
                "root": str(root),
                "packages": manifest["packages"],
                "hardware": manifest["hardware"],
            }
            if args.probe:
                candidates = (
                    [json.loads(Path(args.candidate_file).read_text())]
                    if args.candidate_file
                    else (
                        [{args.parameter: json.loads(args.value)}]
                        if args.parameter
                        else provisional(config, manifest)
                    )
                )
                for candidate in candidates:
                    evidence = await evaluate(config, manifest, root, candidate)
                    status, reasons = effect(candidate, evidence)
                    append(
                        root / "probes.jsonl", {**evidence, "status": status, "effect_reasons": reasons}
                    )
                result["probed"] = len(candidates)
        elif args.command == "baseline":
            result = await replicate(config, manifest, root, baseline=True)
        elif args.command == "optimize":
            result = await optimize(config, manifest, root)
        elif args.command == "validate":
            result = await validate(config, manifest, root, args.finalists)
        else:
            result = report(args.output)
        print(json.dumps({"root": str(root), "result": summary(result)}, indent=2))
        if isinstance(result, dict) and result.get("status") == "failed":
            raise SystemExit(1)


def summary(result):
    """CLI output links to full immutable evidence instead of dumping worker internals."""
    if isinstance(result, list):
        return [
            {
                "trial": row["trial"],
                "constraints": row.get("constraints"),
                "passed": bool(row.get("constraints")) and max(row["constraints"]) <= 0,
                "baseline": summary(row["baseline"]),
                "candidate": summary(row["candidate"]),
            }
            for row in result
        ]
    if "replicas" not in result:
        return result
    return {
        "status": result["status"],
        "metrics": {k: v for k, v in result["metrics"].items() if k != "restart_metrics"},
        "attempts": [row["attempt"] for row in result["replicas"]],
    }


def main():
    if sys.argv[1:2] == ["campaign"]:
        from .campaign import main as campaign_main

        campaign_main(sys.argv[2:], prog="confiron-metal campaign")
        return

    parser = argparse.ArgumentParser(
        description="Standalone private local Metal campaigns",
        epilog="For prepared workloads and campaign flags, run confiron-metal campaign --help.",
    )
    parser.add_argument("command", choices=["doctor", "baseline", "optimize", "validate", "report"])
    parser.add_argument("--config", default="examples/smoke.json")
    parser.add_argument("--output", default="runs")
    parser.add_argument(
        "--concurrency", type=int, help="Overrides workload.concurrency (default 1)"
    )
    parser.add_argument(
        "--probe", action="store_true", help="Run eligible candidate execution probes"
    )
    parser.add_argument("--parameter", choices=list(DOMAINS))
    parser.add_argument("--value", help="JSON value for a targeted probe")
    parser.add_argument(
        "--candidate-file", help="JSON object containing a complete candidate combination to probe"
    )
    parser.add_argument("--finalists", type=int, default=3)
    args = parser.parse_args()
    if bool(args.parameter) != bool(args.value):
        parser.error("--parameter and --value must be supplied together")
    if args.candidate_file and args.parameter:
        parser.error("Choose --candidate-file or --parameter")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
