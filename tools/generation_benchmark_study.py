"""Repeat the single-prompt generation benchmark against a running server."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from statistics import mean

from confiron_metal.benchmark import measure, percentile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = ROOT / "runs/0e80b2f00fea6f686df17ca1673e2bcfdd1e410859b1965e4d7544e44fd83851"
DEFAULT_PROMPT = (
    "Summarize the establishment of the colony of Maryland. "
    "Explain who founded it, when it was established, and the role of religious freedom."
)
LATENCIES = ("e2e_s", "ttft_s", "tpot_s")


async def benchmark(args, config, directory):
    dataset = directory / "prompt.jsonl"
    request = {"id": "summary", "messages": [{"role": "user", "content": args.prompt}]}
    dataset.write_text(json.dumps(request) + "\n")
    config["dataset"] = str(dataset)
    config["workload"].update(concurrency=1, warmup=args.warmup, prefix="fresh")
    config["generation"].update(max_tokens=args.output_tokens, ignore_eos=True)
    config["optimization"]["accuracy_margin"] = None

    runs, requests = [], []
    for number in range(1, args.repeats + 1):
        run_dir = directory / f"run-{number}"
        run_dir.mkdir()
        metrics = await measure(config, args.url.rstrip("/"), run_dir)
        request = json.loads((run_dir / "requests.jsonl").read_text())
        if request["output_tokens"] != args.output_tokens:
            raise RuntimeError(
                f"Run {number}: expected {args.output_tokens} output tokens, "
                f"received {request['output_tokens']}"
            )
        runs.append(metrics)
        requests.append(request)
    return runs, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--verbose", action="store_true", help="Print each generated text")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup requests per repeat")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--output", type=Path, help="Save summary and per-run results as JSON")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"Output file already exists: {args.output}")
    if args.repeats < 1 or args.output_tokens < 2 or args.warmup < 0:
        parser.error("--repeats must be >= 1, --output-tokens >= 2, and --warmup >= 0")

    invocation = json.loads((args.study / "invocations.jsonl").read_text().splitlines()[-1])
    with tempfile.TemporaryDirectory(prefix="confiron-generation-study-") as tmp:
        runs, requests = asyncio.run(benchmark(args, invocation["config"], Path(tmp)))

    summary = {"repeats": len(runs), "requests": len(requests), "output_tokens_per_request": args.output_tokens}
    for metric in LATENCIES:
        values = [request[metric] for request in requests]
        summary[f"runs_p95_{metric}"] = percentile([run[f"p95_{metric}"] for run in runs])
        summary[f"request_p95_{metric}"] = percentile(values)
        summary[f"average_request_{metric}"] = mean(values)
    for metric in ("wall_s", "requests_per_s", "output_tokens_per_s", "accuracy_n"):
        summary[f"average_{metric}"] = mean(run[metric] for run in runs)
    summary.update(accuracy=None, complete=all(run["complete"] for run in runs))
    print(json.dumps(summary, indent=2))

    print("\nRun  Tokens   E2E s  TTFT s  TPOT s  Wall s   Req/s   Tok/s")
    for number, (run, request) in enumerate(zip(runs, requests), 1):
        print(
            f"{number:>3}  {request['output_tokens']:>6}  "
            f"{request['e2e_s']:>6.3f}  {request['ttft_s']:>6.3f}  "
            f"{request['tpot_s']:>6.4f}  {run['wall_s']:>6.3f}  "
            f"{run['requests_per_s']:>6.3f}  {run['output_tokens_per_s']:>6.2f}"
        )
    if args.verbose:
        for number, request in enumerate(requests, 1):
            print(f"\n--- Generation {number} ---\n{request['text']}")


    if args.output is not None:
        results = {
            "settings": {
                "study": str(args.study.resolve()),
                "url": args.url,
                "prompt": args.prompt,
                "warmup": args.warmup,
                "output_tokens": args.output_tokens,
            },
            "summary": summary,
            "runs": [],
        }
        for number, (run, request) in enumerate(zip(runs, requests), 1):
            row = {
                "run": number,
                **run,
                "output_tokens": request["output_tokens"],
                **{key: request[key] for key in LATENCIES},
            }
            if args.verbose:
                row["text"] = request["text"]
            results["runs"].append(row)
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(results, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
        except OSError as error:
            parser.exit(1, f"Could not save results to {args.output}: {error}\n")
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
