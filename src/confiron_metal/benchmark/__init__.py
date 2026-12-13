"""Wave scheduling gives deterministic admission order and bounded concurrency."""

import asyncio
import json
import math
import time
from pathlib import Path

import aiohttp

from ..storage import append
from .runtime import Completion
from .scorers import ScorerSettings, score


def percentile(values, p=0.95):
    values = sorted(values)
    if not values:
        raise ValueError("No complete measurements")
    index = (len(values) - 1) * p
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


async def stream(session, url, payload, example_id, trace=None):
    started = time.perf_counter()
    first = last = None
    text, reasoning, events = [], [], trace if trace is not None else []
    tokens = finish = None
    done = False
    async with session.post(url + "/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        # StreamReader iteration yields lines even when transport chunks split SSE frames.
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            events.append({"elapsed_s": time.perf_counter() - started, "event": event})
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if (event.get("usage") or {}).get("completion_tokens") is not None:
                tokens = event["usage"]["completion_tokens"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                thought = delta.get("reasoning_content", delta.get("reasoning", "")) or ""
                if content or thought:
                    last = time.perf_counter() - started
                    first = first if first is not None else last
                text.append(content)
                reasoning.append(thought)
                finish = choice.get("finish_reason") or finish
    elapsed = time.perf_counter() - started
    if (
        not done
        or finish not in {"stop", "length", "max_tokens"}
        or not isinstance(tokens, int)
        or tokens < 2
        or first is None
    ):
        raise RuntimeError("Incomplete stream or insufficient authoritative token usage for TPOT")
    return {
        "id": example_id,
        "text": "".join(text),
        "reasoning": "".join(reasoning),
        "finish_reason": finish,
        "output_tokens": tokens,
        "e2e_s": elapsed,
        "ttft_s": first,
        "tpot_s": (last - first) / (tokens - 1),
        "events": events,
        "metric_note": "TPOT uses first/last content arrivals and server completion token count; SSE may coalesce tokens",
    }


async def waves(rows, concurrency, function):
    results = []
    for start in range(0, len(rows), concurrency):
        # Gather preserves dataset order; no adaptive refilling based on response speed.
        results.extend(
            await asyncio.gather(*(function(row) for row in rows[start : start + concurrency]))
        )
    return results


async def measure(config, url, directory, heldout=False):
    rows = [
        json.loads(line)
        for line in Path(config["heldout" if heldout else "dataset"]).read_text().split("\n")
        if line.strip()
    ]
    workload = config["workload"]
    timeout = aiohttp.ClientTimeout(total=config["timeout_s"])
    connector = aiohttp.TCPConnector(limit=workload["concurrency"])
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:

        async def run(row, phase):
            payload = {
                "model": "experiment",
                "messages": row["messages"],
                **config["generation"],
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False, **config.get("chat_template_kwargs", {})},
            }
            trace = []
            try:
                result = await stream(session, url, payload, row["id"], trace)
            except Exception as error:
                append(
                    directory / "request_failures.jsonl",
                    {
                        "id": row["id"],
                        "phase": phase,
                        "payload": payload,
                        "events": trace,
                        "error": str(error),
                        "complete": False,
                    },
                )
                raise
            append(directory / (phase + ".jsonl"), result)
            return result

        # Dedicated warmup payloads do not prime a fresh-prefix measurement accidentally.
        for i in range(workload["warmup"]):
            warmup_rows = [
                {
                    "id": f"warmup-{i}-{j}",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Warmup compilation {i}-{j}: count from one to ten and explain addition.",
                        }
                    ],
                }
                for j in range(workload["concurrency"])
            ]
            await waves(warmup_rows, workload["concurrency"], lambda row: run(row, "warmup"))
        if workload["prefix"] == "fresh":
            async with session.post(url + "/reset_prefix_cache") as response:
                response.raise_for_status()
        else:
            await waves(rows, workload["concurrency"], lambda row: run(row, "prefix_prime"))
        async with session.get(url + "/metrics") as response:
            with (directory / "prometheus_before_measurement.txt").open("x") as evidence:
                evidence.write(await response.text())
        started = time.perf_counter()
        results = await waves(rows, workload["concurrency"], lambda row: run(row, "requests"))
        wall = time.perf_counter() - started
        async with session.get(url + "/metrics") as response:
            with (directory / "prometheus_after_measurement.txt").open("x") as evidence:
                evidence.write(await response.text())
    scores = []
    for row, result in zip(rows, results):
        if row.get("task"):
            completion = Completion(
                example_id=row["id"], text=result["text"], finish_reason=result["finish_reason"]
            )
            value = score(
                row["task"],
                completion,
                row.get("reference", {}),
                ScorerSettings(**config["scorer"]),
            )
            append(directory / "scores.jsonl", {"id": row["id"], "score": value})
            if value.get("scorer_error"):
                raise RuntimeError("Accuracy scorer failure: " + value["scorer_error"])
            metric = config["accuracy_metric"]
            if value["metrics"].get(metric) is not None:
                scores.append(value["metrics"][metric])
    if config["optimization"]["accuracy_margin"] is not None and len(scores) != len(results):
        raise ValueError("Accuracy constraint needs a score for every measured request")
    summary = {
        "p95_" + key: percentile([r[key] for r in results]) for key in ("e2e_s", "ttft_s", "tpot_s")
    }
    summary.update(
        {
            "requests": len(results),
            "wall_s": wall,
            "requests_per_s": len(results) / wall,
            "output_tokens_per_s": sum(r["output_tokens"] for r in results) / wall,
            "accuracy": sum(scores) / len(scores) if scores else None,
            "accuracy_n": len(scores),
            "complete": True,
        }
    )
    return summary
