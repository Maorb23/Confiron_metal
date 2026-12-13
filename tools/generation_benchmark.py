import asyncio
import json
import tempfile
from pathlib import Path

from confiron_metal.benchmark import measure

OUTPUT_TOKENS = 128

study = Path(
    "runs/0e80b2f00fea6f686df17ca1673e2bcfdd1e410859b1965e4d7544e44fd83851"
)
invocation = json.loads(
    (study / "invocations.jsonl").read_text().splitlines()[-1]
)
config = invocation["config"]

with tempfile.TemporaryDirectory(prefix="confiron-summary-") as tmp:
    directory = Path(tmp)
    dataset = directory / "prompt.jsonl"

    request = {
        "id": "maryland-summary",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Summarize the establishment of the colony of Maryland. "
                    "Explain who founded it, when it was established, "
                    "and the role of religious freedom."
                ),
            }
        ],
    }
    dataset.write_text(json.dumps(request) + "\n")

    config["dataset"] = str(dataset)
    config["workload"]["concurrency"] = 1
    config["workload"]["warmup"] = 8
    config["workload"]["prefix"] = "fresh"
    config["generation"]["max_tokens"] = OUTPUT_TOKENS
    config["generation"]["ignore_eos"] = True
    config["optimization"]["accuracy_margin"] = None

    metrics = asyncio.run(
        measure(config, "http://127.0.0.1:8000", directory)
    )

    result = json.loads((directory / "requests.jsonl").read_text().strip())

    print("\n--- Generation ---")
    print(result["text"])
    print("\n--- Metrics ---")
    print(json.dumps(metrics, indent=2))
    print(f"\nActual output tokens: {result['output_tokens']}")
