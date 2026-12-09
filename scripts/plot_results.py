"""Plot archived results without launching engines or changing experiment evidence."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/results"
OUT.mkdir(exist_ok=True)
studies = json.loads((ROOT / "docs/evidence/studies.json").read_text())
advanced = json.loads((ROOT / "docs/evidence/advanced.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
colors = ["#64748b", "#0284c7"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
metrics = [
    ("p95_e2e_s", "E2E p95 (ms) — lower is better", 1000),
    ("p95_ttft_s", "TTFT p95 (ms) — lower is better", 1000),
    ("p95_tpot_s", "TPOT p95 (ms) — lower is better", 1000),
    ("output_tokens_per_s", "Output tokens/s — higher is better", 1),
]
x = np.arange(len(studies))
for ax, (key, title, scale) in zip(axes.flat, metrics):
    for j, label in enumerate(["Baseline", "Candidate"]):
        series = [s["validation"][-1][label.lower()]["metrics"] for s in studies]
        positions = x + (j - 0.5) * 0.34
        values = [m[key] * scale for m in series]
        bars = ax.bar(positions, values, width=0.32, color=colors[j], label=label)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
        for pos, m in zip(positions, series):
            ax.scatter(
                [pos] * len(m["restart_metrics"]),
                [r[key] * scale for r in m["restart_metrics"]],
                s=28,
                facecolors="white",
                edgecolors="black",
                zorder=4,
            )
    ax.set_xticks(x, [f"Concurrency {s['concurrency']}" for s in studies])
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.grid(axis="y", alpha=0.15)
axes[0, 0].legend(frameon=False)
fig.suptitle("Held-out validation: matched baseline vs finalist", fontsize=17)
fig.text(
    0.5,
    0.045,
    "C1: max_num_batched_tokens=1024 (REJECTED)   |   C2: MLX_MAX_OPS_PER_BUFFER=256 (PASSED)",
    ha="center",
    fontsize=11,
)
fig.text(
    0.5,
    0.015,
    "Bars: mean across 2 independent restarts. Dots: each restart. 8 held-out prompts; smoke evidence only.",
    ha="center",
    fontsize=10,
    color="#475569",
)
fig.tight_layout(rect=[0, 0.075, 1, 0.95])
fig.savefig(OUT / "heldout.png", dpi=180)
plt.close(fig)

tq = sorted(
    [a for a in advanced if "additional_config" in a["candidate"]],
    key=lambda a: (
        -int(a["candidate"]["additional_config"]["k_quant"].split("_")[0][1:]),
        a["candidate"]["additional_config"]["v_quant"],
    ),
)
spec = sorted(
    [a for a in advanced if "speculative_config" in a["candidate"]],
    key=lambda a: a["candidate"]["speculative_config"]["num_speculative_tokens"],
)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
labels = [
    a["candidate"]["additional_config"]["k_quant"]
    + " / "
    + a["candidate"]["additional_config"]["v_quant"]
    for a in tq
]
accuracy = [a["metrics"]["accuracy"] * 100 for a in tq]
bars = axes[0].bar(np.arange(6), accuracy, color="#0d9488", width=0.65)
axes[0].bar_label(bars, fmt="%.0f%%", padding=4)
axes[0].axhline(100, color="#475569", linestyle="--", label="Uncompressed baseline: 100%")
axes[0].set_xticks(np.arange(6), labels, rotation=30, ha="right")
axes[0].set_ylim(0, 115)
axes[0].set_ylabel("Field accuracy (%)")
axes[0].set_title("TurboQuant: all 6 K / V pairs executed")
axes[0].legend(loc="lower left", frameon=False)
widths = [a["candidate"]["speculative_config"]["num_speculative_tokens"] for a in spec]
drafted = [a["speculation_counters"]["vllm:spec_decode_num_draft_tokens_total"] for a in spec]
accepted = [a["speculation_counters"]["vllm:spec_decode_num_accepted_tokens_total"] for a in spec]
x = np.arange(len(widths))
bars = axes[1].bar(x - 0.17, drafted, width=0.34, label="Drafted", color="#0284c7")
axes[1].bar_label(bars, fmt="%.0f", padding=4)
bars = axes[1].bar(x + 0.17, accepted, width=0.34, label="Accepted", color="#f97316")
axes[1].bar_label(bars, fmt="%.0f", padding=4)
axes[1].set_xticks(x, [f"Width {w}" for w in widths])
axes[1].set_ylabel("Tokens during measurement")
axes[1].set_ylim(0, max(drafted) * 1.2)
axes[1].set_title("N-gram speculation: zero accepted draft tokens")
axes[1].legend(frameon=False)
fig.suptitle("Advanced execution probes — concurrency 1", fontsize=17)
fig.text(
    0.5,
    0.025,
    "8 scored extraction tasks. All scores 100%; no held-out advanced validation or speedup established.\n"
    "Dispatch profiling was enabled: probe timings are excluded from performance conclusions.",
    ha="center",
    fontsize=10,
    color="#475569",
)
fig.tight_layout(rect=[0, 0.10, 1, 0.91])
fig.savefig(OUT / "advanced.png", dpi=180)
plt.close(fig)
print(OUT)
