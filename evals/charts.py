"""Generate publication-clean matplotlib figures from results/eval_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "eval_results.json"
FIG_DIR = ROOT / "figures"

SURFACE = "#fcfcfb"
INK = "#1d1d1f"
GRID = "#e2e5ea"
BLUE = "#2a78d6"
GREEN = "#1baf7a"
SLATE = "#7a828c"
AMBER = "#eda100"

CATEGORY_LABELS = {
    "basic_sql": "Basic SQL\n(5)",
    "joins_and_rules": "JOINs & Rules\n(7)",
    "sql_plus_python": "SQL + Python\n(5)",
    "out_of_schema": "Out-of-Schema\n(4)",
    "adversarial_security": "Adversarial\n(4)",
}


def _setup_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c4c9d0")
    ax.spines["bottom"].set_color("#c4c9d0")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=INK, labelsize=9)


def make_charts(results_path: Path = RESULTS_PATH, fig_dir: Path = FIG_DIR) -> list[Path]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = SURFACE
    plt.rcParams["text.color"] = INK

    base = data["baseline_summary"]
    agent = data["agent_summary"]

    # 1. Category accuracy comparison
    cats = list(CATEGORY_LABELS.keys())
    base_accs = [base["by_category"].get(c, {}).get("accuracy_pct", 0.0) for c in cats]
    agent_accs = [agent["by_category"].get(c, {}).get("accuracy_pct", 0.0) for c in cats]

    x = np.arange(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=160)
    _setup_axes(ax)
    b1 = ax.bar(x - w / 2, base_accs, width=w, color=SLATE, label=f"Single-Shot Baseline ({base['accuracy_pct']}% overall)", zorder=3)
    b2 = ax.bar(x + w / 2, agent_accs, width=w, color=BLUE, label=f"LangGraph Agent ({agent['accuracy_pct']}% overall)", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.0,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([CATEGORY_LABELS[c] for c in cats])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Pass Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Benchmark Accuracy by Category ({base['total']} Cases, {data['model']})",
        fontsize=11.5,
        fontweight="bold",
        pad=26,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=9,
    )
    p1 = fig_dir / "category_comparison.png"
    fig.savefig(p1, bbox_inches="tight", dpi=160)
    plt.close(fig)

    # 2. Latency & Token Tradeoff
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=160)
    for ax in (ax1, ax2):
        _setup_axes(ax)

    labels = ["Mean Latency", "p95 Latency"]
    bv = [base["mean_latency_ms"], base["p95_latency_ms"]]
    av = [agent["mean_latency_ms"], agent["p95_latency_ms"]]
    xl = np.arange(2)
    ax1.bar(xl - 0.18, bv, width=0.34, color=SLATE, label="Baseline", zorder=3)
    ax1.bar(xl + 0.18, av, width=0.34, color=BLUE, label="LangGraph Agent", zorder=3)
    for idx in range(2):
        ax1.text(xl[idx] - 0.18, bv[idx] + 30, f"{bv[idx]:.0f}ms", ha="center", va="bottom", fontsize=8)
        ax1.text(xl[idx] + 0.18, av[idx] + 30, f"{av[idx]:.0f}ms", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xl)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, max(bv + av) * 1.22 + 50)
    ax1.set_ylabel("Milliseconds", fontsize=9.5, fontweight="bold")
    ax1.set_title("End-to-End Latency", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5)

    tok_vals = [base["mean_tokens"], agent["mean_tokens"]]
    bars = ax2.bar(["Baseline", "LangGraph Agent"], tok_vals, width=0.45, color=[SLATE, GREEN], zorder=3)
    for bar, val in zip(bars, tok_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 30, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(tok_vals) * 1.22 + 50)
    ax2.set_ylabel("Mean Tokens / Query", fontsize=9.5, fontweight="bold")
    ax2.set_title("Token Overhead vs Reliability", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    p2 = fig_dir / "latency_and_tokens.png"
    fig.savefig(p2, bbox_inches="tight", dpi=160)
    plt.close(fig)

    return [p1, p2]


if __name__ == "__main__":
    outs = make_charts()
    print("Generated:", [str(p) for p in outs])
