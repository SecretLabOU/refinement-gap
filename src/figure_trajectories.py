"""Figure 3: mean standardized similarity trajectory per condition.

Scores are z-scored within each condition because the three metrics live on
different absolute scales; the shape of the trajectory, not its level, is what
the figure compares.  Shaded bands are 95% confidence intervals of the mean.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

import datasets

DISPLAY = {
    "human": "Human",
    "codex": "GPT-5.3-Codex",
    "claude": "Claude Opus 4.6",
}
COLORS = {"Human": "#2166ac", "GPT-5.3-Codex": "#d6604d", "Claude Opus 4.6": "#4dac26"}
MARKERS = {"Human": "o", "GPT-5.3-Codex": "s", "Claude Opus 4.6": "^"}


def _ci95(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def build(out_dir):
    frames = []
    for cond, label in DISPLAY.items():
        df = datasets.load(cond, score="primary").dropna(subset=["score"]).copy()
        df["score_z"] = (df["score"] - df["score"].mean()) / df["score"].std()
        df["actor"] = label
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    summary = (
        combined.groupby(["actor", "iteration"])["score_z"]
        .agg(mean="mean", ci=_ci95)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 10))
    for actor, grp in summary.groupby("actor"):
        x, y, err = grp["iteration"].values, grp["mean"].values, grp["ci"].values
        ax.plot(x, y, marker=MARKERS[actor], color=COLORS[actor], linewidth=1.8,
                markersize=6, label=actor, zorder=3)
        ax.fill_between(x, y - err, y + err, color=COLORS[actor], alpha=0.15, zorder=2)

    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_xlabel("Iteration", fontsize=16, fontweight="bold")
    ax.set_ylabel("Mean standardized similarity score (z-scored)",
                  fontsize=16, fontweight="bold")
    ax.set_xticks(range(1, 11))
    ax.tick_params(axis="both", labelsize=12)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    legend = ax.legend(frameon=False, fontsize=16)
    for text in legend.get_texts():
        text.set_fontweight("bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out_dir = Path(out_dir)
    pdf = out_dir / "trajectory_comparison.pdf"
    png = out_dir / "trajectory_comparison.png"
    plt.savefig(pdf, bbox_inches="tight")
    plt.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary.to_csv(out_dir / "figure3_trajectory_data.csv", index=False)
    return [pdf, png]
