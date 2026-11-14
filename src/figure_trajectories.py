"""Figure 3: mean standardized similarity trajectory per condition.

Scores are z-scored within each condition because the three metrics live on
different absolute scales; the shape of the trajectory, not its level, is what
the figure compares.  Bands are 95% confidence intervals of the mean.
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
# Okabe-Ito colors, which stay distinct under common color-vision deficiencies,
# plus a distinct marker and line style per series so the figure also reads in
# grayscale.
COLORS = {"Human": "#0072B2", "GPT-5.3-Codex": "#D55E00", "Claude Opus 4.6": "#009E73"}
MARKERS = {"Human": "o", "GPT-5.3-Codex": "s", "Claude Opus 4.6": "^"}
LINESTYLES = {"Human": "-", "GPT-5.3-Codex": (0, (5, 2)), "Claude Opus 4.6": (0, (1, 1.5))}
ORDER = ["Human", "GPT-5.3-Codex", "Claude Opus 4.6"]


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
    for actor in ORDER:
        grp = summary[summary["actor"] == actor].sort_values("iteration")
        x, y, err = grp["iteration"].values, grp["mean"].values, grp["ci"].values
        ax.plot(x, y, marker=MARKERS[actor], color=COLORS[actor], linestyle=LINESTYLES[actor],
                linewidth=2.2, markersize=8, markeredgecolor="white", markeredgewidth=0.8,
                label=actor, zorder=3)
        # 95% interval as a light band with a thin edge in the series color.
        ax.fill_between(x, y - err, y + err, color=COLORS[actor], alpha=0.08, linewidth=0, zorder=2)
        for edge in (y - err, y + err):
            ax.plot(x, edge, color=COLORS[actor], linewidth=0.7, alpha=0.55, zorder=2)

    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_xlabel("Iteration", fontsize=16, fontweight="bold")
    ax.set_ylabel("Mean standardized similarity score (z-scored)",
                  fontsize=16, fontweight="bold")
    ax.set_xticks(range(1, 11))
    ax.tick_params(axis="both", labelsize=12)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    legend = ax.legend(frameon=False, fontsize=16, handlelength=3.2)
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
