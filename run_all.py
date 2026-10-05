#!/usr/bin/env python3
"""Rebuild every table and figure in "The Refinement Gap".

    python run_all.py              # full rebuild
    python run_all.py --no-figure  # skip the figure (no matplotlib needed)

Each table is printed and written to ``outputs/`` as a CSV.
"""

import argparse
import sys
import warnings
from pathlib import Path

from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Several variance components sit at (or very near) zero, so statsmodels warns
# that the MLE is on the boundary of the parameter space.  That is expected for
# these models and does not affect the fixed-effect estimates.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import analyses  # noqa: E402

OUT = ROOT / "outputs"

TABLES = [
    ("Section 4: dataset sizes",
     analyses.build_dataset_summary, "dataset_summary.csv"),
    ("Table 2: mixed-effects iteration slope (primary metric)",
     analyses.build_table2, "table2_mixed_effects.csv"),
    ("Table 3: block-level Spearman rank trend",
     analyses.build_table3, "table3_rank_trend.csv"),
    ("Table 4: chi-square on top-ranked iteration",
     analyses.build_table4, "table4_chi_square.csv"),
    ("Table 5: CLPIPS robustness check",
     analyses.build_table5, "table5_clpips_robustness.csv"),
    ("Section 6: pooled models (RQ2 human-vs-agent, RQ3 agent-vs-agent)",
     analyses.build_pooled_models, "pooled_models.csv"),
    ("Section 6: mean iteration of each block's top-3 images",
     analyses.build_top3, "top3_iteration.csv"),
    ("Robustness: random-slope mixed-effects models",
     analyses.build_random_slopes, "random_slopes.csv"),
    ("Robustness: mixed-effects models under DreamSim",
     analyses.build_dreamsim, "dreamsim_models.csv"),
    ("Robustness: scripted baselines",
     analyses.build_scripted_baselines, "scripted_baselines.csv"),
    ("Robustness: per-block score trends",
     analyses.build_block_slopes, "block_slopes.csv"),
    ("Prompt revision behavior",
     analyses.build_prompt_edits, "prompt_edits.csv"),
    ("Codex with and without non-revising blocks",
     analyses.build_non_revising_check, "codex_non_revising_check.csv"),
]

# The same analyses restricted to the targets shared by all three conditions.
SHARED = [
    ("dataset sizes", analyses.build_dataset_summary, "dataset_summary.csv"),
    ("mixed-effects iteration slope", analyses.build_table2, "table2_mixed_effects.csv"),
    ("Spearman rank trend", analyses.build_table3, "table3_rank_trend.csv"),
    ("chi-square on top-ranked iteration", analyses.build_table4, "table4_chi_square.csv"),
    ("CLPIPS models", analyses.build_table5, "table5_clpips_robustness.csv"),
    ("pooled models", analyses.build_pooled_models, "pooled_models.csv"),
    ("top-3 mean iteration", analyses.build_top3, "top3_iteration.csv"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figure", action="store_true",
                    help="skip Figure 3 (avoids the matplotlib dependency)")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)

    for title, build, filename in TABLES:
        print(f"\n=== {title} ===")
        table = build()
        print(table.to_string(index=False,
                              float_format=lambda v: format(v, ".6f")))
        table.to_csv(OUT / filename, index=False)

    for title, build, filename in SHARED:
        print(f"\n=== Shared targets only: {title} ===")
        table = build(shared_only=True)
        print(table.to_string(index=False,
                              float_format=lambda v: format(v, ".6f")))
        table.to_csv(OUT / ("shared_" + filename), index=False)

    if args.no_figure:
        print("\n=== Figure 3 skipped (--no-figure) ===")
    else:
        print("\n=== Figure 3: trajectory comparison ===")
        import figure_trajectories
        for path in figure_trajectories.build(OUT):
            print("  wrote " + str(path.relative_to(ROOT)))

    print("\nOutputs written to " + str(OUT.relative_to(ROOT)) + "/")


if __name__ == "__main__":
    main()
