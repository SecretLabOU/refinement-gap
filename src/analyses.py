"""Build every table and prose statistic in the paper.

Each ``build_*`` function returns a tidy DataFrame that is written to
``outputs/`` by ``run_all.py``.
"""

import pandas as pd

import datasets
import models
import rank_stats

CONDITIONS = ["human", "codex", "claude"]
LABEL = datasets.LABELS


def build_dataset_summary():
    """Section 4: observation, target and block counts per condition."""
    rows = []
    for c in CONDITIONS:
        df = datasets.load(c)
        rows.append({
            "condition": LABEL[c],
            "observations": len(df),
            "targets": df["target"].nunique(),
            "blocks": df["block_id"].nunique(),
        })
    return pd.DataFrame(rows)


def build_table2():
    """Table 2: mixed-effects iteration slope per condition, primary metric."""
    rows = []
    for c in CONDITIONS:
        r = models.iteration_slope(datasets.load(c, score="primary"))
        rows.append({
            "condition": LABEL[c],
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": r["delta_1_to_10"],
        })
    return pd.DataFrame(rows)


def build_table3():
    """Table 3: block-level Spearman correlation between iteration and rank."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.spearman_trend(datasets.load(c))
        rows.append({
            "condition": LABEL[c], "blocks": r["blocks"],
            "mean_rho": r["mean_rho"], "median_rho": r["median_rho"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
        })
    return pd.DataFrame(rows)


def build_table4():
    """Table 4: chi-square on the iteration holding each block's best image."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.chi_square_top_iteration(datasets.load(c))
        row = {"condition": LABEL[c], "chi2": r["chi2"], "p": r["p"]}
        for it, val in r["observed"].items():
            row[f"iter_{it}"] = val
        row["expected"] = r["expected"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_table5():
    """Table 5: the same models refit on the shared CLPIPS scale."""
    rows = []
    for c in ["codex", "claude"]:
        r = models.iteration_slope(datasets.load(c, score="clpips"))
        rows.append({
            "condition": LABEL[c],
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": r["delta_1_to_10"],
        })

    pooled = datasets.load_pooled(["codex", "claude"], score="clpips")
    r = models.slope_interaction(pooled, reference="codex")
    rows.append({
        "condition": "Claude - Codex",
        "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
        "p": r["p"], "delta_1_to_10": float("nan"),
    })
    return pd.DataFrame(rows)


def build_pooled_models():
    """Section 6 prose: RQ2 human-vs-agent and RQ3 agent-vs-agent slopes.

    RQ2 uses CLPIPS because the raw score scales are not comparable across
    conditions.  RQ3 compares the two agents on the primary LPIPS scale, as in
    the paper.
    """
    rows = []
    for other, label in [("codex", "Human vs Codex"), ("claude", "Human vs Claude")]:
        pooled = datasets.load_pooled(["human", other], score="clpips")
        r = models.slope_interaction(pooled, reference="human")
        rows.append({
            "comparison": label, "metric": "CLPIPS",
            "reference_slope": r["ref_coef"], "interaction": r["coef"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
        })

    pooled = datasets.load_pooled(["codex", "claude"], score="primary")
    r = models.slope_interaction(pooled, reference="codex")
    rows.append({
        "comparison": "Codex vs Claude", "metric": "LPIPS",
        "reference_slope": r["ref_coef"], "interaction": r["coef"],
        "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
    })
    return pd.DataFrame(rows)


def build_top3():
    """Section 6 prose: mean iteration of each block's three best images."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.top3_iteration(datasets.load(c))
        rows.append({
            "condition": LABEL[c], "mean_iter": r["mean_iter"],
            "p_block_mean": r["p_block_mean"], "p_row_level": r["p_row_level"],
        })
    return pd.DataFrame(rows)
