"""Rank-based analyses: block-level Spearman trend and the chi-square test.

Both operate on complete 10-image blocks and on within-block preference ranks
where 1 = best.
"""

import numpy as np
import pandas as pd
from scipy import stats

from datasets import BLOCK_LEN, full_blocks_only

UNIFORM_MEAN_ITER = (BLOCK_LEN + 1) / 2  # 5.5


def spearman_trend(df):
    """Mean block-level Spearman correlation between iteration and rank.

    A negative correlation means later iterations receive better (lower) ranks,
    i.e. genuine iterative improvement.
    """
    df = full_blocks_only(df)

    rhos = []
    for _, block in df.groupby("block_id"):
        if block["rank"].isna().any():
            continue
        rhos.append(stats.spearmanr(block["iteration"], block["rank"]).statistic)
    rhos = np.asarray(rhos, dtype=float)

    mean = float(rhos.mean())
    ci_low, ci_high = stats.t.interval(
        0.95, len(rhos) - 1, loc=mean, scale=stats.sem(rhos)
    )
    return {
        "blocks": len(rhos),
        "mean_rho": mean,
        "median_rho": float(np.median(rhos)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p": float(stats.ttest_1samp(rhos, 0.0).pvalue),
    }


def top3_iteration(df):
    """Mean iteration of the three best-ranked images in a block.

    Two one-sample t-tests against the uniform baseline of 5.5 are reported.
    ``block_mean`` averages within a block first and tests the 1-per-block
    means; ``row_level`` tests the individual top-3 rows.  The paper reports the
    block-mean test for all three conditions; the row-level variant is computed
    alongside it for reference.
    """
    df = full_blocks_only(df)
    top = df[df["rank"] <= 3]

    per_block = top.groupby("block_id")["iteration"].mean()
    rows = top["iteration"].astype(float)

    return {
        "mean_iter": float(per_block.mean()),
        "p_block_mean": float(stats.ttest_1samp(per_block.values, UNIFORM_MEAN_ITER).pvalue),
        "p_row_level": float(stats.ttest_1samp(rows.values, UNIFORM_MEAN_ITER).pvalue),
    }


def chi_square_top_iteration(df):
    """Chi-square goodness-of-fit for the iteration holding the best image.

    Each block contributes total weight 1.  Where several images tie for the
    best rank (as happens for Codex) that weight is split equally across them,
    which is why some observed counts are fractional.
    """
    df = full_blocks_only(df)

    best = df.groupby("block_id")["rank"].transform("min")
    top = df[df["rank"] == best].copy()
    top["weight"] = 1.0 / top.groupby("block_id")["block_id"].transform("size")

    observed = (
        top.groupby("iteration")["weight"].sum()
        .reindex(range(1, BLOCK_LEN + 1), fill_value=0.0)
    )
    expected = pd.Series(
        np.full(BLOCK_LEN, observed.sum() / BLOCK_LEN),
        index=range(1, BLOCK_LEN + 1),
    )

    chi2, p = stats.chisquare(f_obs=observed.values, f_exp=expected.values)
    return {
        "blocks": int(df["block_id"].nunique()),
        "chi2": float(chi2),
        "p": float(p),
        "observed": observed,
        "expected": float(expected.iloc[0]),
    }
