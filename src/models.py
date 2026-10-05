"""Mixed-effects models used throughout the paper.

Specification (Section 5.1):

    y_ij = b0 + b1 * t_ij + b_g(i) + u_b(i) + e_ij

where ``y`` is the similarity score, ``t`` the centred iteration index,
``b_g`` a random intercept for the target image and ``u_b`` a variance
component for the target-block combination.  Models are fit by maximum
likelihood (``reml=False``) with the L-BFGS optimiser, matching the paper.
"""

import numpy as np
import statsmodels.formula.api as smf
from scipy import stats

BLOCK_SPAN = 9  # iteration 1 -> 10 is nine steps


def _fit(formula, df, re_formula="1"):
    model = smf.mixedlm(
        formula,
        data=df,
        groups=df["target"],
        re_formula=re_formula,
        vc_formula={"batch_intercept": "0 + C(target_batch)"},
    )
    try:
        return model.fit(method="lbfgs", reml=False)
    except np.linalg.LinAlgError:
        # Claude has one block per target, so the target and block variances
        # are only identified as a sum and L-BFGS can stop at a singular
        # point.  BFGS reaches the same likelihood and fixed-effect estimates.
        return model.fit(method="bfgs", reml=False)


def iteration_slope(df):
    """Fit ``score ~ iter_c`` for a single system and summarise the slope."""
    res = _fit("score ~ iter_c", df)
    lo, hi = res.conf_int().loc["iter_c"]
    beta = res.params["iter_c"]
    return {
        "coef": beta,
        "ci_low": lo,
        "ci_high": hi,
        "p": res.pvalues["iter_c"],
        "delta_1_to_10": BLOCK_SPAN * beta,
        "result": res,
    }


def iteration_slope_random(df):
    """Fit ``score ~ iter_c`` with a random iteration slope for each target.

    Extends the model of Section 5.1 by letting the slope, as well as the
    intercept, vary across target images.  The likelihood-ratio statistic
    compares this model with the random-intercept one; its p-value uses a
    chi-square with two degrees of freedom (slope variance and its covariance
    with the intercept), which is conservative because the variance is tested
    on the boundary of its range.
    """
    base = _fit("score ~ iter_c", df)
    res = _fit("score ~ iter_c", df, re_formula="~iter_c")
    lo, hi = res.conf_int().loc["iter_c"]
    cov = res.cov_re
    var_slope = max(float(cov.iloc[1, 1]), 0.0)
    lrt = max(2 * (res.llf - base.llf), 0.0)
    return {
        "coef": res.params["iter_c"],
        "ci_low": lo,
        "ci_high": hi,
        "p": res.pvalues["iter_c"],
        "var_intercept": float(cov.iloc[0, 0]),
        "var_slope": var_slope,
        "sd_slope": float(np.sqrt(var_slope)),
        "var_block": float(res.vcomp[0]),
        "var_residual": float(res.scale),
        "lrt": lrt,
        "lrt_p": float(stats.chi2.sf(lrt, 2)),
        "result": res,
    }


def slope_interaction(df, reference):
    """Fit ``score ~ iter_c * system`` and summarise the interaction.

    ``reference`` is the baseline condition; the returned ``coef`` is the
    difference in iteration slope between the other condition and the
    reference.  A positive value means the other condition improves less.
    """
    other = [s for s in df["system"].unique() if s != reference]
    if len(other) != 1:
        raise ValueError(f"expected exactly two systems, got {df['system'].unique()}")
    other = other[0]

    term = f"C(system, Treatment(reference='{reference}'))"
    res = _fit(f"score ~ iter_c * {term}", df)
    key = f"iter_c:{term}[T.{other}]"
    lo, hi = res.conf_int().loc[key]

    return {
        "reference": reference,
        "other": other,
        "ref_coef": res.params["iter_c"],
        "coef": res.params[key],
        "ci_low": lo,
        "ci_high": hi,
        "p": res.pvalues[key],
        "result": res,
    }
