"""Random-intercept mixed-effects models used throughout the paper.

Specification (Section 5.1):

    y_ij = b0 + b1 * t_ij + b_g(i) + u_b(i) + e_ij

where ``y`` is the similarity score, ``t`` the centred iteration index,
``b_g`` a random intercept for the target image and ``u_b`` a variance
component for the target-block combination.  Models are fit by maximum
likelihood (``reml=False``) with the L-BFGS optimiser, matching the paper.
"""

import statsmodels.formula.api as smf

BLOCK_SPAN = 9  # iteration 1 -> 10 is nine steps


def _fit(formula, df):
    model = smf.mixedlm(
        formula,
        data=df,
        groups=df["target"],
        re_formula="1",
        vc_formula={"batch_intercept": "0 + C(target_batch)"},
    )
    return model.fit(method="lbfgs", reml=False)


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
