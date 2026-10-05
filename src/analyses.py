"""Build every table and prose statistic in the paper.

Each ``build_*`` function returns a tidy DataFrame that is written to
``outputs/`` by ``run_all.py``.

The main builders take ``shared_only``.  When it is true the analysis is
restricted to the target images that appear in all three conditions, which is
the shared-target robustness check reported in the paper.
"""

import pandas as pd

import datasets
import models
import prompt_edits
import rank_stats

CONDITIONS = ["human", "codex", "claude"]
LABEL = datasets.LABELS


def build_dataset_summary(shared_only=False):
    """Section 4: observation, target and block counts per condition."""
    rows = []
    for c in CONDITIONS:
        df = datasets.load(c, shared_only=shared_only)
        rows.append({
            "condition": LABEL[c],
            "observations": len(df),
            "targets": df["target"].nunique(),
            "blocks": df["block_id"].nunique(),
        })
    return pd.DataFrame(rows)


def build_table2(shared_only=False):
    """Table 2: mixed-effects iteration slope per condition, primary metric."""
    rows = []
    for c in CONDITIONS:
        r = models.iteration_slope(
            datasets.load(c, score="primary", shared_only=shared_only))
        rows.append({
            "condition": LABEL[c],
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": r["delta_1_to_10"],
        })
    return pd.DataFrame(rows)


def build_table3(shared_only=False):
    """Table 3: block-level Spearman correlation between iteration and rank."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.spearman_trend(datasets.load(c, shared_only=shared_only))
        rows.append({
            "condition": LABEL[c], "blocks": r["blocks"],
            "mean_rho": r["mean_rho"], "median_rho": r["median_rho"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
        })
    return pd.DataFrame(rows)


def build_table4(shared_only=False):
    """Table 4: chi-square on the iteration holding each block's best image."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.chi_square_top_iteration(
            datasets.load(c, shared_only=shared_only))
        row = {"condition": LABEL[c], "chi2": r["chi2"], "p": r["p"]}
        for it, val in r["observed"].items():
            row[f"iter_{it}"] = val
        row["expected"] = r["expected"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_table5(shared_only=False):
    """Table 5: the same models refit on the shared CLPIPS scale."""
    rows = []
    for c in ["codex", "claude"]:
        r = models.iteration_slope(
            datasets.load(c, score="clpips", shared_only=shared_only))
        rows.append({
            "condition": LABEL[c],
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": r["delta_1_to_10"],
        })

    pooled = datasets.load_pooled(["codex", "claude"], score="clpips",
                                  shared_only=shared_only)
    r = models.slope_interaction(pooled, reference="codex")
    rows.append({
        "condition": "Claude - Codex",
        "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
        "p": r["p"], "delta_1_to_10": float("nan"),
    })
    return pd.DataFrame(rows)


def build_pooled_models(shared_only=False):
    """Section 6 prose: RQ2 human-vs-agent and RQ3 agent-vs-agent slopes.

    RQ2 uses CLPIPS because the raw score scales are not comparable across
    conditions.  RQ3 compares the two agents on the primary LPIPS scale, as in
    the paper.
    """
    rows = []
    for other, label in [("codex", "Human vs Codex"), ("claude", "Human vs Claude")]:
        pooled = datasets.load_pooled(["human", other], score="clpips",
                                      shared_only=shared_only)
        r = models.slope_interaction(pooled, reference="human")
        rows.append({
            "comparison": label, "metric": "CLPIPS",
            "reference_slope": r["ref_coef"], "interaction": r["coef"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
        })

    pooled = datasets.load_pooled(["codex", "claude"], score="primary",
                                  shared_only=shared_only)
    r = models.slope_interaction(pooled, reference="codex")
    rows.append({
        "comparison": "Codex vs Claude", "metric": "LPIPS",
        "reference_slope": r["ref_coef"], "interaction": r["coef"],
        "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
    })
    return pd.DataFrame(rows)


def build_top3(shared_only=False):
    """Section 6 prose: mean iteration of each block's three best images."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.top3_iteration(datasets.load(c, shared_only=shared_only))
        rows.append({
            "condition": LABEL[c], "mean_iter": r["mean_iter"],
            "p_block_mean": r["p_block_mean"], "p_row_level": r["p_row_level"],
        })
    return pd.DataFrame(rows)


def build_random_slopes():
    """Random-slope models: iteration slope allowed to vary across targets.

    Reported for the primary metric and for CLPIPS.  ``lrt`` compares the
    random-slope model against the random-intercept model of Table 2.
    """
    rows = []
    for score, name in [("primary", "primary"), ("clpips", "CLPIPS")]:
        for c in CONDITIONS:
            r = models.iteration_slope_random(datasets.load(c, score=score))
            rows.append({
                "metric": name, "condition": LABEL[c],
                "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "p": r["p"], "sd_slope": r["sd_slope"],
                "var_intercept": r["var_intercept"], "var_slope": r["var_slope"],
                "var_block": r["var_block"], "var_residual": r["var_residual"],
                "lrt": r["lrt"], "lrt_p": r["lrt_p"],
            })
    return pd.DataFrame(rows)


def build_dreamsim():
    """The mixed-effects models refit with DreamSim as the similarity score.

    DreamSim is computed identically for all three conditions, so the pooled
    human-versus-agent and agent-versus-agent comparisons use it directly.
    """
    rows = []
    for c in CONDITIONS:
        r = models.iteration_slope(datasets.load(c, score="dreamsim"))
        rows.append({
            "row": LABEL[c],
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": r["delta_1_to_10"],
        })
    for pair, reference, label in [
            (["human", "codex"], "human", "Codex - Human"),
            (["human", "claude"], "human", "Claude - Human"),
            (["codex", "claude"], "codex", "Claude - Codex")]:
        r = models.slope_interaction(
            datasets.load_pooled(pair, score="dreamsim"), reference=reference)
        rows.append({
            "row": label,
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": float("nan"),
        })
    return pd.DataFrame(rows)


def build_scripted_baselines():
    """Iteration slopes of the scripted baselines, with the agents for reference.

    Each pair of baselines starts from one agent's first prompt and is followed
    by that agent's own blocks on the same targets, from the study data.  For
    Codex this is the first block of each target, which is the block whose
    first prompt the baselines start from.  The last three rows of each group
    are differences in slope from pooled models with an interaction term.
    """
    rows = []

    def add(start, label, df):
        r = models.iteration_slope(df)
        rows.append({
            "start": LABEL[start], "row": label, "blocks": df["block_id"].nunique(),
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": r["delta_1_to_10"],
        })

    def difference(start, label, reference_df, other_df):
        pooled = pd.concat([reference_df, other_df], ignore_index=True)
        r = models.slope_interaction(pooled, reference=reference_df["system"].iloc[0])
        rows.append({
            "start": LABEL[start], "row": label, "blocks": pooled["block_id"].nunique(),
            "coef": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p": r["p"], "delta_1_to_10": float("nan"),
        })

    for start in ["codex", "claude"]:
        rnd = datasets.load_baseline("random", start)
        greedy = datasets.load_baseline("greedy", start)
        targets = datasets.baseline_targets(start)
        agent = datasets.load(start, score="primary")
        agent = agent[agent["target"].isin({start + "__" + t for t in targets})]
        agent = agent[agent["block_id"].str.endswith("__b1")].drop(columns=["rank"])

        add(start, "Random edits", rnd)
        add(start, "Greedy edits", greedy)
        add(start, LABEL[start] + ", same targets", agent)
        difference(start, "Greedy - Random", rnd, greedy)
        difference(start, LABEL[start] + " - Random", rnd, agent)
        difference(start, LABEL[start] + " - Greedy", greedy, agent)
    return pd.DataFrame(rows)


def build_block_slopes():
    """Per-block trends: how many blocks improve or worsen on their own."""
    rows = []
    for c in CONDITIONS:
        r = rank_stats.block_slope_counts(datasets.load(c, score="primary"))
        rows.append({"condition": LABEL[c], **r})
    return pd.DataFrame(rows)


def build_prompt_edits():
    """Prompt revision behavior: size of each edit and what is kept."""
    return pd.DataFrame(
        [{"condition": LABEL[c], **prompt_edits.summarise(c)} for c in CONDITIONS])


def build_non_revising_check():
    """Codex results with and without the blocks where no revision occurred."""
    stalled = prompt_edits.non_revising_blocks("codex")
    rows = []
    for label, keep_all in [("All Codex blocks", True), ("Without non-revising blocks", False)]:
        df = datasets.load("codex", score="primary")
        cl = datasets.load("codex", score="clpips")
        if not keep_all:
            df = df[~df["block_id"].isin(stalled)]
            cl = cl[~cl["block_id"].isin(stalled)]
        slope = models.iteration_slope(df)
        slope_cl = models.iteration_slope(cl)
        rnd = models.iteration_slope_random(df)
        rho = rank_stats.spearman_trend(df)
        chi = rank_stats.chi_square_top_iteration(df)
        trend = rank_stats.block_slope_counts(df)
        rows.append({
            "data": label, "blocks": df["block_id"].nunique(),
            "slope": slope["coef"], "slope_p": slope["p"],
            "clpips_slope": slope_cl["coef"], "clpips_p": slope_cl["p"],
            "mean_rho": rho["mean_rho"], "rho_p": rho["p"],
            "chi2": chi["chi2"], "chi2_p": chi["p"],
            "random_slope": rnd["coef"], "random_slope_ci_low": rnd["ci_low"],
            "random_slope_ci_high": rnd["ci_high"], "random_slope_p": rnd["p"],
            "sd_slope": rnd["sd_slope"], "lrt_p": rnd["lrt_p"],
            "improving": trend["improving"], "worsening": trend["worsening"],
        })
    return pd.DataFrame(rows)
