"""Canonical dataset loading and 10-iteration block reconstruction.

Every analysis in this repository builds its data through this module so that
block and iteration indices are assigned identically everywhere.

Three conditions are analysed:

    human   -- the reused human baseline from an earlier human-only study
    codex   -- GPT-5.3-Codex driven through OpenClaw
    claude  -- Claude Opus 4.6 driven through the official Chrome extension

Block reconstruction
--------------------
Each target-image session contributes exactly 10 generations.  Rows are stored
in collection order within a target and split into consecutive groups of 10; the
position inside a group is the iteration index (1-10) and the group number is
the block index.  ``iter_c`` is the iteration centred at 5.5, so that the model
intercept sits at the middle of a block.

All similarity scores are oriented so that LOWER IS BETTER (closer to target).
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# All three files share one identical schema:
#   target_image, prompt, image_path, similarity_score, clpips_score,
#   dreamsim_score, rank
# so a condition differs only in which file it reads.  Rows are stored in
# collection order within each target.  ``similarity_score`` is the metric
# logged during collection, which is not comparable across conditions;
# ``clpips_score`` is the shared scale defined identically for all three, and
# is what every cross-condition model uses.  ``dreamsim_score`` is the DreamSim
# distance to the target, a second shared scale used as a further check.
TARGET = "target_image"
PRIMARY = "similarity_score"
CLPIPS = "clpips_score"
DREAMSIM = "dreamsim_score"
RANK = "rank"

FILES = {"human": "human.csv", "codex": "codex.csv", "claude": "claude.csv"}

LABELS = {"human": "Human", "codex": "Codex", "claude": "Claude"}
BLOCK_LEN = 10


def shared_targets():
    """Target images that appear in all three conditions."""
    sets = [set(pd.read_csv(DATA_DIR / f)[TARGET]) for f in FILES.values()]
    return set.intersection(*sets)


def load(condition, score="primary", shared_only=False):
    """Return a tidy frame for ``condition`` with block/iteration indices.

    Parameters
    ----------
    condition : {"human", "codex", "claude"}
    score : {"primary", "clpips", "dreamsim"}
        ``primary`` is the metric used in the paper's main analyses
        (Tables 2-4); ``clpips`` is the shared, human-aligned metric used for
        the robustness check (Table 5) and all human-versus-agent comparisons;
        ``dreamsim`` is the DreamSim distance used as a third metric.
    shared_only : bool
        Keep only the targets that appear in all three conditions.

    Returns
    -------
    DataFrame with columns:
        system, target, block_id, target_batch, iteration, iter_c, score, rank
    """
    df = pd.read_csv(DATA_DIR / FILES[condition])
    if shared_only:
        # A boolean filter keeps the remaining rows in their original order,
        # which the iteration index below depends on.
        df = df[df[TARGET].isin(shared_targets())].copy()

    score_col = {"primary": PRIMARY, "clpips": CLPIPS, "dreamsim": DREAMSIM}[score]
    df["score"] = pd.to_numeric(df[score_col], errors="coerce")

    # Rows are stored in collection order within each target, so the iteration
    # index is derived from row position below.  The sort therefore only groups
    # a target's rows together and MUST be stable: every row within a target is
    # tied on the sort key, and an unstable sort would reorder those ties and
    # silently scramble the iteration index.
    df = df.sort_values(TARGET, kind="stable").copy()
    row_in_target = df.groupby(TARGET).cumcount()

    counts = df.groupby(TARGET).size()
    bad = counts[counts % BLOCK_LEN != 0]
    if len(bad):
        raise ValueError(
            f"{condition}: targets whose row count is not a multiple of "
            f"{BLOCK_LEN}:\n{bad}"
        )

    df["iteration"] = (row_in_target % BLOCK_LEN) + 1
    df["iter_c"] = df["iteration"] - (BLOCK_LEN + 1) / 2
    block = (row_in_target // BLOCK_LEN) + 1

    df["system"] = condition
    df["target"] = condition + "__" + df[TARGET].astype(str)
    df["target_batch"] = df["target"] + "__b" + block.astype(str)
    df["block_id"] = df["target_batch"]

    # Within-block preference rank, 1 = best.  All three conditions logged an
    # explicit drag-and-drop ranking of the 10 images in each completed block.
    df["rank"] = pd.to_numeric(df[RANK], errors="coerce")

    cols = ["system", "target", "block_id", "target_batch",
            "iteration", "iter_c", "score", "rank"]
    return df[cols].reset_index(drop=True)


def load_baseline(variant, start="codex"):
    """Return one scripted baseline in the same layout as ``load``.

    ``baseline.csv`` holds two scripted baselines, each one 10-iteration block
    per target: ``random`` applies a random edit to the previous prompt at
    every iteration, and ``greedy`` applies a random edit to the best prompt so
    far and keeps it only if the score improved (column ``kept``).  ``start``
    says whose first prompt the block starts from: the first Codex block of
    the target, or the Claude block.
    """
    df = pd.read_csv(DATA_DIR / "baseline.csv")
    df = df[(df["variant"] == variant) & (df["start"] == start)].copy()
    df["score"] = pd.to_numeric(df[PRIMARY], errors="coerce")
    df["iter_c"] = df["iteration"] - (BLOCK_LEN + 1) / 2
    df["system"] = variant
    df["target"] = f"{variant}_{start}__" + df[TARGET].astype(str)
    df["target_batch"] = df["target"] + "__b1"
    df["block_id"] = df["target_batch"]
    cols = ["system", "target", "block_id", "target_batch", "iteration", "iter_c", "score"]
    return df[cols].reset_index(drop=True)


def baseline_targets(start="codex"):
    """Target images used by the scripted baselines with the given start."""
    df = pd.read_csv(DATA_DIR / "baseline.csv")
    return set(df.loc[df["start"] == start, TARGET])


def load_pooled(conditions, score="clpips", shared_only=False):
    """Concatenate several conditions onto one score scale for pooled models."""
    return pd.concat(
        [load(c, score=score, shared_only=shared_only) for c in conditions],
        ignore_index=True,
    )


def full_blocks_only(df):
    """Drop any block that does not contain a complete set of 10 iterations."""
    sizes = df.groupby("block_id").size()
    keep = sizes[sizes == BLOCK_LEN].index
    return df[df["block_id"].isin(keep)].copy()
