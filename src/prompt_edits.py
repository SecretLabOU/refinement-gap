"""Prompt-edit analysis: how each prompt differs from the one before it.

Prompts are reduced to sets of lower-cased word tokens with a short stop-word
list removed.  For each block the analysis measures how much of the prompt
changes at each revision, whether words added in a revision are kept in the
next one, and whether that depends on the revision having improved the score.
The measures are lexical: they describe what was written, not why.
"""

import re

import numpy as np
import pandas as pd
from scipy import stats

from datasets import BLOCK_LEN, DATA_DIR, FILES, TARGET

STOP_WORDS = set(
    "a an the of in on at to for with and or is are as by from that this it its".split()
)


def tokens(prompt):
    words = re.findall(r"[a-z0-9]+", str(prompt).lower())
    return {w for w in words if w not in STOP_WORDS}


def _blocks(condition):
    df = pd.read_csv(DATA_DIR / FILES[condition]).sort_values(TARGET, kind="stable")
    row = df.groupby(TARGET).cumcount()
    df["iteration"] = row % BLOCK_LEN + 1
    df["block_id"] = df[TARGET] + "__b" + (row // BLOCK_LEN + 1).astype(str)
    for _, block in df.groupby("block_id", sort=False):
        yield block.sort_values("iteration")


def summarise(condition):
    """Revision statistics for one condition, averaged over revisions/blocks."""
    steps, per_block = [], []
    for block in _blocks(condition):
        tok = [tokens(p) for p in block["prompt"]]
        raw = [str(p).strip().lower() for p in block["prompt"]]
        score = block["similarity_score"].tolist()

        kept_improved, kept_worsened = [], []
        for t in range(1, BLOCK_LEN):
            prev, cur = tok[t - 1], tok[t]
            union = prev | cur
            added = cur - prev
            step = {
                "change": 1 - len(prev & cur) / len(union) if union else 0.0,
                "added": len(added),
                "removed": len(prev - cur),
                "identical": raw[t] == raw[t - 1],
            }
            if t + 1 < BLOCK_LEN and added:
                kept = len(added & tok[t + 1]) / len(added)
                step["kept_next"] = kept
                # lower score is better, so a drop in score is an improvement
                (kept_improved if score[t] < score[t - 1] else kept_worsened).append(kept)
            steps.append(step)

        per_block.append({
            "first_survives": len(tok[0] & tok[-1]) / len(tok[0]) if tok[0] else np.nan,
            "len_first": len(tok[0]),
            "len_last": len(tok[-1]),
            "kept_improved": np.mean(kept_improved) if kept_improved else np.nan,
            "kept_worsened": np.mean(kept_worsened) if kept_worsened else np.nan,
        })

    steps, per_block = pd.DataFrame(steps), pd.DataFrame(per_block)

    # Paired comparison within blocks: are added words kept more often after a
    # revision that improved the score than after one that worsened it?
    both = per_block.dropna(subset=["kept_improved", "kept_worsened"])
    test = stats.ttest_rel(both["kept_improved"], both["kept_worsened"])

    return {
        "blocks": len(per_block),
        "change_per_revision": steps["change"].mean(),
        "words_added": steps["added"].mean(),
        "words_removed": steps["removed"].mean(),
        "identical_pct": 100 * steps["identical"].mean(),
        "length_first": per_block["len_first"].mean(),
        "length_last": per_block["len_last"].mean(),
        "kept_next": steps["kept_next"].mean(),
        "kept_after_improvement": both["kept_improved"].mean(),
        "kept_after_worsening": both["kept_worsened"].mean(),
        "kept_difference_p": float(test.pvalue),
        "first_prompt_survives": per_block["first_survives"].mean(),
    }


def non_revising_blocks(condition):
    """Blocks in which the prompt was resubmitted instead of revised.

    A block counts as non-revising when it contains at most two distinct
    prompts once trailing ``--vNNN`` tags are ignored.  Returns block ids in
    the form used by ``datasets.load``.
    """
    out = set()
    for block in _blocks(condition):
        core = (block["prompt"].astype(str)
                .str.replace(r"\s*--v\d+", "", regex=True).str.strip().str.lower())
        if core.nunique() <= 2:
            out.add(condition + "__" + block["block_id"].iloc[0])
    return out
