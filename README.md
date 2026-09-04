# The Refinement Gap — Reproducibility Package

Reproduces every number, table, and figure in *The Refinement Gap: A
Mixed-Effects Comparison of Human and Agentic Prompt Refinement in Image
Regeneration*.

```bash
pip install pandas numpy scipy statsmodels matplotlib
python run_all.py
```

Rebuilds every table and figure from `data/`, prints each table, and writes it
to `outputs/`. Takes 10–25 minutes; `--no-figure` skips Figure 3 and the
matplotlib dependency.

## Data

One file per condition, all with the same six columns. Each row is one
generation: a prompt, the image it produced, and how that image scored and
ranked against the target.

| Column | Description |
|--------|-------------|
| `target_image` | The target being regenerated, e.g. `1.png` |
| `prompt` | The prompt written for this iteration |
| `image_path` | Path of the generated image (images not distributed) |
| `similarity_score` | **Primary metric.** The score logged during collection |
| `clpips_score` | CLPIPS — the shared scale, defined identically for all three |
| `rank` | **Drag-and-drop ranking of the block's 10 images** (1 = best) |

| File | Condition | Rows | Targets | Blocks |
|------|-----------|------|---------|--------|
| `human.csv` | 20 participants, web study UI | 1,500 | 97 | 150 |
| `codex.csv` | GPT-5.3-Codex via OpenClaw | 1,360 | 93 | 136 |
| `claude.csv` | Claude Opus 4.6 via Chrome extension | 1,000 | 100 | 100 |

Lower scores are better. `similarity_score` is not comparable across
conditions, so cross-condition models use `clpips_score`.

**Rows are in collection order within each target and must stay that way** —
the iteration index is derived from row position, so re-sorting a file silently
invalidates every result.

The human data is reused from an earlier human-only study of the same task.

## Scripts

| File | Does |
|------|------|
| `run_all.py` | Runs everything and writes `outputs/` |
| `src/datasets.py` | Loads a condition; rebuilds 10-iteration blocks |
| `src/models.py` | The random-intercept mixed-effects fits |
| `src/rank_stats.py` | Spearman trend, top-3 iteration, chi-square |
| `src/analyses.py` | Assembles each table |
| `src/figure_trajectories.py` | Figure 3 |

## Outputs

| File in `outputs/` | Paper element |
|--------------------|---------------|
| `dataset_summary.csv` | Section 4 dataset sizes |
| `table2_mixed_effects.csv` | Table 2 — mixed-effects iteration slopes |
| `table3_rank_trend.csv` | Table 3 — Spearman rank trend |
| `table4_chi_square.csv` | Table 4 — chi-square on top-ranked iteration |
| `table5_clpips_robustness.csv` | Table 5 — CLPIPS robustness check |
| `pooled_models.csv` | Section 6 — RQ2 and RQ3 pooled models |
| `top3_iteration.csv` | Section 6 — mean iteration of top-3 images |
| `trajectory_comparison.pdf` / `.png` | Figure 3 |
| `figure3_trajectory_data.csv` | The values plotted in Figure 3 |
