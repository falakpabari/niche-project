# spatialkit

Single source of graph, composition, holdout and ceiling code for sherlock-spatial (COMS 4762) and niche-project (BMCS 4480). numpy, scipy, pandas only.
niche-project carries a vendored copy (`spatialkit/`, same files); `SPATIALKIT_VERSION` holds the sha256 of every file and `tests/test_spatialkit.py` fails if a copy drifts.
Update: edit the source here, run `python spatialkit/_manifest.py`, copy the directory into niche-project.

| area | functions |
|---|---|
| graph | `build_graph(xy, "delaunay_50" / "radius_50" / "knn_10")`, `delaunay_edges`, `adjacency(xy, cap)` (float32 symmetric, 4480 form), `choose_cap`, `graph_stats` |
| composition | `neighbor_composition(A, labels, K, mode="exclude"/"count")` (the lowfrac / avgcomp controls are built from it), `neighbor_counts` |
| holdout | `tile_ids` (5x5 grid), `holdout_block` (whole tiles until >= 20 percent held out), `holdout_random` (same size), `block_folds` (5 folds), `leave_one_group_out` (LOPO / LODO) |
| ceiling | `reliability(rho)`, `ceiling(rho, score="r2" or "r", legacy=False)`, `split_half_ceiling`, `split_half_reliability` (composition target), `half_rho`, `ceilings`, `ceilings_int`, `keep_labels` (contrast target; floor and number of half-splits are arguments) |

## Matched ceiling

`rho` = mean split-half correlation of the noisy target. `reliability(rho) = 2 rho / (1 + rho)` (Spearman-Brown) is the share of the full-sample target's variance that is signal.
- R2 scores (variance explained, R2-like fractions): divide by `ceiling(rho, "r2")` = reliability.
- Correlation scores (Pearson / Spearman r, contrast r): divide by `ceiling(rho, "r")` = sqrt(reliability).
- `legacy=True`: reliability for every score type (an r divided by the reliability, the pre-matching behaviour).

A predictor equal to the truth, with no extra noise, then scores about 1 under the matched ceiling for both types (tested in `tests/test_spatialkit.py`).

## Score type of every division by a ceiling

| repo / place | score | ceiling used | matched |
|---|---|---|---|
| niche-project `niche/evaluate.py` `score`, `evaluate` (DM head, kNN, ridge, floor; within and LOPO), `scripts/prepare_gbm.py` fractions, notebooks, every table of the report | R2 on held-out composition | reliability (Spearman-Brown of the composition split-half r) | yes, R2 / reliability |
| niche-project Spearman columns | rank correlation | none (not divided) | n/a |
| niche-project `prepare_gbm.py` placebo (`fraction_true = r_true / ceil`) | R2 (named `r2_true`) | reliability | yes |
| sherlock-spatial `scripts/04..08`, `followup_*` (per-fold, pooled, cortex) | contrast r and pooled r | sqrt(reliability) = `ceiling(rho, "r")` | yes |
| sherlock-spatial `03_sherlock.py`, `09_aggregate.py` (stored `ceiling_sb` rescored) | r | sqrt of the stored Spearman-Brown reliability (`bound_from_reliability`) | yes |
| sherlock-spatial `results/ceiling_change.csv` (`10_ceiling_change.py`) | r | old = reliability (legacy), new = sqrt | the documented change |
