# sherlock_spatial status (COMS 4762)

Last updated 2026-11-06 (after the interim-report runs). The write-up is `INTERIM_REPORT.md`. Branch `sherlock-week1` (local commits; see "Git" below).

## Dates
- **Interim report: 2026-11-13** (Falak's figure, not checked on Courseworks; confirm there).

## Scope for week 1 (agreed)
Steps 1 to 3, the cell-type-only and linear baselines, and one SHERLOCK run on SNU21. NCEM, the SIMVI baseline and the full 5-fold evaluation are next steps, listed at the end.

## Done
| step | what | where |
|---|---|---|
| 1 | Interim-report EDA from the per-section h5ad files (read-only from `niche_transfer`) | `week1/01_eda.py`, `results/eda/`, `figures/eda_*.png` |
| 2 | Cloned SHERLOCK and SHERLOCK_Reproducibility (in `work/`, untracked), installed `azizilab-sherlock` 0.1.0 in an isolated venv, ran the Norman combinatorial example end to end at a **reduced 60 epochs** (tutorial: 500), documented the input format | `week1/02_norman_example.py`, `results/norman_example/`, `SHERLOCK_INPUT_FORMAT.md`, `figures/sherlock_norman_training_curve.png` |
| 3 | Spatial input: 163,469 myeloid cells from the 7 sections, neighbor-type fractions (Delaunay-50) as the descriptor, version-1 pair labels, controls under both definitions, spillover gene masks stored (not applied), 5 block holdouts for SNU21 | `week1/03_build_input.py`, `work/spatial_input_myeloid.h5ad` (untracked, 164 MB), `results/spatial_input/` |
| 4 | SHERLOCK (combinatorial, version-1 pair labels) on SNU21, holdout rep 0, both control definitions; training curve, held-out R², average-neighborhood-vs-control Pearson r | `week1/04_sherlock_snu21.py`, `week1/05_plot_training_curve.py`, `results/sherlock_snu21/`, `figures/sherlock_snu21_*_training_curve.png` |
| 5 (partial) | Baselines on the same fold: cell-type-only, linear on neighbor fractions, linear on subtype + fractions, global mean | same scripts and tables |
| interim | Five-fold baselines + shuffled-neighborhood placebo (`06`), SHERLOCK placebo and retune (validation split, stronger regularization, dose) for both control definitions on fold 0 (`07`), tables and figure (`08`, `09`), report | `week1/06_*` to `09_*`, `results/baselines_folds/`, `results/sherlock_variants/`, `results/interim/`, `figures/interim_effect_r_fraction_of_ceiling.png`, `INTERIM_REPORT.md` |

## Results

### EDA (Delaunay-50, myeloid cells with at least one annotated neighbor)
- 7 sections, 729,307 cells, 4 patients (SNU25 = S1, S2, S5, S34; SNU18 = S6; SNU21; SNU33). 163,469 myeloid cells (SNU25 85,287; SNU21 34,321; SNU18 23,454; SNU33 20,407). Mean graph degree 5.7.
- Pair labels (top two non-myeloid neighbor types present at >= 10% of annotated neighbors): 14 of 36 two-type pairs have >= 200 cells in >= 3 patients. This drops to 6 at a 20% cutoff and 1 at 30%, so the presence threshold matters.
- Controls (lowest 10% within patient x region x subtype strata): the two definitions pick largely different cells (only 12 to 28% of low-fraction controls are also average-composition controls). Low-fraction controls concentrate in a few regions (27% of NE cells, 19% of IFN, 17% of BS). 110 of 266 strata with >= 20 cells have >= 20 low-fraction controls; 99 have >= 20 average-composition controls.
- Ligand-receptor coverage (CellChatDB human, panel of 348 genes): 34 cognate pairs have both genes on the panel (23 ligands, 25 receptors). 19 involve a receptor detected in >= 10% of myeloid cells (28 at >= 5%). This sits at the "about 20 pairs" decision threshold in the proposal, so the encoder-versus-ligand-receptor priority is still open.
- Myeloid-state genes: 63 panel genes assigned to myeloid states in the TSKGA panel file (`results/eda/myeloid_state_genes_63.csv`, with the list printed in the EDA log). The full spillover mask is the other 285 panel genes.

### Norman example (reduced budget: 60 epochs, CPU, about 41 min of training)
ATE Pearson r: all 0.724, singles 0.696, seen pairs 0.753, held-out pairs 0.736. Interaction classification on the 22 held-out pairs: weighted F1 0.626, ARI 0.329. The manuscript reports ATE r about 0.85 for combinations at the full setting, so these are lower as expected. The point was to check the pipeline.

### SNU21, spatial-block holdout rep 0 (same helper and settings as the 4480 folds), one seed
Held-out average-neighborhood-vs-control Pearson r over 20 labels x 348 genes (labels with >= 30 held-out cells). Split-half noise ceiling of this matrix (Spearman-Brown): 0.916 (lowfrac) and 0.906 (avgcomp).

| method | r, lowest-fraction controls | fraction of ceiling | r, average-composition controls | fraction of ceiling |
|---|---|---|---|---|
| SHERLOCK, version 1, pair labels (untuned) | 0.612 | 0.67 | 0.586 | 0.65 |
| cell-type (myeloid subtype) only | 0.729 | 0.80 | 0.723 | 0.80 |
| linear on neighbor fractions | 0.790 | 0.86 | 0.791 | 0.87 |
| linear on subtype + neighbor fractions | 0.839 | 0.92 | 0.845 | 0.93 |

SHERLOCK's r on its own training cells is 0.852 and 0.855, so there is a large train/held-out gap.

Reconstruction R² of counts at the observed library size, held-out: SHERLOCK 0.676 and 0.663; baselines (library size times predicted gene proportions) global mean 0.233, subtype 0.281, fractions 0.339 and 0.333, subtype + fractions 0.351 and 0.345. SHERLOCK reconstructs a cell from its own expression, so this is not a neighborhood prediction and is not comparable to the baselines, only a sanity check. On the log2 CP10K scale SHERLOCK's R² is negative (-0.40); this is a transform artifact (a library x global-proportions predictor gets R² 0.233 in counts but -0.836 on the log scale), so use the counts-scale number.

### What this does and does not show
- This is one untuned run, one fold, one seed. Do not read it as SHERLOCK being worse than a linear model in general.
- Correction: the cell-type-only baseline reached 0.72 to 0.73 on fold 0, but that is the most favorable of the five folds. Over five folds it is 0.50 +- 0.15, linear on fractions 0.80 +- 0.02 and linear on subtype + fractions 0.83 +- 0.02 (`INTERIM_REPORT.md`). The first SHERLOCK retune (fold 0) did not improve the held-out r (0.57 vs 0.61) and the train/held-out gap stayed at about 0.28.
- Linear on fractions adds about 0.06 over subtype alone. Spillover (neighbor-marker transcripts in the cell's own counts) is not excluded yet, so part of that may not be a real niche effect. The masks are built but not applied.
- The "validation ATE" in the training curve is computed on the training cells' effects (it matches the 0.85 training r), not on the held-out region.
- The ceiling here is a new split-half ceiling for the expression-effect matrix. The 4480 composition ceiling (0.41 block) and SIMVI-shift ceiling (0.80 block) apply to different targets and are not applicable to this metric.

## Not done (next steps)
1. NCEM baseline.
2. SIMVI baseline (the SNU21 model is already trained in `niche_transfer`).
3. SHERLOCK on folds 1 to 4 and more seeds (the five-fold baselines and the SHERLOCK placebo/retune on fold 0 are done); random-cell regime.
4. Apply the two spillover masks to the response, then recompute everything.
5. Hypotheses to test for the SHERLOCK gap, none tested yet: condition on myeloid subtype (use `treatment_key`), merge or drop rare labels, more regularization or fewer epochs, a lower-rank covariance.
6. The set-composition extension and the set transformer (explicitly not started).
7. Decide encoder versus ligand-receptor weighting once the baselines are in.
8. Confirm the interim date on Courseworks.

## Disclosure
`sherlock_spatial/spatialkit` is lifted from the 4480 pipeline. The repo README says both instructors have to be told. The README says a revised 4762 proposal copy (`proposal_v2_shared_code.tex`) states it; confirm the 4762 instructor has actually been told.

## How to rerun (VM `falak-pabari-cll-cpu`, us-central1-b)
Repo clone: `/mnt/disks/gse311112/niche-project`; always use the data disk (the boot disk is 96% full). Environment: `sherlock_spatial/work/venv` (inherits the shared `niche_transfer/env`, which is not modified). Check `top` first; the VM is shared and has `@reboot` cron jobs (Cell Ranger batch, scVI) that start whenever it boots.
```
cd /mnt/disks/gse311112/niche-project/sherlock_spatial
work/venv/bin/python week1/01_eda.py                      # about 1 min
work/venv/bin/python week1/03_build_input.py              # about 1.5 min
NT=24 work/venv/bin/python week1/02_norman_example.py 60 10   # about 50 min
NT=24 work/venv/bin/python week1/04_sherlock_snu21.py lowfrac 300 0   # about 6 min (or avgcomp)
```
SHERLOCK resets torch to 32 threads regardless of `NT`, so only run one heavy job at a time.
F1 to F6 (ridge only, about 2 minutes on a laptop): `python3 scripts/15_f_items.py` (add `--quick` for a smoke test).

## F1 to F6 results
Script `scripts/15_f_items.py`, outputs in `results/final/` (f_items.csv, f_items_summary.csv, f_decision.txt, f_items_notes.md) and `figures/f_gain_within.png`, `figures/f_gain_lopo.png`. Ridge (alpha 1.0, 0.1 as sensitivity), contrast score = contrast r / contrast ceiling, gene sets 348 / 63 / 285, 5 folds x 3 seeds within patient, leave-one-patient-out. Sanity check: SNU21 fold 0 lowfrac additive pooled r 0.78964 (November 0.78964), ceiling 0.91558 (0.91558).
- Gain after squares (c minus b), 63 genes, lowfrac: SNU21 +0.0049 +- 0.0019 (5 of 5 folds, t 5.85, p 0.0043); SNU18 +0.0164, SNU25 +0.0212, SNU33 +0.0211 (all 5 of 5).
- Leave-one-patient-out, 63 genes: SNU18 -0.0318, SNU21 -0.0087, SNU25 -0.0230, SNU33 -0.0005 (0 of 4 positive).
- Decision: the interaction term does not survive (within-patient criterion met, leave-one-patient-out criterion not met). November set-composition SHERLOCK: +0.004 +- 0.016 over pair labels, run before the decision.

## Git
Commits are local on `sherlock-week1`. The deploy key on the VM is read-only, so `git push` is rejected ("key has been marked as read only"). To push, add a deploy key with write access (or push from a machine with GitHub credentials).
