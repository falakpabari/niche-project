# Estimating niche effects on glioblastoma myeloid cells with a perturbation model: interim report

Falak Pabari (solo), COMS 4762. Interim report due 2026-11-13 (date as given by Falak, not checked on Courseworks).
Code, tables and figures are in `sherlock_spatial/` (branch `sherlock-week1`); every number below comes from a file in `results/`.

## 1. Question and approach

Microglia and macrophages in glioblastoma look different depending on what surrounds them. Either neighbors change the cell, or cells in certain states end up in certain places. I treat a cell's neighborhood as a perturbation of that cell and use SHERLOCK [1] (a VAE for perturbation screens: control cells define a baseline, each perturbation shifts it, pairs are scaled sums plus an interaction term) to estimate the effect of each neighbor type. The data are the Xenium glioblastoma atlas of Sonpatki et al. [2].

This report covers what is done so far: the data, the way I turn neighborhoods into perturbation labels and controls, a set of baselines and placebos, and a first tuning of SHERLOCK on one patient (SNU21). The comparison of linear models against SHERLOCK below is **preliminary**: SHERLOCK was run on one fold with one seed after one round of tuning, and the linear models were not tuned at all.

## 2. Data

Seven Xenium sections from four patients (a 348-gene panel, 729,307 annotated cells). Cells per major type and patient (authors' annotation):

| type | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| myeloid | 19,033 | 31,334 | 50,937 | 13,183 |
| microglia | 4,506 | 3,086 | 34,616 | 7,236 |
| neoplastic | 18,546 | 14,370 | 26,590 | 186,901 |
| oligodendrocyte | 6,477 | 13,372 | 70,319 | 8,090 |
| fibroblast | 1,761 | 9,772 | 3,712 | 10,049 |
| lymphoid | 4,094 | 5,593 | 10,062 | 4,005 |
| endothelial | 1,756 | 6,083 | 15,725 | 8,773 |
| pericytes | 9,076 | 5,721 | 8,838 | 12,691 |
| astrocyte | 1,214 | 1,905 | 23,915 | 5,970 |
| neurons | 681 | 2,346 | 37,499 | 6,177 |
| OPC | 14 | 283 | 8,525 | 104 |
| unlabeled | 4,621 | 1,345 | 6,264 | 2,137 |

SNU25 is four sections (S1, S2, S5, S34). I use the 163,469 myeloid and microglia cells that have at least one annotated neighbor (SNU25 85,287; SNU21 34,321; SNU18 23,454; SNU33 20,407). Neighbors come from a Delaunay graph with edges over 50 microns removed (mean degree 5.7, under 1% isolated cells).

**Neighbor composition.** For each myeloid cell, the fraction of its annotated neighbors of each non-myeloid type. On average 56% of a myeloid cell's neighbors are non-myeloid. The most common neighbors are oligodendrocytes (mean fraction 0.18) and neoplastic cells (0.13); OPCs are rare (0.01).

**Perturbation labels.** A neighbor type counts as present at a fraction of at least 0.1. The label is the two most abundant present types ("A+B"), a single present type, or none. Of 36 two-type pairs, 14 have at least 200 cells in at least 3 patients. At a presence threshold of 0.2 this drops to 6, and at 0.3 to 1, so the threshold matters.

**Controls.** Two definitions, each taking the lowest 10% within strata of patient x anatomical region x myeloid subtype (strata under 20 cells are skipped): (a) the lowest total non-myeloid fraction ("lowfrac"), and (b) the composition closest to the patient average ("avgcomp"). They pick largely different cells: only 12 to 28% of lowfrac controls are also avgcomp controls. Lowfrac controls (the patient-wide version of the flag) concentrate in a few regions (27% of cells in the necrotic region NE, 19% in IFN, 17% in BS), which supports the concern that "few non-myeloid neighbors" is itself a niche. In SNU21 there are 4,743 lowfrac and 3,618 avgcomp controls, with 618 cells in both.

**Gene panel.** Of 3,233 CellChatDB human interactions, 34 cognate pairs have both genes on the panel (23 ligands, 25 receptors); 19 of them involve a receptor detected in at least 10% of myeloid cells (28 at 5%). That is right at the threshold I set in the proposal (about 20 pairs) for preferring a set encoder over ligand-receptor weighting, so that decision is open. The panel marks 63 genes as myeloid-state genes (assigned to monocyte, microglia, macrophage, dendritic-cell and granulocyte states); the other 285 are candidate spillover genes.

## 3. Methods so far

**Task and metric.** On SNU21, I hold out whole spatial tiles (5 x 5 grid, until 20% of cells are held out; five folds, the same helper and settings as my other project). For each label with at least 30 held-out cells (16 to 20 per fold), the observed effect is the mean log2(CP10K+1) of its held-out cells minus that of the held-out controls. A model's prediction is scored by the Pearson r between predicted and observed effects, over all labels and 348 genes. I also report it as a fraction of a noise ceiling: the held-out cells are split into random halves, the effects of the two halves are correlated, and the Spearman-Brown correction gives the ceiling (0.84 to 0.94 across folds). The ceilings from my other project (composition 0.41, SIMVI shift 0.80) are for different targets and do not apply here.

**Baselines** (fit on the training cells, predicting log2 CPM per cell, effects computed from the predictions in the same way): cell-type only (mean expression of the myeloid subtype), linear on the nine neighbor fractions, and linear on subtype plus fractions (ridge, alpha 1).

**Placebo.** The training cells' neighborhoods (fractions, or labels and doses for SHERLOCK) are permuted among the training cells. The held-out cells keep their true neighborhoods. A model that uses real neighborhood information should drop to the level that its other inputs give.

**SHERLOCK.** Combinatorial mode with synergy, pair labels, all 348 genes (spillover masks are built but not applied). "v1" is the week-1 setting: 300 epochs, L0 weight 0.1, no validation split. The retune changes three things: (i) a validation block taken from the training region (15% of training cells) and selection of the epoch with the best validation effect r, (ii) stronger regularization (L0 weight 0.5, L1 and L2 and synergy penalties 1e-2, KL weight 2 instead of 1), and (iii) optionally a dose. SHERLOCK's library has no per-cell dose input, so I added one: for pair-labelled cells the scale of each parent, c_k, is the neighbor fraction of that type divided by its mean among cells carrying it (clipped to 0 to 2), instead of a learned constant. At evaluation c_k is 1, the typical dose. The labels still select which two types enter, so this is not yet the set-composition model.

## 4. Preliminary results

### 4.1 Baselines and placebo, five folds (mean +- sd over folds; fraction of ceiling in brackets)

| method | controls: lowfrac | controls: avgcomp |
|---|---|---|
| cell-type (subtype) only | 0.51 +- 0.16 (0.56 +- 0.16) | 0.50 +- 0.15 (0.56 +- 0.16) |
| linear on neighbor fractions | 0.80 +- 0.02 (0.88 +- 0.02) | 0.80 +- 0.01 (0.90 +- 0.04) |
| linear on subtype + fractions | 0.83 +- 0.02 (0.91 +- 0.02) | 0.83 +- 0.02 (0.93 +- 0.03) |
| linear on fractions, shuffled | -0.07 +- 0.04 (-0.07 +- 0.04) | -0.01 +- 0.07 (-0.01 +- 0.08) |
| linear on subtype + fractions, shuffled | 0.45 +- 0.20 (0.49 +- 0.22) | 0.43 +- 0.22 (0.48 +- 0.24) |

The neighbor fractions carry real signal: the linear model on fractions alone reaches 0.8, and shuffling the neighborhoods drops it to about zero. Subtype alone is weak and varies a lot between folds. (In week 1 I wrote that the cell-type-only baseline "already reaches 0.72 to 0.73". That was fold 0 only, the most favorable of the five folds; the five-fold mean is 0.50.) Adding subtype to the fractions helps a little (+0.03), and the shuffled version of that model (0.45) is about what subtype gives by itself, so its gain over the shuffled model, about 0.38, comes from the neighborhoods.

### 4.2 SHERLOCK variants, fold 0, one seed (ceiling 0.916 for lowfrac, 0.906 for avgcomp)

| variant | controls | val r | train r | held-out r | held-out / ceiling | train minus held-out |
|---|---|---|---|---|---|---|
| v1 | lowfrac | - | 0.852 | 0.612 | 0.67 | 0.24 |
| retune | lowfrac | 0.628 | 0.852 | 0.567 | 0.62 | 0.29 |
| retune + dose | lowfrac | 0.603 | 0.765 | 0.564 | 0.62 | 0.20 |
| v1, shuffled | lowfrac | - | 0.076 | -0.078 | -0.09 | - |
| retune + dose, shuffled | lowfrac | 0.045 | -0.038 | -0.015 | -0.02 | - |
| v1 | avgcomp | - | 0.855 | 0.586 | 0.65 | 0.27 |
| retune | avgcomp | 0.694 | 0.863 | 0.585 | 0.65 | 0.28 |
| retune + dose | avgcomp | 0.643 | 0.808 | 0.534 | 0.59 | 0.28 |
| v1, shuffled | avgcomp | - | 0.200 | -0.165 | -0.18 | - |
| retune + dose, shuffled | avgcomp | -0.054 | 0.094 | 0.083 | 0.09 | - |

("Train r" is the agreement with the training cells' own effects. For the shuffled runs these are the permuted labels' effects.) The held-out r is 0.53 to 0.61 for every real SHERLOCK run and about zero for every shuffled one, so SHERLOCK also finds real neighborhood signal.

**The overfitting did not close.** The retune did not improve the held-out r (0.567 vs 0.612 for lowfrac, 0.585 vs 0.586 for avgcomp). The gap between train and held-out stayed at 0.28 to 0.29, and the validation r (0.60 to 0.69) sits between the two, so the gap is not specific to the test tiles. The dose lowered the train r (0.852 to 0.765 for lowfrac) but not the held-out r, and in the avgcomp run its best validation epoch was the last one (300), so it may not have converged. I did not test whether more epochs or other regularization settings help.

### 4.3 The two control definitions

Because an effect is a label mean minus a control mean, changing the control definition adds the same per-gene offset to every label's effect. The contrasts between labels are therefore identical by construction. The offset is not small: over all SNU21 cells with the same perturbed groups, the observed effects under the two definitions correlate at r = 0.88 (per label, median 0.89, lowest 0.47), and their mean absolute difference is 0.20 against a mean absolute effect of 0.36. The baseline scores are almost the same under the two definitions (table 4.1), and SHERLOCK's scores differ by 0.02 to 0.03 for v1 and retune and by 0.03 for the dose (0.564 vs 0.534). The agreement of SHERLOCK's predicted effects between the two definitions is 0.93 to 0.96 after removing the shared per-gene profile, but all runs use seed 0 and the shuffled v1 run agrees at 0.80, so this number is partly shared initialization and should not be read as a result.

### 4.4 Linear models vs SHERLOCK (preliminary)

On the same fold (fold 0) and controls (lowfrac), linear on fractions reaches 0.79 (0.86 of ceiling) and linear on subtype plus fractions 0.84 (0.92), against 0.56 to 0.61 (0.62 to 0.67) for SHERLOCK. Across five folds the linear models are stable (0.80 and 0.83, sd 0.02). So, in this setting and on this metric, a ridge regression on the neighbor fractions predicts held-out average effects better than my first SHERLOCK runs. I am treating this as preliminary for these reasons:
- SHERLOCK has one fold, one seed, and one tuning round; the linear models need no tuning.
- The metric rewards predicting average expression per neighborhood. SHERLOCK is built to estimate counterfactual effects of discrete interventions under assumptions that neighborhoods probably violate (cells are not randomly assigned to niches), so a lower score here does not by itself say it would be worse for the question in section 1.
- Spillover (neighbor-marker transcripts in the cell's own counts, from segmentation) is not removed. Some of the linear model's signal may come from there, and SHERLOCK sees it too.
- All of this is SNU21, one patient. Nothing is tested on other patients yet.
- The predicted effect of SHERLOCK is a log of expected profiles and the observed one a mean of logs, so the two are not exactly the same quantity (the same convention as in SHERLOCK's own examples).

## 5. Next steps

1. NCEM and SIMVI baselines on the same folds (SIMVI is already trained for SNU21).
2. SHERLOCK on all five folds and more than one seed, so that it has a mean and sd like the baselines.
3. Apply the spillover masks (top 10 markers per neighbor type; the 285 non-myeloid-state genes) to the response and recompute everything.
4. Understand the train/held-out gap: more regularization, fewer or merged labels (some have under 300 cells), conditioning on subtype.
5. The set-composition model (all present types, with fractions as doses, no triple terms) and the set-transformer encoder, and the ligand-receptor weighting once the encoder question is settled (section 2).
6. Other patients, and the cross-patient check that effects keep the same sign in at least three of four.

## 6. Reproducing

All scripts are in `sherlock_spatial/week1/` (`01_eda.py`, `03_build_input.py`, `04_sherlock_snu21.py`, `06_baselines_folds.py`, `07_sherlock_variants.py`, `08_aggregate.py`, `09_control_agreement_centered.py`); tables are in `results/` and figures in `figures/` (the main one is `interim_effect_r_fraction_of_ceiling.png`). The input file `work/spatial_input_myeloid.h5ad` (164 MB) is not tracked. `STATUS.md` lists the run commands and the VM notes. The Norman combinatorial example was run at a reduced 60 of 500 epochs to check the pipeline (`SHERLOCK_INPUT_FORMAT.md`).

The shared utility code (`spatialkit`) comes from my other course project; both instructors have to be told, as the repo README says.

## References

[1] Zhang, M., Myers, J. D., Shi, L. et al. SHERLOCK: Structured representation learning and causal inference of downstream perturbation effects. bioRxiv (2026). https://doi.org/10.64898/2026.09.25.754573
[2] Sonpatki, P., Park, H. J., Xing, Y. L. et al. A spatially resolved human glioblastoma atlas reveals distinct cellular and molecular patterns of anatomical niches. Nat. Commun. (2026). https://doi.org/10.1038/s41467-026-69716-2
[3] Fischer, D. S., Schaar, A. C. & Theis, F. J. Modeling intercellular communication in tissues using spatial graphs of cells. Nat. Biotechnol. 41, 332-336 (2023). https://doi.org/10.1038/s41587-022-01467-z
[4] Dong, M., Su, D. G., Kluger, H., Fan, R. & Kluger, Y. SIMVI disentangles intrinsic and spatial-induced cellular states in spatial omics data. Nat. Commun. 16, 2990 (2025). https://doi.org/10.1038/s41467-025-58089-7
