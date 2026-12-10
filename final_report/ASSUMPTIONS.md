# Assumptions of the method, with the evidence for each

Fractions are of the split-half ceiling. SNU21 unless stated. New checks are the notebooks in `step11/`.

## a. Expression carries information about neighbors

**Evidence already in the repo**
- Within patient, held-out tissue tiles: 85% on SNU21, 76 to 85% across the four patients.
- Placebo (targets permuted across cells): -11% on held-out tiles, -4% on random cells (`step8/STEP8_REPORT.md`).
- On the SIMVI shift target, the 63 myeloid and microglia genes alone recover 81 to 89% of the ceiling, and the 284 other genes (never seen by SIMVI) recover 55 to 66% on SNU21 (`STEP7_REPORT.md`).
- Across four datasets the within-sample accuracy is higher where more genes mark neighbor types (`external/predictability_diagnostic.csv`: GBM 0.78 marker fraction, 79%; breast 0.67, 64%; lung 0.32, 34%; brain 0.54, 30%).

**New check: gene sets without markers of other cell types** (`step11_1a_gene_sets.ipynb`, composition target)

| input genes | genes | fraction of ceiling |
|---|---|---|
| all genes | 347 | 85% |
| 63 myeloid and microglia state genes | 63 | 39% |
| the same, renormalized on their own counts | 63 | 33% |
| neighbor-type marker genes only | 284 | 83% |
| response programs, all panel genes | 21 | 17% |
| response programs that are not another type's marker | 8 | -8% |

Each single program (hypoxia, interferon, TGF-beta, antigen presentation) is at or below zero.

**What it means.** A third to under half of the contact signal survives when genes that mark other cell types are removed. The rest needs those genes, and this test cannot tell the cell's own expression of them from transcripts that leaked from the neighbor. So the assumption holds, but "the cell's own response to its neighbors" is only supported for the smaller part. The response programs in this panel are too few genes to carry the signal by themselves.

**Limits.** The panel types every gene as a marker of some cell type, so the strict response set is only 8 genes. Myeloid and microglia markers can also leak from myeloid neighbors, so 39% is not free of leakage either. The program gene lists were chosen by hand.

**Second check: nucleus-only counts** (`step11_1e_nuclear.ipynb`; SNU21, same cells, genes and folds). Only transcripts that overlap the nucleus are counted, which removes cytoplasm and cell-boundary transcripts. Nuclei hold 19% of the transcripts, so a control thins the whole-cell counts to the same depth.

| input genes | whole cell | whole cell thinned to nuclear depth | nucleus only |
|---|---|---|---|
| all 347 | 85% | 63% | 39% |
| 284 neighbor-marker genes | 83% | 58% | 33% |
| 63 state genes | 39% | 15% | 11% |

**What it means.** The contact signal survives the removal of boundary transcripts, in part: 39% of ceiling against 63% at the same depth, so about three fifths of it. The rest needs cytoplasmic transcripts, either leaked from neighbors or the cell's own cytoplasmic mRNA; this test cannot separate the two. A nuclear transcript can also lie above or below a neighbor in the section, so nucleus-only counts are not guaranteed free of leakage.

## b. Counts over about six neighbors are Dirichlet-multinomial

**Evidence already in the repo**
- Same network, three output heads, SNU21 held-out tiles: mean squared error 80%, multinomial 82%, Dirichlet-multinomial 85% (with 1,000 paired cells: 48%, 57%, 64%).
- Fitted concentration sums are small (median 25 with all cells, 10 with 1,000), which means a variance 1.2 to 1.5 times the multinomial one at six neighbors (`step10/STEP10_REPORT.md`).

**New check: dispersion test per patient** (`step11_1b_dispersion.ipynb`; observed variance of neighbor counts divided by the multinomial expectation)

| patient | within subtype | within subtype, non-overlapping neighborhoods | around the model's held-out prediction |
|---|---|---|---|
| SNU18 | 1.47 | 1.54 | 1.20 |
| SNU21 | 1.49 | 1.63 | 1.14 |
| SNU25 | 1.35 | 1.41 | 1.12 |
| SNU33 | 1.99 | 2.35 | 1.38 |

All twelve have p = 0.002, the smallest value 500 simulations can give. No simulated multinomial dataset reached a ratio above 1.04.

**What it means.** The counts are more spread than a multinomial allows, both within a subtype and after conditioning on expression, so the extra Dirichlet parameter is needed. Neighboring cells share neighbors, so the p-values on all cells are optimistic; the non-overlapping subset gives the same answer. The test shows overdispersion. It does not show that the Dirichlet is the right shape for it, and the ratio around the model also includes model error.

## c. Delaunay with a 50 um cap is the right neighborhood

**Evidence** (no new run)
- Moving the cap from 30 to 70 um on SNU21 changes the mean degree from 5.0 to 5.9 and the DM fraction only between 0.86 and 0.88 (`step10/delaunay_checks.ipynb`).
- No myeloid cell has degree 0 at 50 um in any patient; 0.1 to 1.2% have degree 1 or 2.
- Larger neighborhoods (k nearest, two hops, 100 um radius) raise the ceiling from 0.41 to 0.87 and lower the DM fraction from 87% to 52% (`step9/results_scale_test_table.csv`).

**What it means.** The result does not depend on the cap. The choice of touching neighbors is a choice of question: expression says more, as a share of what is attainable, about contacts than about the wider surroundings. It is not the neighborhood with the highest raw predictability.

## d. The split-half ceiling is the attainable maximum

**Evidence already in the repo**
- Definition: split each cell's neighbors in two at random, correlate the halves, correct to full size (Spearman-Brown).
- By degree bin the ceiling rises with the number of neighbors (0.37 at 2 to 3, 0.47 at 8 or more), as a noise ceiling should.

**New check: a second estimator** (`step11_1d_ceiling.ipynb`). Test-retest on adjacent sections is not possible: a cell lies in one section only. Instead the neighbors are resampled, which gives the sampling variance of each cell's composition and from it the largest reachable R2.

| patient | split-half | resampling |
|---|---|---|
| SNU18 | 0.426 | 0.453 |
| SNU21 | 0.409 | 0.437 |
| SNU25 | 0.292 | 0.314 |
| SNU33 | 0.603 | 0.628 |

**What it means.** The two agree closely (correlation 1.000 over patients and repeats). Resampling is higher by 0.02 to 0.03 everywhere, so fractions quoted against the split-half ceiling would be 4 to 7% lower in relative terms against this one (85% would read as about 80%). Both treat a cell's neighbors as independent draws and neither counts segmentation or labeling error, so "ceiling" means the limit set by neighbor sampling noise, not a limit on all possible error.
