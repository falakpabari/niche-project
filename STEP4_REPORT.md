# Step 4: consensus coarse niches and floor baselines (SNU21)

Run: `bash run_step4.sh` (`src/05_consensus_niches.py`, `src/06_baselines.py`; config blocks `step4` and `reporting`; hash `afea06ee`). Three changes from the original step 4 spec were made as requested: (1) the primary metrics are continuous, (2) niches are consensus coarse niches at fixed k, (3) both treatments of unannotated cells were run. Figures are in `figures/` (`consensus_niche_composition`, `consensus_niches_<section>`, `consensus_niches_vs_anatomical`, `step4_baselines`).

## 1. How unannotated cells enter the composition (decision: exclude)
"Count" treats a neighbor with no cell-type label (blank in the authors' table) as an `unlabeled` type; "exclude" drops such neighbors and renormalizes over labeled neighbors. Both were run for everything below.
| k | ARI count vs exclude | niche with most unlabeled neighbors: share of cells | mean unlabeled fraction there (elsewhere) | where its cells go under 'exclude' |
|---|---|---|---|---|
| 3 | 0.980 | 33% | 0.016 (0.004) | 99% into one niche |
| 4 | 0.969 | 24% | 0.019 (0.004) | 96% into one niche |
| 5 | 0.979 | 15% | 0.021 (0.005) | 97% into one niche |

At fixed k = 3 to 5 the two treatments give nearly identical niches (ARI 0.97 to 0.98), only about 1% of cells have 30% or more unlabeled neighbors, and the niche with the most unlabeled neighbors is not a tissue-edge niche: its mean unlabeled fraction is 0.016 to 0.021 and 96 to 99% of its cells fall into one niche under "exclude". The tissue-edge niche found earlier (Leiden, Delaunay-50, step 3: 2,446 cells, 44% unlabeled neighbors, 1.5% of cells) exists only as a fine-resolution cluster and only when unlabeled neighbors are counted; it does not exist at k <= 5. **Decision: "exclude" is the default** (blank-typed cells are missing labels, not a cell type), and all tables below use it. On the baselines the two treatments differ by at most 0.003 in R².

## 2. Consensus coarse niches (fixed k, KMeans on composition averaged over Delaunay-50, kNN-10 and radius-50)
Pooled over 7 sections, 163,469 myeloid and microglia cells (cells with at least one labeled neighbor in all three graphs). Composition heatmaps for k = 3, 4, 5: `figures/consensus_niche_composition.png`. At k = 4: niche 0 (60,955 cells) is 60% myeloid neighbors (tumor/myeloid-rich); niche 1 (39,973) is 48% oligodendrocyte plus 20% myeloid; niche 2 (24,598) is 44% neoplastic plus 26% myeloid; niche 3 (37,943) is mixed with microglia 22%, astrocyte, neuron and endothelial neighbors.
Silhouette of the consensus clustering (this is higher than the Leiden niches in step 3, which had 0.08 at the default graph, but still low):
| k | silhouette (exclude) | silhouette (count) |
|---|---|---|
| 3 | 0.232 | 0.230 |
| 4 | 0.228 | 0.225 |
| 5 | 0.234 | 0.230 |

**ARI across graphs at fixed k** (each graph clustered separately on its own composition; consensus = averaged composition):
| comparison | k=3 | k=4 | k=5 |
|---|---|---|---|
| delaunay_50 vs knn_10 | 0.50 | 0.49 | 0.47 |
| delaunay_50 vs radius_50 | 0.33 | 0.29 | 0.32 |
| knn_10 vs radius_50 | 0.46 | 0.40 | 0.47 |
| delaunay_50 vs consensus | 0.64 | 0.63 | 0.62 |
| knn_10 vs consensus | 0.72 | 0.71 | 0.71 |
| radius_50 vs consensus | 0.55 | 0.46 | 0.54 |

Agreement across graphs is much better at fixed k than for the step 3 Leiden niches (ARI 0.05 to 0.31), and the consensus reproduces the Delaunay-50 and kNN-10 niches at ARI 0.62 to 0.72. Radius-50 remains the outlier (ARI 0.28 to 0.34 with Delaunay-50), consistent with its density-dependent neighborhood size.
**ARI across patients at fixed k** (fit niches on one patient, assign another by nearest centroid, compare with that patient's own clustering):
| k | min | median | max |
|---|---|---|---|
| 3 | 0.13 | 0.32 | 0.56 |
| 4 | 0.23 | 0.36 | 0.63 |
| 5 | 0.27 | 0.43 | 0.56 |

Matrix for k = 4:
| fit on \ assigned to | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| SNU18 |  | 0.36 | 0.35 | 0.63 |
| SNU21 | 0.51 |  | 0.23 | 0.37 |
| SNU25 | 0.29 | 0.26 |  | 0.37 |
| SNU33 | 0.48 | 0.29 | 0.38 |  |

Cross-patient ARI is higher than in step 3 (0.05 to 0.28) but still variable (0.13 to 0.63).
**Authors' anatomical labels as an external coarse level.** The anatomical features (`Assigned_AF`, 14 classes such as IGN, LE_GM, CT, PAN, HBV, MVP) are given for 230 um (SNU21, SNU33) or 190 um (SNU18, SNU25) grid bins in the same coordinate frame as the `x1`/`y1` columns of the authors' per-cell table; each cell takes the label of the bin containing its bounding-box center (95% to 100% of cells per section are covered). Agreement with the consensus niches:
| k | all patients ARI | NMI | per-patient ARI (SNU18 / SNU21 / SNU25 / SNU33) |
|---|---|---|---|
| 3 | 0.057 | 0.117 | -0.01 / 0.05 / 0.06 / 0.08 |
| 4 | 0.074 | 0.135 | 0.02 / 0.05 / 0.07 / 0.13 |
| 5 | 0.090 | 0.160 | 0.05 / 0.05 / 0.08 / 0.17 |

The consensus composition niches and the anatomical labels are close to independent (ARI below 0.1 overall, up to 0.17 for SNU33 at k = 5): the anatomical labels describe histology-defined regions, while composition niches describe the local cell mixture, so the anatomical level is not a proxy for the composition niches. Row-normalized cross-tabulation at k = 4: `figures/consensus_niches_vs_anatomical.png`.

## 3. Floor baselines on SNU21 (spatial-block holdout, 5 repeats)
SNU21 (EGFR-4): 0 myeloid and microglia cells. Each repeat tiles the section into a 5 x 5 grid and holds out whole randomly chosen tiles until at least 20% of cells are held out (mean 7,252 held-out cells, 27,069 training cells, 5.6 tiles; 20.5% to 23.1%); the 5 repeats use different tile sets. All methods use expression only (348 genes, log-normalized): PCA (30 components) fitted on training cells, held-out cells aligned to training with Harmony. The oracle is the true composition and niche computed from coordinates.
- (a) **permuted**: each held-out cell receives the composition, niche and location of a randomly chosen training cell.
- (b) **cell-type-only**: mean composition, most common niche and mean location of the cell's subtype among training cells.
- (c) **nearest centroid** after Harmony: niche of the nearest training niche centroid, composition = that niche's mean composition (k = 5 niches), location = mean location of the 10 nearest training cells in Harmony space.
- (d) **kNN regression** (extra, not in the spec): composition and niche from the 15 nearest training cells in Harmony space; shares the location with (c). Added because (c) can only output a handful of distinct compositions.
Metrics: *neighbor hit rate* = fraction of a held-out cell's true 10 spatial nearest neighbors (among held-out cells) that are among its 10 nearest held-out cells in predicted-location space; *cosine* and *R²* between predicted and true composition vectors (R² pooled over types and cells, relative to the held-out mean composition). Mean ± sd over 5 repeats; default mode = exclude.

### Primary (continuous) metrics
| method | neighbor hit rate | cosine (Delaunay-50) | R² (Delaunay-50) | cosine (radius-50) | R² (radius-50) | cosine (kNN-10) | R² (kNN-10) |
|---|---|---|---|---|---|---|---|
| oracle (true composition / niche) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| (a) permuted assignment | 0.001 ± 0.000 | 0.554 ± 0.020 | -1.097 ± 0.254 | 0.659 ± 0.025 | -1.251 ± 0.646 | 0.600 ± 0.021 | -1.148 ± 0.355 |
| (b) cell-type-only | 0.002 ± 0.001 | 0.754 ± 0.036 | -0.003 ± 0.054 | 0.821 ± 0.042 | -0.034 ± 0.093 | 0.786 ± 0.039 | -0.012 ± 0.066 |
| (c) nearest centroid after Harmony | 0.009 ± 0.002 | 0.770 ± 0.009 | 0.039 ± 0.162 | 0.839 ± 0.011 | 0.029 ± 0.283 | 0.803 ± 0.010 | 0.039 ± 0.208 |
| (d) extra: kNN regression in Harmony space | 0.009 ± 0.002 | 0.825 ± 0.015 | 0.270 ± 0.062 | 0.880 ± 0.019 | 0.293 ± 0.107 | 0.854 ± 0.015 | 0.298 ± 0.081 |
| chance hit rate | 0.0014 ± 0.0001 | | | | | | |

### Secondary: consensus niche accuracy and macro-F1
| method | accuracy k=3 | accuracy k=4 | accuracy k=5 | macro-F1 k=3 | macro-F1 k=4 | macro-F1 k=5 |
|---|---|---|---|---|---|---|
| oracle (true composition / niche) | 1 | 1 | 1 | 1 | 1 | 1 |
| (a) permuted assignment | 0.473 ± 0.037 | 0.429 ± 0.042 | 0.298 ± 0.025 | 0.323 ± 0.005 | 0.237 ± 0.006 | 0.186 ± 0.006 |
| (b) cell-type-only | 0.658 ± 0.117 | 0.626 ± 0.124 | 0.489 ± 0.117 | 0.357 ± 0.101 | 0.274 ± 0.087 | 0.240 ± 0.074 |
| (c) nearest centroid after Harmony | 0.671 ± 0.039 | 0.629 ± 0.032 | 0.565 ± 0.048 | 0.580 ± 0.069 | 0.490 ± 0.064 | 0.498 ± 0.101 |
| (d) extra: kNN regression in Harmony space | 0.720 ± 0.072 | 0.692 ± 0.076 | 0.595 ± 0.045 | 0.561 ± 0.043 | 0.473 ± 0.061 | 0.478 ± 0.073 |

### Reading the results
- Expression alone carries real but limited information about the neighborhood. The best method, kNN regression in Harmony space, explains about 27% of the variance of the composition (R² 0.270 ± 0.062), whereas knowing only the cell subtype explains none (R² -0.003 ± 0.054) and nearest centroid almost none (0.039 ± 0.162, high variance). The permuted floor is strongly negative (R² about -1.1).
- Cosine is inflated for every method, including permuted (0.55), because compositions are non-negative and dominated by the myeloid dimension; R² is the more informative continuous metric.
- Neighbor hit rate is near chance for every method: 0.0091 ± 0.0023 for Harmony-based locations against a chance level of 0.0014 ± 0.0001, i.e. about 6 times chance but under 1% of true neighbors. Held-out cells are mapped into the training area, so this metric only tests whether cells that are close in the tissue stay close after mapping; with about 7,000 held-out cells and exact 10-neighbor identity as the criterion it is a hard, low-ceiling metric, and it is the metric on which an optimal-transport mapping that uses spatial structure can show a gain.
- Secondary niche metrics: accuracy rises with fewer niches (k = 3: 0.66 to 0.72 for the real methods versus 0.47 for permuted), but accuracy is dominated by the largest niche; macro-F1 (0.57 to 0.58 at k = 3 for nearest centroid and kNN regression versus 0.32 for permuted and 0.36 for cell-type-only) separates the methods better.

## Caveats
- The holdout is within one section of one patient; leave-one-patient-out (step 6) is harder. Training cells next to a held-out tile share neighbors with it, so spatial autocorrelation across tile borders is not removed.
- Consensus niche labels were derived on all 7 sections pooled, including the held-out cells (they are a coordinate-derived oracle), while centroids and regressions are fitted on training cells only.
- The kNN-regression baseline is not in the original spec and is reported separately.
- Hit rate depends on how predicted locations are defined; for (b) all cells of a subtype share one location (ties broken by tiny random jitter), so it is at chance by construction.
