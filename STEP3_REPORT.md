# Step 3: neighbor composition and niches

Run: `bash run_all.sh` (scripts `src/03_composition_niches.py`, `src/04_alt_niches.py`; config block `niches`, hash `72afaae2`). Myeloid cells = the authors' `major` in {myeloid, microglia}: 163,931 cells across 7 sections / 4 patients. Neighbor composition uses the authors' `major` type of all neighbors (11 classes incl. myeloid and microglia themselves, plus `unlabeled`), under each of the 14 graph settings. Niches: Leiden on the composition vectors, pooled over all sections, at resolution 0.3, 0.5, 0.8 and 1.0; the resolution with the best silhouette (20,000-cell sample) is kept for each setting.

Method note: Delaunay neighborhoods have about 6 neighbors, so composition vectors repeat exactly. A kNN graph on thousands of identical rows fragments into duplicate groups (a first test gave 458 niches). Leiden therefore runs on the unique composition vectors and labels are mapped back to cells. Cells with no neighbors have no composition and are dropped from that setting (247 at radius-based and Delaunay-50 graphs, 0 for kNN).

## Niches at the default graph (delaunay_50)
Best silhouette picks resolution 0.3 with **5 niches** (silhouette 0.080). Composition heatmap: `figures/niche_composition_heatmap.png`; niches plotted on each slide: `figures/niches_<section>.png`.
- niche 2 (92,132 cells, 56%): about 45% myeloid and 14% neoplastic neighbors, tumor-dominated.
- niche 3 (36,339): microglia 26% and oligodendrocyte 24%.
- niche 1 (17,739): myeloid 33% and pericyte 27%, perivascular.
- niche 4 (15,028): neurons 33%, oligodendrocyte 15%; on SNU21 this is the right-hand lobe.
- niche 0 (2,446): 44% unlabeled neighbors, tissue edge or holes.

## Resolution and silhouette per setting
| setting | best resolution | niches | silhouette | silhouette at 0.3 / 0.5 / 0.8 / 1.0 (clusters) |
|---|---|---|---|---|
| radius_20 | 0.3 | 9 | 0.187 | 0.19 (9) / 0.11 (13) / 0.15 (19) / 0.17 (24) |
| radius_30 | 0.5 | 14 | 0.074 | 0.05 (8) / 0.07 (14) / 0.07 (24) / 0.05 (28) |
| radius_50 | 0.3 | 12 | 0.127 | 0.13 (12) / 0.10 (17) / 0.04 (25) / 0.06 (31) |
| radius_75 | 0.8 | 31 | 0.088 | 0.06 (14) / 0.07 (24) / 0.09 (31) / 0.07 (39) |
| radius_100 | 0.5 | 28 | 0.089 | 0.09 (24) / 0.09 (28) / 0.08 (46) / 0.09 (55) |
| knn_5 | 0.5 | 16 | 0.212 | 0.20 (12) / 0.21 (16) / 0.21 (18) / 0.19 (20) |
| knn_10 | 0.3 | 13 | 0.180 | 0.18 (13) / 0.16 (20) / 0.17 (23) / 0.17 (25) |
| knn_15 | 0.3 | 9 | 0.161 | 0.16 (9) / 0.15 (15) / 0.10 (21) / 0.11 (24) |
| knn_20 | 0.5 | 12 | 0.141 | 0.14 (11) / 0.14 (12) / 0.10 (19) / 0.08 (23) |
| knn_30 | 0.5 | 15 | 0.116 | 0.10 (9) / 0.12 (15) / 0.08 (23) / 0.08 (29) |
| delaunay_30 | 0.8 | 17 | 0.105 | 0.05 (6) / 0.07 (9) / 0.11 (17) / 0.07 (19) |
| delaunay_50 | 0.3 | 5 | 0.080 | 0.08 (5) / 0.03 (9) / 0.03 (16) / 0.06 (21) |
| delaunay_75 | 0.8 | 16 | 0.103 | 0.05 (6) / 0.04 (9) / 0.10 (16) / 0.02 (19) |
| delaunay_none | 0.5 | 8 | 0.072 | 0.03 (6) / 0.07 (8) / 0.02 (16) / 0.02 (19) |

Silhouettes are low everywhere (0.07 to 0.21 at the chosen resolution): composition space is a continuum, and the niche boundaries are not sharp. The silhouette rule also favors coarse solutions at the default graph (5 niches); the 1.0 resolution gives 21.

## How many myeloid cells have 1, 2, 3, 4+ neighbor types above threshold (all sections pooled)
Types counted exclude `unlabeled`. Per-section counts are in `results/threshold_types_72afaae2.csv`.
| setting | threshold | 0 types | 1 type | 2 types | 3 types | 4+ types | 3+ types (share) | no neighbors (dropped) |
|---|---|---|---|---|---|---|---|---|
| radius_20 | 0.1 | 202 | 36,251 | 51,529 | 37,788 | 19,261 | 34.8% | 18,900 |
| radius_20 | 0.2 | 616 | 47,859 | 64,042 | 26,946 | 5,568 | 19.8% | 18,900 |
| radius_20 | 0.3 | 5,584 | 81,147 | 50,348 | 7,952 | 0 | 4.9% | 18,900 |
| radius_30 | 0.1 | 251 | 10,935 | 42,137 | 58,695 | 50,474 | 66.6% | 1,439 |
| radius_30 | 0.2 | 1,082 | 39,394 | 81,040 | 33,992 | 6,984 | 25.0% | 1,439 |
| radius_30 | 0.3 | 11,725 | 96,941 | 49,340 | 4,486 | 0 | 2.7% | 1,439 |
| radius_50 | 0.1 | 239 | 5,006 | 36,394 | 62,822 | 59,223 | 74.4% | 247 |
| radius_50 | 0.2 | 1,546 | 45,848 | 90,767 | 24,058 | 1,465 | 15.6% | 247 |
| radius_50 | 0.3 | 19,757 | 107,377 | 36,159 | 391 | 0 | 0.2% | 247 |
| radius_75 | 0.1 | 135 | 3,716 | 35,422 | 64,317 | 60,280 | 76.0% | 61 |
| radius_75 | 0.2 | 2,054 | 53,085 | 90,601 | 17,710 | 420 | 11.1% | 61 |
| radius_75 | 0.3 | 25,776 | 108,877 | 29,164 | 53 | 0 | 0.0% | 61 |
| radius_100 | 0.1 | 101 | 3,364 | 35,295 | 64,214 | 60,934 | 76.3% | 23 |
| radius_100 | 0.2 | 2,576 | 56,776 | 89,195 | 15,087 | 274 | 9.4% | 23 |
| radius_100 | 0.3 | 28,596 | 108,974 | 26,316 | 22 | 0 | 0.0% | 23 |
| knn_5 | 0.1 | 83 | 8,477 | 47,620 | 68,166 | 39,585 | 65.7% | 0 |
| knn_5 | 0.2 | 83 | 8,477 | 47,620 | 68,166 | 39,585 | 65.7% | 0 |
| knn_5 | 0.3 | 6,981 | 104,589 | 52,361 | 0 | 0 | 0.0% | 0 |
| knn_10 | 0.1 | 10 | 1,712 | 14,238 | 41,197 | 106,774 | 90.3% | 0 |
| knn_10 | 0.2 | 298 | 18,677 | 77,052 | 58,141 | 9,763 | 41.4% | 0 |
| knn_10 | 0.3 | 4,494 | 82,275 | 72,782 | 4,380 | 0 | 2.7% | 0 |
| knn_15 | 0.1 | 103 | 5,147 | 38,753 | 66,799 | 53,129 | 73.2% | 0 |
| knn_15 | 0.2 | 503 | 26,433 | 87,835 | 45,042 | 4,118 | 30.0% | 0 |
| knn_15 | 0.3 | 18,406 | 109,494 | 35,884 | 147 | 0 | 0.1% | 0 |
| knn_20 | 0.1 | 31 | 2,319 | 20,731 | 52,080 | 88,770 | 85.9% | 0 |
| knn_20 | 0.2 | 701 | 32,299 | 91,427 | 37,111 | 2,393 | 24.1% | 0 |
| knn_20 | 0.3 | 13,208 | 102,045 | 47,935 | 743 | 0 | 0.5% | 0 |
| knn_30 | 0.1 | 53 | 2,509 | 24,383 | 56,103 | 80,883 | 83.6% | 0 |
| knn_30 | 0.2 | 1,076 | 40,048 | 93,084 | 28,480 | 1,243 | 18.1% | 0 |
| knn_30 | 0.3 | 18,158 | 106,238 | 39,234 | 301 | 0 | 0.2% | 0 |
| delaunay_30 | 0.1 | 253 | 12,303 | 47,037 | 62,470 | 40,429 | 62.8% | 1,439 |
| delaunay_30 | 0.2 | 830 | 37,824 | 69,517 | 39,522 | 14,799 | 33.1% | 1,439 |
| delaunay_30 | 0.3 | 9,328 | 92,708 | 54,551 | 5,905 | 0 | 3.6% | 1,439 |
| delaunay_50 | 0.1 | 215 | 6,602 | 37,008 | 63,188 | 56,671 | 73.1% | 247 |
| delaunay_50 | 0.2 | 1,101 | 43,666 | 72,805 | 32,642 | 13,470 | 28.1% | 247 |
| delaunay_50 | 0.3 | 11,055 | 97,586 | 52,790 | 2,253 | 0 | 1.4% | 247 |
| delaunay_75 | 0.1 | 119 | 6,081 | 36,296 | 62,604 | 58,770 | 74.0% | 61 |
| delaunay_75 | 0.2 | 1,046 | 44,720 | 74,130 | 31,556 | 12,418 | 26.8% | 61 |
| delaunay_75 | 0.3 | 11,499 | 97,855 | 52,538 | 1,978 | 0 | 1.2% | 61 |
| delaunay_none | 0.1 | 49 | 5,715 | 36,095 | 62,706 | 59,366 | 74.5% | 0 |
| delaunay_none | 0.2 | 1,120 | 44,977 | 74,267 | 31,315 | 12,252 | 26.6% | 0 |
| delaunay_none | 0.3 | 11,769 | 97,886 | 52,347 | 1,929 | 0 | 1.2% | 0 |

At the default graph the share of cells with 3 or more neighbor types is 73% at threshold 0.1, 28% at 0.2 and 1.4% at 0.3. Whether a cell is a "combination case" is decided mainly by the threshold (and, at 0.1, by the graph: kNN 10 gives 90%).

## Niche stability across graph settings (ARI, pooled niche labels)
Each setting uses its own best-silhouette resolution, so the number of niches differs between settings, which lowers ARI by itself; a fixed-resolution comparison was not run.
| setting | ARI vs delaunay_50 | niches | ARI vs radius_50 |
|---|---|---|---|
| radius_20 | 0.08 | 9 | 0.13 |
| radius_30 | 0.10 | 14 | 0.22 |
| radius_50 | 0.14 | 12 | 1.00 |
| radius_75 | 0.05 | 31 | 0.22 |
| radius_100 | 0.05 | 28 | 0.20 |
| knn_5 | 0.16 | 16 | 0.15 |
| knn_10 | 0.11 | 13 | 0.21 |
| knn_15 | 0.11 | 9 | 0.29 |
| knn_20 | 0.10 | 12 | 0.28 |
| knn_30 | 0.07 | 15 | 0.26 |
| delaunay_30 | 0.14 | 17 | 0.17 |
| delaunay_50 | 1.00 | 5 | 0.14 |
| delaunay_75 | 0.23 | 16 | 0.17 |
| delaunay_none | 0.31 | 8 | 0.17 |

No setting reproduces the Delaunay-50 niches well (best ARI 0.31), and radius-50 agrees with it at only 0.14. Niche labels depend strongly on graph choice.

## Niche stability across patients (default graph)
Fit niches on one patient (Leiden at resolution 0.3), assign the other patients' cells to the nearest centroid, and compare with that patient's independent clustering (ARI):
| fit on \ assigned to | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| SNU18 |  | 0.20 | 0.05 | 0.23 |
| SNU21 | 0.20 |  | 0.11 | 0.28 |
| SNU25 | 0.07 | 0.15 |  | 0.27 |
| SNU33 | 0.25 | 0.09 | 0.12 |  |

Off-diagonal ARI ranges 0.05 to 0.28 (median 0.18), so niches defined on one patient transfer poorly to another.

## Alternative niche definitions (default settings) vs composition niches, myeloid cells, per section
BANKSY: lambda 0.8, 15 neighbors, scaled-Gaussian weights, PCA 20, Leiden resolution 0.7. CellCharter: PCA 20, Delaunay graph with long links removed, 3 aggregation layers (mean), Gaussian mixture with k = 5 (the number of composition niches). Both on log-normalized expression, per section.
| section | BANKSY ARI | BANKSY niches | CellCharter ARI | CellCharter niches |
|---|---|---|---|---|
| S1 | 0.27 | 15 | 0.33 | 5 |
| S2 | 0.13 | 12 | 0.24 | 5 |
| S5 | 0.20 | 15 | 0.24 | 5 |
| S6 | 0.12 | 15 | 0.16 | 5 |
| SNU21 | 0.06 | 21 | 0.15 | 5 |
| S34 | 0.06 | 13 | 0.08 | 5 |
| SNU33 | 0.30 | 16 | 0.23 | 5 |

Median ARI: BANKSY 0.13, CellCharter 0.23. The three definitions agree only weakly (ARI mostly 0.05 to 0.33).

## Result: neighborhood composition is a continuum, not a set of discrete niches
Across 14 graph settings and four resolutions, the best silhouette of any composition clustering of 163,931 myeloid and microglia cells is only 0.21 (the default Delaunay-50 graph: 0.08 for 5 niches; all 56 setting-resolution runs lie between 0.02 and 0.21), which indicates overlapping rather than separated clusters. The discrete labels are also not reproducible: against the Delaunay-50 niches, every other graph setting gives ARI of at most 0.31 (delaunay_none; radius-50 gives 0.14), and niches fit on one patient and assigned to another by nearest centroid agree with that patient's own clustering at ARI 0.05 to 0.28. The count of cells with several neighbor types is a function of the presence threshold rather than of the tissue:

| graph | threshold | 1 type | 2 types | 3 types | 4+ types | 3+ types |
|---|---|---|---|---|---|---|
| delaunay_50 | 0.1 | 6,602 | 37,008 | 63,188 | 56,671 | 73.1% |
| delaunay_50 | 0.2 | 43,666 | 72,805 | 32,642 | 13,470 | 28.1% |
| delaunay_50 | 0.3 | 97,586 | 52,790 | 2,253 | 0 | 1.4% |
| radius_50 | 0.1 | 5,006 | 36,394 | 62,822 | 59,223 | 74.4% |
| radius_50 | 0.2 | 45,848 | 90,767 | 24,058 | 1,465 | 15.6% |
| radius_50 | 0.3 | 107,377 | 36,159 | 391 | 0 | 0.2% |
| knn_10 | 0.1 | 1,712 | 14,238 | 41,197 | 106,774 | 90.3% |
| knn_10 | 0.2 | 18,677 | 77,052 | 58,141 | 9,763 | 41.4% |
| knn_10 | 0.3 | 82,275 | 72,782 | 4,380 | 0 | 2.7% |

At the default graph, 73% of cells have three or more neighbor types above a 0.1 fraction, 28% at 0.2 and 1.4% at 0.3. A cell's neighborhood composition is therefore treated as a continuous vector and predictions are evaluated with continuous metrics (cosine and R-squared against the true composition, neighbor hit rate); discrete niche labels are reported only as a secondary, coarse, consensus-based outcome.

## Takeaways for the project
1. Composition niches are interpretable and spatially coherent, but they are one of several weakly agreeing definitions; any claim about "the niche" needs the graph and definition stated, and the OT mapping accuracy should be reported for more than one definition.
2. Niche labels are not portable across patients (ARI 0.05 to 0.28), which matters for leave-one-patient-out evaluation: niche accuracy against a pooled label space will be limited by label instability, not only by the mapping.
3. Continuous targets (SIMVI shift, LYNX pseudotime) do not need a discrete niche label, so they may be less sensitive to this instability; that is a hypothesis to test in steps 4 and 5, not a result.
