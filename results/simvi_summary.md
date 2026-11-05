SIMVI (Dong et al. 2025; `simvi` 0.1.2 in its own environment) was trained on all 95,210 annotated SNU21 cells with the 63 myeloid and microglia marker genes (the 285 genes assigned to other cell types in the authors' panel table are excluded as neighbor-type spillover genes), 20 intrinsic and 20 spatial-induced dimensions, kNN-10 neighbor graph, 50 epochs (15 warm-up epochs; 8,603 s on CPU; the tutorial uses 100). The spatial-induced latent `s` (20 dimensions, posterior mean) is the "SIMVI spatial shift" target; the OT mapping and kNN regression predict it for held-out cells by transport-row-weighted (or neighbor-averaged) landmark latents, and R² is pooled over the 20 dimensions with the held-out mean as baseline, exactly as for the composition.

**Ceiling of the target** (same held-out cells and repeats as the composition ceiling): (a) *split-half*: `s` recomputed by the trained model on two disjoint random halves of every cell's 10 neighbors (5 + 5) and compared; (b) *cross-graph*: `s` computed on the Delaunay-50 graph as a predictor of `s` from the kNN-10 graph. The intrinsic latent `z` gives identical values on every graph (R² 1.000 in both comparisons), as it must, since SIMVI's intrinsic encoder uses only the cell's own expression; this is a check of the setup.
| regime | raw split-half R² | split-half r | Spearman-Brown reliability (ceiling) | R² of the Delaunay-50-graph latent for the kNN-10-graph latent |
|---|---|---|---|---|
| block | 0.435 ± 0.102 | 0.718 ± 0.051 | 0.835 ± 0.035 | 0.888 ± 0.012 |
| random | 0.486 ± 0.006 | 0.743 ± 0.003 | 0.852 ± 0.002 | 0.900 ± 0.003 |

**Prediction from expression alone** (best OT config, no retuning; 5 repeats per regime):
| regime | method | R² of the SIMVI spatial shift | fraction of the split-half ceiling | fraction of the cross-graph R² |
|---|---|---|---|---|
| block | permuted (random landmark) | -1.259 ± 0.366 | -153% ± 52% | -142% |
| block | kNN regression, all training cells | 0.497 ± 0.049 | 59% ± 4% | 56% |
| block | kNN regression, 6,000 landmarks | 0.471 ± 0.045 | 56% ± 4% | 53% |
| block | OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1) | 0.361 ± 0.048 | 43% ± 6% | 41% |
| block | OT flat (alpha 0.1, epsilon 0.1, tau 0.1) | 0.336 ± 0.049 | 40% ± 6% | 38% |
| random | permuted (random landmark) | -0.998 ± 0.029 | -117% ± 4% | -111% |
| random | kNN regression, all training cells | 0.649 ± 0.003 | 76% ± 0% | 72% |
| random | kNN regression, 6,000 landmarks | 0.623 ± 0.003 | 73% ± 0% | 69% |
| random | OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1) | 0.528 ± 0.002 | 62% ± 0% | 59% |
| random | OT flat (alpha 0.1, epsilon 0.1, tau 0.1) | 0.500 ± 0.003 | 59% ± 0% | 56% |
