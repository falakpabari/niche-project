# Step 5b and step 6: noise ceiling, holdout regimes, positive control, SIMVI target, other patients

Scripts: `src/09_noise_ceiling.py`, `src/07_ot_mapping.py` (extended: `--holdout random`, location error, SIMVI target), `src/13_moscot_crosscheck.py`, `src/10a_export_simvi_input.py`, `src/10b_run_simvi.py`, `src/15_simvi_targets.py`, `src/12_scrna_to_xenium.py`, `run_step5c.sh`, `run_step6.sh`; tables by `src/14_report_5b_6.py`. No config was retuned: every OT number below uses the config chosen on repeat 0 of SNU21 (hierarchical fused GW, alpha 0.1, epsilon 0.1, landmark-side tau 0.1, Euclidean structure) unless stated.

## Summary of findings
1. **The composition target has a ceiling of about 0.43 (R²), so the step 4 and 5 numbers are fractions of that.** On the held-out SNU21 cells the Spearman-Brown reliability of the full-neighborhood composition is 0.411 ± 0.095 (block holdout) and 0.432 ± 0.005 (random holdout), and a low-noise radius-75 composition predicts the Delaunay-50 composition with R² 0.437 ± 0.099 and 0.454 ± 0.004. About 57% of the variance of a cell's observed neighborhood composition is sampling noise from having about six neighbors.
2. **Relative to that ceiling, expression alone recovers about two thirds of the attainable signal under the spatial-block holdout** (kNN regression: R² 0.270 = 66% of the ceiling; fused-GW OT, hierarchical: 0.243 = 61%) and **about 80% under random-cell holdout** (kNN 0.361 = 84%; OT 0.317 = 73%). The best balanced OT config reached 45% and unbalanced transport raised it to 61%.
3. **Fused-GW OT matches but does not exceed kNN regression in either regime.** Its spatial-structure term adds no information: the positive control on random holdout (coordinate recovery) fails (alpha 0.5 is worse than alpha 0.02), and moscot's own solver gives the same plans and the same errors on identical inputs, so this is a property of the data, not of the implementation.
4. **Other patients:** the same config and the same 6,000-landmark setup reach 43% to 61% of each patient's own ceiling (kNN regression 48% to 64%); the matched-scRNA mapping works reasonably for SNU18, less well for SNU21 and SNU25, and fails for SNU33 without any abstention signal.
5. **SIMVI spatial shift as a second target (section 5):** its ceiling is much higher than the composition's (split-half reliability 0.84 for block holdout and 0.85 for random holdout; the Delaunay-50 graph reproduces the kNN-10 latent with R² 0.89 and 0.90). Expression alone predicts it well (kNN regression R² 0.50 = 59% of the ceiling in the block regime, 0.65 = 76% in the random regime), but here the OT mapping with the config chosen on composition is clearly below kNN regression (0.36 = 43% and 0.53 = 62%; a difference of 0.14 and 0.12 in R²).

## 1. Noise ceiling of the composition target (SNU21 held-out cells, 5 repeats per regime)
Two estimates, computed on exactly the held-out myeloid cells of every repeat. (a) *Split-half*: each cell's labeled Delaunay-50 neighbors (about 5.8 on average) are split at random into two disjoint halves (20 random splits); R² uses the held-out mean as its baseline, as in steps 4 and 5. (b) *Cross-graph*: R² of the radius-75 composition (about 52 labeled neighbors) as a predictor of the Delaunay-50 composition.
| regime | raw split-half R² | split-half r | Spearman-Brown reliability (ceiling) | R² of radius-75 composition for the Delaunay-50 composition | reverse | labeled neighbors (Delaunay-50 / radius-75) |
|---|---|---|---|---|---|---|
| block | -0.477 ± 0.140 | 0.262 ± 0.070 | 0.411 ± 0.095 | 0.437 ± 0.099 | -0.318 ± 0.672 | 5.8 / 51.3 |
| random | -0.449 ± 0.009 | 0.275 ± 0.004 | 0.432 ± 0.005 | 0.454 ± 0.004 | -0.105 ± 0.019 | 5.8 / 52.8 |

**Why the raw split-half R² is negative and is not the ceiling.** Each half has only about 3 neighbors, so a half-composition is a very noisy predictor of the other half; for two equally noisy measurements R² is about 2r - 1, which with r = 0.27 is -0.46 (observed -0.45 to -0.48). The usable ceiling is the reliability of the *full* composition, estimated by the Spearman-Brown correction 2r / (1 + r) of the split-half correlation: a predictor that equals the noise-free signal would reach R² equal to that reliability. The two independent estimates agree (0.41 to 0.43 and 0.44 to 0.45). The block-holdout ceiling varies more between repeats (0.24 to 0.47) because the held-out tiles differ in composition.

### Step 4 and 5 results restated as a fraction of the ceiling
Spatial-block holdout, 5 repeats (same splits as steps 4 and 5; fraction = R² divided by the per-repeat Spearman-Brown ceiling; negative or near-zero values mean no signal):
| method | R² (mean ± sd over repeats) | fraction of ceiling (per-repeat mean ± sd) | ratio of means | fraction of cross-graph R² |
|---|---|---|---|---|
| permuted (step 4) | -1.097 ± 0.254 | -302% ± 189% | -267% | -280% |
| cell-type-only (step 4) | -0.003 ± 0.054 | -3% ± 16% | -1% | -3% |
| nearest centroid (step 4) | 0.039 ± 0.162 | -1% ± 56% | 9% | 0% |
| kNN regression, all training cells (step 4) | 0.270 ± 0.062 | 66% ± 3% | 66% | 62% |
| kNN regression, 6,000 landmarks | 0.259 ± 0.060 | 63% ± 4% | 63% | 59% |
| OT hierarchical, alpha 0.1 / epsilon 0.1 / tau 0.1 | 0.243 ± 0.033 | 61% ± 9% | 59% | 57% |
| OT flat, alpha 0.1 / epsilon 0.1 / tau 0.1 | 0.232 ± 0.025 | 59% ± 11% | 57% | 55% |
| OT hierarchical, best balanced config of the specified grid (alpha 0.3, epsilon 0.1, tau 1) | 0.183 ± 0.054 | 45% ± 7% | 45% | 42% |

## 2. Random-cell holdout alongside spatial-block holdout (same held-out counts, 5 repeats)
Random holdout leaves every held-out cell surrounded by training cells, so it is the easy regime; the block holdout is the realistic one. R² uses the Delaunay-50 composition; location error is the median distance between the predicted (transport-weighted mean) location and the true location.
| method | block: R² | block: hit rate | random: R² | random: hit rate | block: median location error (um) | random: median location error (um) |
|---|---|---|---|---|---|---|
| permuted (random landmark) | -1.102 ± 0.229 | 0.0015 ± 0.0001 | -1.002 ± 0.018 | 0.0014 ± 0.0002 | 2910 ± 225 | 2803 ± 12 |
| kNN regression, all training cells | 0.270 ± 0.062 | 0.0098 ± 0.0024 | 0.361 ± 0.005 | 0.0195 ± 0.0007 | 1482 ± 283 | 876 ± 14 |
| kNN regression, 6,000 landmarks | 0.259 ± 0.060 | 0.0093 ± 0.0024 | 0.344 ± 0.006 | 0.0166 ± 0.0007 | 1524 ± 311 | 960 ± 14 |
| OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1) | 0.243 ± 0.033 | 0.0100 ± 0.0024 | 0.317 ± 0.005 | 0.0158 ± 0.0007 | 1743 ± 420 | 1246 ± 10 |
| OT flat (alpha 0.1, epsilon 0.1, tau 0.1) | 0.232 ± 0.025 | 0.0098 ± 0.0026 | 0.305 ± 0.005 | 0.0153 ± 0.0005 | 1763 ± 446 | 1296 ± 11 |

Fraction of the ceiling under random holdout:
| method | R² (mean ± sd over repeats) | fraction of ceiling (per-repeat mean ± sd) | ratio of means | fraction of cross-graph R² |
|---|---|---|---|---|
| permuted (random assignment of landmarks) | -1.002 ± 0.018 | -232% ± 7% | -232% | -221% |
| kNN regression, all training cells | 0.361 ± 0.005 | 84% ± 2% | 84% | 80% |
| kNN regression, 6,000 landmarks | 0.344 ± 0.006 | 80% ± 2% | 80% | 76% |
| OT hierarchical, alpha 0.1 / epsilon 0.1 / tau 0.1 | 0.317 ± 0.005 | 73% ± 2% | 73% | 70% |
| OT flat, alpha 0.1 / epsilon 0.1 / tau 0.1 | 0.305 ± 0.005 | 71% ± 2% | 71% | 67% |

Reading: every method improves in the random regime (kNN regression R² 0.27 to 0.36, OT 0.24 to 0.32), and the ordering is the same in both: kNN regression is at or above OT. Hit rate and location error are better for kNN regression than for OT in the random regime (hit 0.0195 against 0.0158; location error 876 against 1,246 um); in the block regime OT's hit rate is marginally higher (0.0100 against 0.0093, within the spread).

## 3. Positive control for the structure term (random holdout, coordinate recovery)
If the Gromov-Wasserstein term carried spatial information, a larger alpha should recover coordinates better on random holdout (held-out cells lie among training cells). Median location error of the transport-weighted location, 5 repeats, balanced alpha in {0.02, 0.1, 0.5}, tau 0.1 on the landmark side, at the best-config epsilon (0.1) and at 0.01 (added as a sharper-plan control); chance level (random landmark) is 2,803 um and kNN regression gets 876 um:
| method | epsilon | alpha | median location error, barycentre (um) | median location error, argmax landmark (um) | R² | hit rate |
|---|---|---|---|---|---|---|
| flat | 0.01 | 0.02 | 982 ± 21 | 1106 ± 21 | 0.072 | 0.0150 |
| flat | 0.01 | 0.1 | 966 ± 13 | 1092 ± 16 | 0.091 | 0.0152 |
| flat | 0.01 | 0.5 | 1327 ± 20 | 1407 ± 29 | 0.162 | 0.0135 |
| flat | 0.1 | 0.02 | 1269 ± 14 | 1097 ± 19 | 0.313 | 0.0157 |
| flat | 0.1 | 0.1 | 1296 ± 11 | 1093 ± 14 | 0.305 | 0.0153 |
| flat | 0.1 | 0.5 | 1475 ± 10 | 1153 ± 4 | 0.245 | 0.0126 |
| hier | 0.01 | 0.02 | 1013 ± 23 | 1127 ± 23 | 0.017 | 0.0147 |
| hier | 0.01 | 0.1 | 1000 ± 27 | 1117 ± 22 | 0.034 | 0.0150 |
| hier | 0.01 | 0.5 | 1360 ± 18 | 1428 ± 14 | 0.116 | 0.0129 |
| hier | 0.1 | 0.02 | 1219 ± 12 | 1117 ± 22 | 0.322 | 0.0161 |
| hier | 0.1 | 0.1 | 1246 ± 10 | 1116 ± 19 | 0.317 | 0.0158 |
| hier | 0.1 | 0.5 | 1420 ± 7 | 1220 ± 14 | 0.269 | 0.0134 |

**The control fails.** At both epsilons alpha 0.5 has a larger error than alpha 0.02 (epsilon 0.01: 1,327 to 1,360 um against 982 to 1,013 um; epsilon 0.1: 1,420 to 1,475 um against 1,219 to 1,269 um), and R² falls with alpha at epsilon 0.1 (0.313 to 0.245 for flat). The condition for running a solver cross-check (a failed control) was therefore met, and the cross-check was run.

**Cross-check against moscot's own solver** (`MappingProblem`, spatial coordinates standardized, squared-Euclidean costs; OTT-JAX side set to the same conventions; 1,200 held-out and 2,400 landmark cells from random-holdout repeat 0, balanced):
| alpha | epsilon | plan correlation | mean row TV distance | location error OTT-JAX (um) | location error moscot (um) | plan entropy OTT / moscot |
|---|---|---|---|---|---|---|
| 0.02 | 0.01 | 0.785 | 0.292 | 1069 | 1036 | 0.79 / 0.84 |
| 0.02 | 0.1 | 0.986 | 0.051 | 1036 | 1022 | 0.99 / 0.99 |
| 0.5 | 0.01 | 0.836 | 0.282 | 1040 | 1054 | 1.52 / 1.52 |
| 0.5 | 0.1 | 0.927 | 0.130 | 1170 | 1217 | 5.60 / 5.59 |

Both implementations give the same plans (correlation 0.93 to 0.99 at epsilon 0.1; 0.79 to 0.84 at epsilon 0.01, where sharp non-convex plans are sensitive to numerical details), the same entropies, and the same coordinate-recovery errors; moscot itself also shows no benefit from alpha 0.5 over alpha 0.02. The failed positive control therefore reflects the data: the expression geometry of myeloid cells does not mirror their spatial geometry well enough for Gromov-Wasserstein to use it (kNN in expression space recovers location to about 0.9 mm and the structure term does not improve that).

## 4. Step 6 (no retuning): other patients and matched scRNA
**4a. Steps 4 and 5 on the other three patients** (largest section per patient: SNU18 = S6, SNU25 = S34, SNU33 = s1-3; spatial-block holdout, 5 repeats, same config, landmark setup and hit-rate definition; ceiling = Spearman-Brown reliability on that patient's held-out cells; kNN here is kNN regression on the 6,000 landmarks):
| patient (section) | myeloid cells | ceiling (Spearman-Brown, block) | kNN regression R² | OT hier R² | OT hier fraction of ceiling | kNN fraction of ceiling | kNN hit rate | OT hier hit rate | nearest centroid R² | cell-type-only R² |
|---|---|---|---|---|---|---|---|---|---|---|
| SNU21 (SNU21) | 34,321 | 0.411 ± 0.095 | 0.259 ± 0.060 | 0.243 ± 0.033 | 61% | 63% | 0.0093 ± 0.0024 | 0.0100 ± 0.0024 | 0.039 ± 0.162 | -0.003 ± 0.054 |
| SNU18 (S6) | 23,454 | 0.425 ± 0.049 | 0.271 ± 0.034 | 0.256 ± 0.027 | 60% | 64% | 0.0091 ± 0.0007 | 0.0134 ± 0.0016 | 0.073 ± 0.082 | 0.086 ± 0.032 |
| SNU25 (S34) | 44,502 | 0.292 ± 0.025 | 0.143 ± 0.032 | 0.128 ± 0.040 | 43% | 48% | 0.0029 ± 0.0006 | 0.0035 ± 0.0008 | -0.045 ± 0.048 | -0.008 ± 0.032 |
| SNU33 (SNU33) | 20,407 | 0.601 ± 0.023 | 0.312 ± 0.097 | 0.275 ± 0.078 | 46% | 52% | 0.0088 ± 0.0037 | 0.0097 ± 0.0041 | 0.125 ± 0.059 | 0.015 ± 0.110 |

The ceiling differs a lot between patients (0.29 for SNU25 S34 to 0.60 for SNU33), driven by neighborhood size and composition heterogeneity, so raw R² values are not comparable across patients but fractions are. OT reaches 43% to 61% of the ceiling and kNN regression 48% to 64%; OT is below kNN regression in R² in all four patients (by 0.015 to 0.037) and above it in hit rate in all four (clearly on S6: 0.0134 against 0.0091; marginally elsewhere, e.g. S34 0.0035 against 0.0029, all within the spread between repeats). The nearest-centroid and cell-type-only floors are at or below 0.13 in every patient (nearest centroid 0.125 on SNU33, cell-type-only 0.086 on S6) and about zero or negative on SNU21 and S34.

**4b. Matched scRNA myeloid cells mapped onto the same patient's Xenium myeloid cells** (all myeloid cells as landmarks; scRNA values converted from the served log2 CPM, renormalized over the 347 shared panel genes, aligned with Harmony; same config). There is no ground truth per scRNA cell, so the comparison is of distributions: mean predicted niche shares of the scRNA cells against the true niche shares of the Xenium cells (consensus niches), with a reference run that maps held-out Xenium cells (spatial-block repeat 0) the same way. Total variation (TV) of 0 means identical shares. Abstention counts use the entropy of each cell's predicted niche distribution (maximum 1.39 nats for k = 4 and 1.61 for k = 5, so the 1.5-nat threshold can only trigger at k = 5):
| patient | scRNA myeloid cells | k | true Xenium niche shares | scRNA predicted shares | TV scRNA vs true | TV held-out Xenium vs true | mean niche entropy scRNA / held-out | abstain scRNA at 0.5 / 1.0 / 1.5 nats | abstain held-out Xenium at 0.5 / 1.0 / 1.5 nats |
|---|---|---|---|---|---|---|---|---|---|
| SNU21 | 1,287 | 4 | 0.62 / 0.15 / 0.13 / 0.10 | 0.82 / 0.03 / 0.08 / 0.06 | 0.20 | 0.10 | 0.44 / 0.47 | 38% / 8% / 0% | 50% / 7% / 0% |
| SNU21 | 1,287 | 5 | 0.03 / 0.46 / 0.11 / 0.25 / 0.15 | 0.02 / 0.60 / 0.08 / 0.27 / 0.04 | 0.16 | 0.11 | 0.88 / 0.84 | 97% / 33% / 0% | 92% / 30% / 0% |
| SNU18 | 4,657 | 4 | 0.33 / 0.11 / 0.46 / 0.10 | 0.34 / 0.10 / 0.41 / 0.14 | 0.05 | 0.15 | 1.10 / 0.81 | 100% / 69% / 0% | 97% / 25% / 0% |
| SNU18 | 4,657 | 5 | 0.06 / 0.26 / 0.42 / 0.16 / 0.11 | 0.14 / 0.30 / 0.39 / 0.07 / 0.10 | 0.12 | 0.15 | 1.24 / 0.96 | 100% / 84% / 0% | 99% / 43% / 0% |
| SNU25 | 2,900 | 4 | 0.37 / 0.27 / 0.13 / 0.24 | 0.55 / 0.22 / 0.00 / 0.24 | 0.18 | 0.07 | 0.84 / 1.03 | 90% / 22% / 0% | 94% / 59% / 0% |
| SNU25 | 2,900 | 5 | 0.19 / 0.32 / 0.13 / 0.10 / 0.26 | 0.21 / 0.51 / 0.01 / 0.06 / 0.21 | 0.21 | 0.07 | 1.04 / 1.21 | 100% / 65% / 0% | 99% / 82% / 6% |
| SNU33 | 10,795 | 4 | 0.38 / 0.09 / 0.13 / 0.40 | 0.92 / 0.00 / 0.01 / 0.07 | 0.54 | 0.21 | 0.17 / 0.52 | 15% / 1% / 0% | 55% / 11% / 0% |
| SNU33 | 10,795 | 5 | 0.28 / 0.24 / 0.12 / 0.26 / 0.09 | 0.05 / 0.76 / 0.01 / 0.19 / 0.00 | 0.51 | 0.17 | 0.59 / 0.76 | 40% / 11% / 0% | 80% / 26% / 0% |

- **SNU18 maps best**: predicted shares are close to the true ones (TV 0.05, better than the held-out Xenium reference 0.15), and the model is more uncertain on scRNA cells (mean entropy 1.10 against 0.81; 69% abstain at 1.0 nats against 25%).
- **SNU21 and SNU25** show a bias toward the dominant niche (TV 0.20 and 0.18 against reference 0.10 and 0.07), but the uncertainty on scRNA cells is not higher than for held-out Xenium cells.
- **SNU33 fails and the uncertainty does not warn**: 92% of the scRNA cells go to one niche (true share 38%), TV 0.54 against 0.21 for the Xenium reference, and the mean niche entropy is lower for scRNA than for held-out Xenium (0.17 against 0.52; only 1% abstain at 1.0 nats against 11%). The scRNA microglia (Mg_1_1, 4,119 cells) are mapped to niche 0 (99%), whereas 72% of the Xenium Mg_1_1 cells are in niche 3 (`results/step6_scrna_SNU33_by_subtype.csv`). A platform shift of this kind makes the mapping confidently wrong, so transport-plan entropy alone is not a calibrated abstention signal across platforms; this is relevant to Aim 2.

## 5. SIMVI spatial shift as a target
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


## Not done / caveats
- SIMVI was trained for 50 epochs (15 warm-up) on CPU because of runtime, on all 95,210 annotated SNU21 cells but only the 63 myeloid and microglia marker genes (the 285 genes assigned to other cell types in the authors' panel table are excluded as neighbor-type spillover genes); the other cells therefore contribute only through these 63 genes.
- Ceilings are estimates: the Spearman-Brown correction assumes the two halves are parallel measurements, and the block-holdout ceiling has a large spread (repeat 3, whose held-out tiles are unusual, gives 0.24).
- "Largest section per patient" is a choice; SNU25 has four sections and the other three were not run. Step 6 mapped onto landmarks drawn from the same section the scRNA patient matches, and scRNA values were converted back from the UCSC normalization, which is an approximation of the original counts.
- Everything is within one section per patient; no cross-patient transfer was tested.
