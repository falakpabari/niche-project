# Step 7 report: MLP encoder, uncertainty, SNU33 diagnosis, held-out sections, LYNX with H&E

CPU VM only (`falak-pabari-cll-cpu`); `falak-pabari-cll-a` untouched. All SNU21 targets use the 100-epoch SIMVI run (`simvi_latents_e100.npz`, 19,116 s on CPU). Five repeats throughout, same holdouts as steps 4 to 5b. Scripts: `src/21_mlp_encoder.py`, `18_conformal_outlier.py`, `19_diagnose_scrna.py`, `20_heldout_sections.py`, `25_xenium_patient_shift.py`, `22_ceiling_figure.py e100`, `23a` to `23c` (LYNX).

## 1. Ceilings (100-epoch SIMVI)
| target | block | random |
|---|---|---|
| composition (Delaunay-50) | 0.41 | 0.43 |
| SIMVI spatial shift `s` (e100) | **0.80** (0.799) | **0.82** (0.823) |

The 50-epoch ceilings were 0.835 / 0.852; earlier text quoting "0.84" refers to the 50-epoch run. All fractions below use the e100 values.

## 2. Methods against the ceiling (R² on held-out SNU21 myeloid cells; fraction of ceiling in brackets; block / random)
| method | composition | SIMVI shift |
|---|---|---|
| cell type only | 0.00 | n/a |
| kNN regression (PCA space, landmarks pipeline) | 0.27 (66%) / 0.36 (84%) | 0.48 (60%) / 0.63 (77%) |
| OT, hierarchical, unbalanced (alpha 0.1, eps 0.1) | 0.24 (59%) / 0.32 (73%) | 0.35 (44%) / 0.52 (63%) |
| MLP encoder, 347 genes | 0.34 (83%) / 0.39 (90%) | 0.67 (83%) / 0.72 (88%) |
| MLP + MMD, 347 genes | 0.34 / 0.39 | 0.65 / 0.71 |
| MLP encoder, 63 SIMVI genes | 0.17 (42%) / 0.24 (55%) | 0.67 / 0.72 |
| MLP + MMD, 63 genes | 0.17 / 0.24 | 0.66 / 0.72 |

- OT is below kNN regression on both targets and both regimes; earlier text saying OT "matches" kNN (about 61% of ceiling) overstated it for the final configuration (59% vs 66% block).
- Domain-adversarial (DANN) variant: shift 0.66 / 0.70, composition 0.33 / 0.37; it did not reduce the hidden-space platform AUC (0.9998), so MMD is the variant reported.
- MMD lowers the Xenium-vs-scRNA probe AUC in hidden space (0.999 to 0.86 block, 0.73 random) and costs at most 0.01 R². It does not improve held-out Xenium accuracy (expected: it is aimed at the scRNA side).
- The 63-gene input changes nothing for the shift but removes about half of the composition signal: composition is largely predicted from neighbor-type marker transcripts (spillover). This is also why the SIMVI shift is the primary target. Caveat: the 63 input genes are the genes SIMVI was trained on, so shift recovery is partly a tautology.
- The encoder's internal kNN variant (`21_mlp_encoder.py`, PCA-30, k = 15) scores 0.53 / 0.63 on the shift, vs 0.48 / 0.63 for the pipeline kNN; the figure uses the pipeline kNN.
- Runtime per fit: kNN under 1 s; MLP 11 to 56 s (early stopped, 10 to 26 epochs); OT 50 to 70 s per solve; SIMVI 19,116 s.
- SIMVI exists for SNU21 only: cross-patient and cross-section transfer of the shift target is untested. Figure: `figures/ceiling_validation.pdf`.

## 3. Conformal coverage per patient (encoder trained on three patients, calibrated on 15,000 held-in cells, coverage on the fourth; composition target, 90% nominal; 5 repeats; no-domain-term encoder, all 347 genes)
| held-out patient | plain coverage | scaled by outlier score | encoder R² |
|---|---|---|---|
| SNU18 | 0.807 ± 0.008 | 0.828 | 0.08 |
| SNU21 | 0.902 ± 0.008 | 0.906 | 0.26 |
| SNU25 | 0.868 ± 0.022 | 0.893 | 0.22 |
| SNU33 | **0.786 ± 0.021** | 0.855 | 0.34 |

**SNU33 is the under-covered patient** (0.79 against 0.90 nominal; the scaled version recovers to 0.86 but still under-covers). SNU18 is nearly as low (0.81) and has the weakest encoder (R² 0.08). Only SNU21 is at nominal. The 63-gene input is worse: SNU33 0.73, SNU18 0.84, SNU21 0.90, SNU25 0.89. With MMD the numbers are nearly identical (SNU33 0.785, SNU18 0.790). Coverage is lowest where the exchangeability assumption is least plausible (new patient), so the guarantee should be read as marginal over calibration patients, not per held-out patient.

Outlier score (mean distance to 15 nearest training cells in encoder hidden space; calibration cells flagged at 10% by construction), fraction flagged:
| held-out patient | Xenium test cells | scRNA cells, no domain term | scRNA cells, MMD |
|---|---|---|---|
| SNU18 | 0.21 | 0.29 | 0.25 |
| SNU21 | 0.08 | 0.19 | 0.17 |
| SNU25 | 0.28 | 0.04 | 0.19 |
| SNU33 | 0.48 | **0.81** | 0.28 |
Transport-plan entropy flagged 1% of SNU33 scRNA cells (STEP5B). The encoder-space score does flag them (81%), but it also flags 48% of SNU33's own held-out Xenium cells, so the test is not specific; with MMD the scRNA flag rate drops to 28% (the domain term pulls the scRNA cells into the Xenium cloud). In the PCA space the score flags only 20% of SNU33 scRNA cells.

## 4. SNU33 diagnosis (`19_diagnose_scrna.py`, `25_xenium_patient_shift.py`)
**scRNA vs Xenium (STEP5B):** within matched subtypes a classifier separates the platforms almost perfectly for every patient (AUC 0.9996 to 0.9999), so platform shift exists everywhere and does not by itself explain SNU33. SNU33's subtype TV between platforms (0.67) is not the largest (SNU21 0.84). What is special: only 53% of its scRNA cells fall in subtypes that are shared with Xenium (74 to 80% in the others), the mean matched-profile correlation is lowest (0.53 against 0.61 to 0.67), and the failure is within subtype: scRNA mg_1_1 (4,119 cells) maps to one niche (99%) while 72% of Xenium mg_1_1 cells are in another. Composition-matching the predictions leaves TV 0.59, so the failure is the within-subtype mapping, not composition (platform shift).

**SNU33 Xenium vs the other Xenium patients:** composition is ordinary. TV between SNU33 and the mean of the other three is 0.23 (SNU21 0.36, SNU18 0.26, SNU25 0.14); SNU33 is closest to SNU18 and SNU25 (TV 0.17 and 0.18) and farthest from SNU21 (0.42). The transcript depth is not ordinary: **median counts per cell 145 (SNU33) against 231 to 343 in the other patients, genes detected per cell 62 against 78 to 93, within the same subtype** (mac_5_1_2: 144 vs 231 to 343; mg_1_1: 171 vs 288 to 336). Each patient is separable from the other three by a classifier (AUC 0.96 to 0.996 within subtype), so patient identity is encoded everywhere; SNU33 is not unique in that.

**Does the 48% Xenium flag rate mean SNU33 is biologically out of distribution? No, not on this evidence.** The flag is relative to a calibration set of three other patients, and any new patient moves in encoder space (SNU25 28%, SNU18 21%), SNU33 most. The one measured, specific difference is roughly half the transcript depth per cell, which is a technical property of the section (sensitivity, segmentation, tissue quality) and would shift a log-normalized expression encoder without any biological change. The composition is not unusual. What cannot be excluded: reduced depth could track a biological state (for example lower-activity cells), and there is no test that equalizes depth. The decisive control is to downsample the other patients to SNU33's depth and see whether the flag rate and the coverage gap follow depth; not run. Until then SNU33 should be called "shifted in a way consistent with a technical depth difference, not shown to be biological".

## 5. Within-patient held-out sections (SNU25: train on one section, test on the others; composition, fraction of each test section's ceiling)
| train to test | MLP | kNN (Harmony) | OT | cell type only |
|---|---|---|---|---|
| S34 to S1 | 60% (R² 0.28) | 31% | 22% | -11% |
| S34 to S2 | 67% (0.23) | 6% | -12% | -50% |
| S34 to S5 | 41% (0.15) | -24% | -43% | -72% |
With the 63-gene input all methods fail (MLP 22%, 11%, -18%). Only the encoder keeps signal across sections, and it needs the neighbor-marker genes. Runtime: MLP 31 s (all genes) / 58 s (63 genes), kNN under 1 s, OT 50 to 70 s per solve. S1, S2 and S5 are the other three SNU25 sections (STEP1 mapping), so this is a within-patient test; training on one section (S34, 44,635 myeloid cells) and testing on 5.6k to 21k myeloid cells in each other section. Even within a patient, kNN regression and OT lose or fall below the cell-type-only floor on S2 and S5, so section-to-section variation is substantial; the MLP is the only method above 40% of ceiling.

## 6. LYNX with H&E (SNU21; registration and patches in `LYNX_NOTES.md`)
H&E registered to the Xenium frame (affine fit to the authors' bbox centers; 4.7058 px/µm; residual median 3.13 µm, p95 6.7 µm; QC `figures/he_registration_qc.png`); 32-pixel patch features as in the paper's breast application; same controlled settings (radius-50 graph with same-type edges removed, tutorial parameters, 500 epochs, 16 subgraphs) for both runs. Native single-modality call fails in both (`'NoneType' object is not iterable`), so the ablation uses a constant null query modality.

| metric | H&E auxiliary | null-query ablation |
|---|---|---|
| fit time (CPU) | 12,132 s | 1,419 s |
| Spearman, pseudotime vs distance to tumor-dominated niche: all / myeloid / myeloid outside niche | 0.027 / 0.086 / 0.058 | 0.069 / 0.116 / 0.066 |
| anatomical labels, η²: all cells / myeloid | 0.426 / 0.336 | 0.432 / 0.315 |
| zone vs anatomical label, Cramér's V | 0.535 | 0.524 |
| zone vs consensus niche, Cramér's V (myeloid) | 0.405 | 0.392 |
| pseudotime split-half ceiling (Spearman-Brown) | 0.967 | 0.949 |
| kNN recovery of pseudotime, R² block / random | 0.571 / 0.679 | 0.520 / 0.619 |
| as fraction of the R² ceiling (0.872 / 0.804 / 0.818) | 65% / 78% | 65% / 76% |
| zone kNN accuracy block / random (majority baseline) | 0.721 / 0.788 (0.467 / 0.524) | 0.726 / 0.769 (0.241 / 0.417) |

Reading: H&E does not change the anatomical association (η² 0.426 vs 0.432 all cells; slightly higher for myeloid, 0.336 vs 0.315) or the fraction of the ceiling that kNN recovers (65% block in both); the ceiling is slightly higher with H&E (0.967 vs 0.949) and the run costs 8.5 times more compute. The correlation of pseudotime with distance to a tumor-dominated niche is near zero in both runs (and flips sign at the label level, -0.21 vs -0.07, n = 14 labels), so LYNX pseudotime here is not a tumor-proximity axis. The zone majority baselines differ because the zone sizes differ. One seed per run, no confidence intervals: differences of this size are not distinguishable from run-to-run variation. The earlier legacy-graph null run (η² 0.24) used a different graph and must not be compared with either row. LYNX flags: needs a second modality in the data class (null query as workaround), cell-type cluster labels for the edge filter, and raw counts (NB likelihood). The plain radius-graph variants (`lynx_he_off`, `lynx_null_off`, via `Lynx_plain`) were not run (about 2 h each; chain stopped); exact filter lines are `Lynx_src/models/dataset.py` lines 93 to 104 (`keep = clusters[src] != clusters[dst]` at line 97), see `LYNX_NOTES.md`.
