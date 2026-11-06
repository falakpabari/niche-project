# Step 7 report: MLP encoder, uncertainty, SNU33 diagnosis, held-out sections, LYNX with H&E

CPU VM only (`falak-pabari-cll-cpu`); `falak-pabari-cll-a` untouched. All SNU21 targets use the 100-epoch SIMVI run (`simvi_latents_e100.npz`, 19,116 s on CPU). Five repeats throughout, same holdouts as steps 4 to 5b. Scripts: `src/21_mlp_encoder.py`, `18_conformal_outlier.py`, `19_diagnose_scrna.py`, `20_heldout_sections.py`, `25_xenium_patient_shift.py`, `22_ceiling_figure.py e100`, `23a` to `23c` (LYNX).

## Framing (what the results support)
1. **Distribution-level transfer.** What carries from Xenium to scRNA is the distribution of predicted niche shifts, after a domain term aligns the platforms (section 6a: normalized Wasserstein distance 0.92 to 0.15 on SNU21 with MMD); per-cell transfer is not claimed, and within matched subtypes a 0.65 s.d. gap remains.
2. **Flag-based abstention.** The outlier score flags cells the encoder should not answer for (SNU33 scRNA 81%, where transport entropy flagged 1%); the flag, not the interval, carries the warning across platforms. It is not specific (it also flags 48% of SNU33's held-out Xenium cells) and its rate does not follow transcript depth (section 6b).
3. **Conformal within platform.** Split-conformal coverage is assessed on held-out Xenium patients (0.79 to 0.90 against 0.90; SNU33 under-covered, section 3) and intervals are no wider on scRNA (ratio 0.96 to 1.05), so no coverage claim is made for scRNA.
LYNX results are in the Supplement at the end of this report (sections S1 and S2); the main text carries one sentence.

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

- OT is below kNN regression on both targets and both regimes; earlier text saying OT "matches" kNN (about 61% of ceiling) overstated it: 61% is the mean of per-repeat fractions (± 9%), the ratio of means is 59% against 66% for kNN (block). This report uses the ratio of means.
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

**Does the 48% Xenium flag rate mean SNU33 is biologically out of distribution? Not established, and the depth explanation I first gave is not supported.** SNU33 has about half the transcript depth of the others (145 against 231 to 343 counts per cell), but the depth control in section 6 shows the flag rate does not follow depth: thinning the other patients' test cells to SNU33's depth leaves their flag rates unchanged, and giving the encoder depth-matched references lowers SNU33's flag rate only from 0.46 to 0.31 to 0.40 while it stays above every other patient. What remains is a patient-level shift in encoder space that is not depth and not subtype composition; it could be sample-specific technical variation (gene-specific detection, segmentation, tissue quality) or biology, and these data cannot separate them.

## 5. Within-patient held-out sections (SNU25: train on one section, test on the others; composition, fraction of each test section's ceiling)
| train to test | MLP | kNN (Harmony) | OT | cell type only |
|---|---|---|---|---|
| S34 to S1 | 60% (R² 0.28) | 31% | 22% | -11% |
| S34 to S2 | 67% (0.23) | 6% | -12% | -50% |
| S34 to S5 | 41% (0.15) | -24% | -43% | -72% |
With the 63-gene input all methods fail (MLP 22%, 11%, -18%). Only the encoder keeps signal across sections, and it needs the neighbor-marker genes. Runtime: MLP 31 s (all genes) / 58 s (63 genes), kNN under 1 s, OT 50 to 70 s per solve. S1, S2 and S5 are the other three SNU25 sections (STEP1 mapping), so this is a within-patient test; training on one section (S34, 44,635 myeloid cells) and testing on 5.6k to 21k myeloid cells in each other section. Even within a patient, kNN regression and OT lose or fall below the cell-type-only floor on S2 and S5, so section-to-section variation is substantial; the MLP is the only method above 40% of ceiling.

## 6. Controls run before the numbers are final (5 repeats unless stated; VM `falak-pabari-cll-cpu`; runner `run_controls.sh`)
Wall-clock: scRNA agreement (18 and 26) 15 to 20 min each, depth runs 3 to 12 min each, disjoint-gene encoder about 10 min, LYNX null seeds 995 s and 1,059 s (fit).

### 6a. scRNA agreement of the MLP, with and without MMD (all four patients)
Scope note: true SIMVI shifts exist only for SNU21. For SNU21 the encoder (trained on SNU21 Xenium, random 21% holdout) is compared with the true shift of held-out Xenium cells. For SNU18, SNU25, SNU33 the shift comparison is a PROXY (predicted scRNA shift vs predicted shift of the same patient's Xenium cells from the SNU21-trained encoder; it measures consistency, not accuracy). Neighborhood composition has truth for all four patients; the leave-one-patient-out encoder of section 3 is used. Wasserstein distance W1 and mean difference are averaged over latent dimensions and divided by the reference s.d. ("normalized"); "within subtype" averages over subtypes present on both platforms (weights = scRNA cells; 53% to 80% of scRNA cells are in shared subtypes). Columns in `results/step10_scrna_shift_*.csv` with names like `w1norm_sub_mean` are the normalized W1 (a renaming slip; `w1_subnorm_sub_mean` is the within-subtype value).

SIMVI shift, 347 genes (normalized W1 / normalized |mean difference|):
| patient | reference | no domain term | MMD |
|---|---|---|---|
| SNU21 | true Xenium shift | 0.92 / 0.90 | **0.15 / 0.04** |
| SNU21, within subtype | true Xenium shift | 0.65 / 0.60 | 0.65 / 0.60 |
| SNU21 | model error on Xenium (predicted vs true) | 0.14 / 0.03 | 0.15 / 0.02 |
| SNU18 (proxy) | predicted Xenium shift | 0.99 / 0.97 | 0.52 / 0.51 |
| SNU25 (proxy) | predicted Xenium shift | 0.96 / 0.92 | 0.73 / 0.68 |
| SNU33 (proxy) | predicted Xenium shift | 0.67 / 0.61 | 0.51 / 0.48 |
Without a domain term the predicted scRNA shifts sit about 0.9 s.d. away from the true Xenium shifts on SNU21; MMD removes the offset (0.04 s.d.), at no cost on Xenium (model error 0.14 vs 0.15). The within-subtype distance does not improve (0.65 s.d. both): MMD aligns the marginal distribution, but the subtype mix differs strongly between platforms (subtype TV 0.84 for SNU21), so marginal alignment may hide, not fix, within-subtype disagreement. With the 63 genes only the picture is the same (SNU21 true shift: 0.93 / 0.89 without, 0.19 / 0.04 with MMD).

Composition (leave-one-patient-out encoder; normalized W1 / normalized |mean difference|, no domain term, MMD): SNU18 0.62 / 0.32, 0.88 / 0.64; SNU21 0.56 / 0.30, 0.64 / 0.45; SNU25 0.64 / 0.52, 0.58 / 0.44; SNU33 0.58 / 0.29, 0.58 / 0.30. MMD does not consistently improve composition agreement (it is worse for SNU18).

Outlier flags and conformal widths (hidden space, 90% nominal; flagged fraction of scRNA cells; mean scaled-interval width on scRNA divided by on Xenium):
| patient | flagged scRNA, no domain term | flagged scRNA, MMD | width ratio scRNA/Xenium (none, MMD) | flagged Xenium (none, MMD) |
|---|---|---|---|---|
| SNU18 | 0.29 | 0.25 | 1.02, 0.99 | 0.21, 0.28 |
| SNU21 | 0.19 | 0.17 | 1.03, 1.02 | 0.08, 0.07 |
| SNU25 | 0.04 | 0.19 | 0.96, 0.99 | 0.28, 0.29 |
| SNU33 | 0.81 | 0.28 | 1.05, 0.97 | 0.48, 0.44 |
The plain split-conformal radius is a single number per model (0.55 to 0.56 in units of composition distance), so it is by construction identical for scRNA and Xenium. The score-scaled interval is also within 5% of the Xenium width on scRNA for every patient, including SNU33 where 81% of scRNA cells are flagged: the interval does not widen where the outlier score says the encoder is off-distribution. The flag, not the interval, carries the uncertainty information here, and the scaling term is too weak to use it. Figure: `figures/coverage_per_patient.pdf`.

### 6b. Depth control (`18_conformal_outlier.py --thin`, `--thin-test-only`; binomial thinning of Xenium transcript counts before log-normalization; held-out Xenium flag rate, 3 repeats, no domain term)
The scRNA is shallower than the Xenium on the shared genes: median detected panel genes per cell 29 (SNU21), 56 (SNU18), 50 (SNU25), 36 (SNU33) in scRNA against 91, 85, 88, 62 in Xenium. "scRNA-like depth" is therefore defined as thinning each patient's Xenium to its own scRNA's median detected-gene count (median counts 47 to 122).
| setting | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| native | 0.22 | 0.07 | 0.29 | 0.46 |
| SNU18/21/25 (train, calibration, test) thinned to SNU33's median depth | 0.20 | 0.07 | 0.27 | 0.40 |
| everything thinned to at most 100 counts | 0.19 | 0.06 | 0.26 | 0.36 |
| everything thinned to at most 60 counts | 0.20 | 0.09 | 0.23 | 0.33 |
| each patient thinned to its scRNA detection level | 0.25 | 0.06 | 0.27 | 0.31 |
| test cells only thinned to 145 (references native) | 0.22 | 0.08 | 0.26 | 0.46 |
| test cells only thinned to 60 | 0.21 | 0.09 | 0.22 | 0.47 |
Coverage (plain radius) is flat across the matched settings (SNU33 0.80 throughout; others within 0.02) and falls by 0.01 to 0.05 when only the test cells are thinned. **The flag rate does not track depth**: a 5-fold depth reduction of SNU18/21/25 test cells changes their flag rate by at most 0.03 to 0.04; depth-matching lowers SNU33 from 0.46 to 0.31 to 0.40, but it stays above the other three (0.06 to 0.27), and its coverage gap (0.80) does not close. Depth explains at most a minor part of SNU33's flags. Caveat: binomial thinning removes transcripts uniformly; SNU33's lower depth may be gene-specific (sensitivity per probe), which this control does not reproduce. scRNA flags: SNU33 0.77 native to 0.65 when references are depth-matched. Figure: `figures/depth_control_flags.pdf`.

### 6c. Circularity control: encoder on the genes SIMVI never saw (284 genes = 347 shared minus SIMVI's 63; the earlier "285" was off by one)
| input genes | SIMVI shift R² block / random (fraction of 0.80 / 0.82 ceiling) | composition R² |
|---|---|---|
| all 347 | 0.67 / 0.72 (83% / 88%) | 0.34 / 0.39 |
| the 63 SIMVI genes | 0.67 / 0.72 (84% / 88%) | 0.17 / 0.24 |
| **the 284 other genes** | **0.44 / 0.54 (55% / 66%)** | 0.33 / 0.38 |
| 284 genes, kNN regression | 0.35 / 0.49 | 0.29 / 0.35 |
| 284 genes, MLP + MMD | 0.43 / 0.54 | 0.33 / 0.37 |
The shift is recovered from genes SIMVI never saw (55% / 66% of the ceiling, above OT with all genes in the block regime, 44%), so recovery is not only an artifact of sharing input genes with SIMVI; but the 63-gene input is clearly the better predictor (83% / 88%), so part of the earlier recovery is the shared-gene advantage. Composition from the 284 neighbor-marker-rich genes is as good as from all 347 (spillover again).

## 7. SIMVI for the other three patients (requested; not run, decision needed)
Request: train SIMVI (100 epochs, same 63 genes) on SNU18, SNU25 and SNU33 so true shifts exist for all four patients, then rerun the scRNA agreement and the leave-one-patient-out MLP against true targets. Two problems, one methodological and one of cost:
- **Comparability.** SIMVI latents are defined only up to rotation, permutation and sign within a model, so independently trained per-patient models give incomparable `s`; a leave-one-patient-out regression on them would be meaningless. Cross-patient true targets need either one joint multi-batch SIMVI over all four patients (the package supports a batch key; `10a_export_simvi_input.py --sections ... --tag` and `10b_run_simvi.py --dir` now export and train this way, untested beyond SNU21) or a gene-space target. Rerunning SNU21 inside the joint model also changes the SNU21 targets, so every SNU21 number would be recomputed.
- **Cost.** Measured: 105 s for 1 epoch on SNU18's section (71,779 cells, 16 threads, while another job was running), 19,116 s for 100 epochs on SNU21 (95,210 cells). That is 0.7 to 1.7 ms per cell-epoch. SNU18 alone is 2 to 4 h, SNU25's largest section (105k cells) 2.5 to 5.5 h, SNU33 (265k cells) 6 to 14 h, a joint model over the four patients' sections (about 540k cells) 7 to 17 h, or over all SNU25 sections (730k cells) 10 to 24 h, each above the 6 h limit you set per step. On a GPU this is about an hour per model. I did not start these runs; the code is ready, the decision is yours (GPU request, a cropped-window joint model, or per-patient models with within-patient evaluation only).


## Supplement S1. LYNX with H&E (SNU21; registration and patches in `LYNX_NOTES.md`)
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

## Supplement S2. LYNX: H&E vs null-query ablation with seeds (null: seeds 42, 43, 44; H&E: seed 42 only, 3.4 h per fit, so no H&E error bars)
| metric | H&E (seed 42) | null mean ± s.d. (range) |
|---|---|---|
| η², pseudotime vs anatomical label, all cells | 0.426 | 0.383 ± 0.141 (0.224 to 0.493) |
| η², myeloid cells | 0.336 | 0.288 ± 0.110 (0.167 to 0.383) |
| Spearman with distance to tumor niche, all / myeloid | 0.027 / 0.086 | 0.043 ± 0.030 / 0.162 ± 0.050 |
| zone vs anatomical label, Cramér's V | 0.535 | 0.496 ± 0.062 |
| zone vs consensus niche, Cramér's V | 0.405 | 0.411 ± 0.016 |
| pseudotime ceiling (Spearman-Brown) | 0.967 | 0.959 ± 0.010 |
| kNN R² as fraction of the R² ceiling, block / random | 65% / 78% | 64% ± 8% / 75% ± 6% |
| fit time | 12,132 s | 1,419 / 995 / 1,059 s |
Every H&E value lies within the range of the three null seeds. The seed-to-seed spread of the null run alone is large (η² from 0.22 to 0.49), larger than any H&E-minus-null difference, so the data give no evidence that H&E changes the pseudotime or zones; they also cannot exclude a small effect (n = 3 null seeds, 1 H&E seed). The first (legacy-graph) null run is not part of these seeds.
