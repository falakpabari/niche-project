# What of a niche's effect survives dissociation? Distribution-level transfer, abstention and conformal calibration for glioblastoma myeloid cells

Falak Pabari (solo project), BMCS 4480. Skeleton built from STEP1 to STEP7 reports; every number below is traceable to `results/` (file named in brackets). Items marked **[TODO]** are pending runs or figures; items marked **[CHECK]** need a decision or verification before submission. Fractions of a ceiling are ratios of mean R² to mean ceiling.

## Abstract
[~200 words. Draft:] Spatial transcriptomics tells us how a cell's neighborhood shapes its state, but covers few genes and patients; dissociated single-cell data cover many patients and lose position. We ask what part of a niche's effect on glioblastoma myeloid cells can be carried from a four-patient Xenium atlas to dissociated cells. As a target we use SIMVI's niche-induced (spatial) latent, and report every result as a fraction of a split-half noise ceiling (0.80 block, 0.82 random-cell holdout for the shift; 0.41 / 0.43 for neighborhood composition). An MLP encoder recovers 83% / 88% of the shift ceiling from expression, against 60% / 77% for kNN regression and 44% / 63% for fused Gromov-Wasserstein optimal transport, whose spatial-structure term adds nothing (a coordinate-recovery positive control fails and moscot agrees). Transfer to scRNA works at the level of the distribution of predicted shifts, not per cell: a domain term removes a 0.9 s.d. offset at the price of within-subtype disagreement (0.65 s.d.), which a subtype-conditional term reduces to 0.23. Uncertainty is carried by flags, not intervals: split-conformal coverage holds on held-out Xenium patients (0.79 to 0.90 against 0.90 nominal; SNU33 under-covered), intervals are no wider on scRNA than on Xenium, while an outlier score flags 81% of SNU33's scRNA cells that transport entropy missed. We report controls (depth, disjoint genes, seeds) that narrow what the data can claim.

## 1 Introduction
- Niche effects on myeloid cells in GBM; Xenium atlas (729,307 cells, 4 patients, 348 genes; Sonpatki et al.) vs dissociated atlases (GBmap, ~240 patients). [STEP1]
- Related work: SIMVI, NCEM (intrinsic vs niche-induced expression), SHERLOCK, TERRA (does not transfer across platforms in journal-club tests), moscot / novoSpaRc (OT mapping), STEM, Cell2space (reference-to-spatial mapping). Gap: what the niche did to a cell measured only after dissociation.
- Three claims of increasing strength, tested in this paper: (i) distribution-level transfer, (ii) flag-based abstention, (iii) conformal coverage within a platform (not assumed across platforms).
- Contributions: ceiling-first validation; negative result for the OT structure term with positive control; encoder + domain terms; per-patient conformal and the depth / circularity controls.

## 2 Results
### 2.1 Neighborhoods are a continuum; a noise ceiling bounds what can be predicted (Fig. 1)
- Graph choice: 50 um spans 2.1 to 5.4 cell diameters across sections, so fixed-radius neighborhoods are not comparable across patients; default pruned Delaunay-50. [STEP2]
- Composition niches are a continuum (silhouette 0.07 to 0.21; ARI across graphs at most 0.31). [STEP3]
- Ceilings (split-half, Spearman-Brown): composition 0.41 (block), 0.43 (random); SIMVI shift (100 epochs) 0.80 / 0.82. [noise_ceiling_afea06ee.csv, simvi_ceiling_e100.csv]
- **Fig. 1** = `figures/ceiling_validation.pdf`: R² of each method against the ceilings (composition, SIMVI shift), both holdouts.

### 2.2 Optimal transport does not beat kNN regression, and its structure term adds nothing (Fig. 2)
- Hierarchical, unbalanced fused-GW OT reaches 59% / 73% of the composition ceiling (kNN 66% / 84%) and 44% / 63% of the shift ceiling (kNN 60% / 77%). [step5_ot_*.csv]
- The structure weight alpha near 0 is as good as 0.1; shortest-path structure no better than Euclidean; coordinate-recovery positive control fails (alpha 0.5 worse than 0.02); moscot's solver gives the same plans (plan correlation 0.93 to 0.99). [moscot_crosscheck.csv]
- **Fig. 2** [TODO: assemble]: (a) R² vs alpha (`figures/step5_vs_alpha.png`), (b) R² vs plan entropy (`figures/step5_r2_vs_entropy.png`), (c) positive control: location error vs alpha, (d) OT vs moscot plan correlation.

### 2.3 An MLP encoder predicts the niche shift; the signal is not only shared genes (Fig. 3)
- MLP: 83% / 88% of the shift ceiling and 83% / 90% of the composition ceiling (347 genes). [step7_mlp_e100_all.csv]
- Spillover: with the 63 SIMVI genes only, shift unchanged (84% / 88%), composition 42% / 55%. [step7_mlp_e100_myeloid63.csv]
- Circularity control: the 284 genes SIMVI never saw recover the shift at 55% / 66% of the ceiling. [step7_mlp_e100_excluded.csv]
- Held-out SNU25 sections: MLP 41 to 67% of ceiling; kNN and OT fall to or below the cell-type floor on two of three. [step9_heldout_sections_S34_all.csv]
- Per-patient SIMVI for all four patients (STEP7 sections 7a to 7c): shift ceilings 0.80 / 0.82 (SNU21), 0.825 / 0.828 (SNU18), 0.708 / 0.722 (SNU25), 0.756 / 0.793 (SNU33); MLP 78 to 89% of the shift ceiling (block) and 86 to 90% (random), kNN 55 to 72% / 72 to 77%. No cross-patient accuracy on the shift target is claimed: separately trained SIMVI latents are not comparable.
- **Fig. 3** [TODO: assemble]: (a) accuracy bars for MLP / kNN / OT, (b) gene-set controls, (c) held-out sections.

### 2.4 Transfer to scRNA works at the level of distributions (Fig. 4)
- SNU21 (true shift available): predicted scRNA shifts are 0.92 s.d. from the Xenium shift distribution (normalized Wasserstein) without a domain term, 0.15 with MMD; within matched subtypes 0.65 s.d. for both; subtype-conditional MMD closes the within-subtype gap (0.23 s.d., mean offset 0.08) but leaves the overall distributions 0.64 s.d. apart because the platforms' subtype mixes differ (3 repeats, SNU21 only; the same labels drive the penalty and the metric). [step10_scrna_shift_e100_all.csv]
- Within each patient's own true shift (STEP7 7a to 7c, four-patient table): plain MMD all cells 0.15 / 0.23 / 0.15 / 0.22 and within subtype 0.66 / 0.58 / 0.34 / 0.50; conditional MMD 0.64 / 0.59 / 0.25 / 0.52 and 0.23 / 0.25 / 0.23 / 0.21 (SNU21 / SNU18 / SNU25 / SNU33). The cross-patient comparison of section 6a (SNU21-trained encoder on other patients' scRNA) stays a PROXY and must be labeled so.
- Composition agreement (leave-one-patient-out): normalized W1 0.56 to 0.88; MMD not consistently better. [step8_conformal_outlier_all_native.csv]
- **Fig. 4** [TODO: assemble]: (a) normalized Wasserstein distance, plain MMD and subtype-conditional MMD side by side, all cells and within subtype (SNU21, true shift), with the note that the conditional variant's labels drive both penalty and metric; (b) per latent dimension; (c) proxy comparison for SNU18, SNU25, SNU33 (labeled PROXY).

### 2.5 Flags carry the warning across platforms; conformal holds within a platform (Fig. 5)
- Coverage per held-out patient at 90% nominal: SNU18 0.81, SNU21 0.90, SNU25 0.87, SNU33 0.79 (scaled radius: 0.83, 0.91, 0.89, 0.86); SNU33 under-covered. **Fig. 5a** = `figures/coverage_per_patient.pdf`. [step8_conformal_outlier_all.csv]
- Interval width on scRNA / Xenium: 0.96 to 1.05, so no widening where the encoder is off-distribution.
- Flag rates: SNU33 scRNA 81% (transport entropy: 1%), also 48% of its own held-out Xenium cells. Depth does not explain it (thinning test cells to SNU33's depth leaves flag rates unchanged; matching depth across all lowers SNU33 only from 0.46 to 0.31 to 0.40). **Fig. 5b** = `figures/depth_control_flags.pdf`. [step8_conformal_outlier_all_thin_*.csv, _testonly_*.csv]
- SNU33: Xenium composition ordinary (TV 0.23 to the others; SNU21 0.36), within-subtype platform shift in scRNA mapping; technical vs biological unresolved. [scrna_diagnosis.csv, xenium_patient_shift.csv]
- Unreprogrammed cells (shift indistinguishable from control, defined on Xenium) **[TODO: not yet quantified]**; GBmap application **[TODO: not started]**.

## 3 Discussion
- What transfers: the distribution of shifts after domain alignment, with caveats (within-subtype gap 0.65 s.d.; subtype mix differs strongly between platforms); per-cell transfer is not claimed.
- What does not: conformal intervals across platforms; the OT structure term; composition without neighbor-marker genes.
- Limits: four patients; SIMVI trained on one patient so far (per-patient models evaluated within patient are planned; separately trained latents are not comparable across patients, and a joint model needs a GPU); scRNA only available log-CPM normalized; one H&E seed (Supplement); SNU33 unresolved.
- Next steps: per-patient SIMVI and within-patient evaluation, GBmap application with abstention; a joint SIMVI only if GPU time is obtained.

## 4 Methods
- **Data and preprocessing.** Zenodo 17622242 (SNU21, S1, S2, S5, S6), 18029149 (SNU33, S34), per-cell labels from the source-data record 21929980 (`xenium_4samples_meta.data.csv`); unannotated cells kept as `unlabeled` in graphs and dropped from compositions (decision: exclude). Patient-to-section map in STEP1. scRNA from the UCSC browser, log2 CPM (no raw counts); converted to CPM, renormalized over the 347 shared genes, log1p. [STEP1, STEP4]
- **Graphs and composition.** Pruned Delaunay (50 um edge cap), radius-50, kNN-10 via squidpy; neighbor-type composition with unannotated neighbors excluded; consensus fixed-k niches (k = 3, 4, 5). Code reused in `sherlock_spatial/spatialkit`.
- **Holdouts.** 5 x 5 spatial-block (about 20% of cells), random-cell with the same count, 5 repeats; held-out sections (SNU25: train S34, test S1, S2, S5); leave-one-patient-out.
- **Noise ceiling.** Two disjoint random halves of each cell's neighbors; R2 of one half on the other, pooled correlation r, Spearman-Brown 2r/(1+r); for the SIMVI shift, latents computed on disjoint halves of the kNN-10 neighbors.
- **SIMVI.** simvi 0.1.2, 63 myeloid / microglia genes (panel minus the 285 neighbor-type marker genes of the authors' table), all 95,210 SNU21 cells, 100 epochs, 20 intrinsic + 20 spatial dims; 19,116 s on CPU. Per-patient latents are not comparable; per-patient models are therefore evaluated within patient only (a joint multi-batch model stays ready for GPU time); time-test 105 s for 1 epoch on 72k cells, projections in STEP7 section 7.
- **Baselines.** cell type only; nearest centroid; kNN regression (PCA-30, k = 15); fused Gromov-Wasserstein OT (OTT-JAX 0.6 through moscot 0.5.2; hierarchical, unbalanced, alpha 0.1, epsilon 0.1, 6,000 landmarks); moscot cross-check; STEM, Cell2space, TERRA niche score **[CHECK: not run; either run or remove from the list]**.
- **Encoder.** 347 genes (or the 63 / 284 subsets) -> 256 -> 128 -> heads (SIMVI s 20, composition 11); MSE; Adam 1e-3, early stopping; variants none, MMD (lambda 1), domain-adversarial (lambda 0.3), subtype-conditional MMD (this work). 5 repeats, seeds = repeat index.
- **Distribution agreement.** Per-dimension 1-D Wasserstein distance and mean difference between predicted scRNA values and reference Xenium values, normalized by the reference s.d., also within subtypes (weights = scRNA cell counts).
- **Outlier score and conformal.** Mean distance to the 15 nearest training cells in encoder hidden space; split-conformal on held-out blocks of three patients (nonconformity ||y - yhat||, 90%); scaled variant with radius proportional to a + b * score; flags by conformal novelty p-values at 0.10.
- **Depth control.** Binomial thinning of Xenium counts before log-normalization (to SNU33's median depth, to fixed levels, to each patient's scRNA detection level; or test cells only).
- **LYNX.** In Supplement S1.
- **Compute and runtime.** CPU VM (32 cores, 204 GB); OT 15 to 121 s per solve, peak 16.6 GB; MLP 11 to 56 s per fit; SIMVI 19,116 s per patient (CPU); LYNX 995 to 1,419 s (null), 12,132 s (H&E).
- **Reproducibility.** Branch `step1-data` of the project repository; `run_*.sh` scripts; config hashes in `results/runs.csv`.

## Supplement
- **S1 LYNX with H&E**: feasibility (the documented single-modality call fails), registration (residual median 3.1 um), patches, filter lines (`dataset.py` 93 to 104), H&E vs null seeds table. [STEP7 Supplement S1 and S2, `LYNX_NOTES.md`]
- **S2 Graph sweep and niche stability** [STEP2, STEP3]; **S3 Spillover marker ablation** [STEP7]; **S4 Per-patient step 6 table** [STEP5B]; **S5 Controls** (circularity, depth, seeds) [STEP7 section 6].
