# External datasets: CosMx NSCLC and mouse brain MERFISH against the GBM pattern

Frozen definitions (same as the GBM pipeline, see `ext_lib.py`): Delaunay graph per section with a per-dataset edge cap (smallest cap keeping 97% of the Delaunay edges; NSCLC 40 um, brain 75 um, GBM 50 um), target = composition of the labelled neighbor types of each focal cell, split-half ceiling with Spearman-Brown (20 splits, mean of five block repeats), 5 x 5 tile block holdout (20% of focal cells), five repeats, DM head 256-128 MLP, validation set min(1000, 15% of training cells). Leave one sample out (LOSO) means one patient (NSCLC) or one animal (brain). Oracle context = fractions of labelled types in an annulus 50 to 100 um and a ring 100 to 200 um, with the cell and its 1-hop and 2-hop Delaunay neighbors excluded. Fraction = R2 divided by the sample's own ceiling; Spearman in brackets. Notebooks: `nsclc/nsclc_pipeline.ipynb`, `brain/brain_pipeline.ipynb`, `comparability_pooled_js.ipynb`, `cd_tests.ipynb`, `nsclc/nsclc_baselines.ipynb`, `brain/brain_baselines.ipynb`, `external_baselines_summary.ipynb`; ENVI by `envi_baseline.py`.

## 1. Data
* **CosMx NSCLC (He et al. 2022)**: public NanoString bucket, 8 slides from 5 patients (Lung5 x3, Lung6, Lung9 x2, Lung12, Lung13), 960 genes, the authors' `cell_type` (22 labels) and `niche` from their Giotto object (about 5% of cells unlabeled, kept in the graph). Focal class: myeloid (macrophage, monocyte, mDC, pDC). 9 coarse neighbor types.
* **Mouse brain (Zhuang-ABCA-1 and -2, Allen ABC atlas)**: 4 coronal sections, 2 per animal, matched on z within 0.12 mm (animal 1 sections 078 and 092, animal 2 sections 036 and 044), 1,122 genes, taxonomy labels transferred to the cells. Focal class: microglia. 10 coarse neighbor types. A control: stereotyped anatomy.
* GBM numbers are the STEP9 and STEP10 results (R1 within-patient and LOPO; oracle context = G0d with all labels, same ring definition).

## 2. The three numbers per dataset
Fraction of the sample's own ceiling; mean of five repeats; the last three columns are within-slide DM, leave-one-patient-out DM and leave-one-patient-out DM with oracle context.

**NSCLC**

| slide | patient/animal | mean degree | cap (um) | focal cells | ceiling | within-slide DM | LOSO DM | LOSO + oracle context |
|---|---|---|---|---|---|---|---|---|
| Lung5_Rep1 | Lung5 | 5.90 | 40 | 16340 | 0.44 | 39% (0.34) | -5% (0.24) | 42% (0.36) |
| Lung5_Rep2 | Lung5 | 5.91 | 40 | 15151 | 0.44 | 43% (0.34) | -8% (0.23) | 45% (0.35) |
| Lung5_Rep3 | Lung5 | 5.90 | 40 | 16510 | 0.43 | 39% (0.33) | -15% (0.24) | 41% (0.36) |
| Lung6 | Lung6 | 5.95 | 40 | 8554 | 0.58 | 44% (0.30) | -1% (0.24) | 59% (0.34) |
| Lung9_Rep1 | Lung9 | 5.98 | 40 | 7841 | 0.48 | 36% (0.30) | 11% (0.25) | 52% (0.36) |
| Lung9_Rep2 | Lung9 | 5.92 | 40 | 3431 | 0.48 | 11% (0.20) | -40% (0.22) | 38% (0.30) |
| Lung12 | Lung12 | 5.84 | 40 | 2622 | 0.47 | 11% (0.20) | -30% (0.19) | 37% (0.30) |
| Lung13 | Lung13 | 5.95 | 40 | 21122 | 0.53 | 47% (0.32) | -39% (0.25) | 26% (0.30) |

**Mouse brain**

| slide | patient/animal | mean degree | cap (um) | focal cells | ceiling | within-slide DM | LOSO DM | LOSO + oracle context |
|---|---|---|---|---|---|---|---|---|
| Zhuang-ABCA-1.078 | animal 1 | 5.91 | 75 | 1413 | 0.49 | 30% (0.21) | 39% (0.25) | 61% (0.31) |
| Zhuang-ABCA-1.092 | animal 1 | 5.89 | 75 | 1446 | 0.43 | 31% (0.19) | 42% (0.23) | 64% (0.29) |
| Zhuang-ABCA-2.036 | animal 2 | 5.91 | 75 | 1619 | 0.46 | 32% (0.24) | 42% (0.26) | 68% (0.31) |
| Zhuang-ABCA-2.044 | animal 2 | 5.88 | 75 | 1390 | 0.43 | 28% (0.19) | 35% (0.21) | 57% (0.26) |

Leak check: the largest mean fraction of the ceiling over all settings is 59% in NSCLC and 68% in brain (largest single repeat 61% and 74%), none above 100%.

### Three-row summary next to GBM (mean over patients or animals, range in brackets)

|  | GBM (4 patients) | NSCLC (5 patients) | brain (2 animals) |
|---|---|---|---|
| within-sample DM | 79% (76% to 85%) | 33% (11% to 47%) | 30% (30% to 30%) |
| leave one patient/animal out, DM | 41% (17% to 63%) | -19% (-39% to -1%) | 40% (39% to 41%) |
| LOSO with oracle context | 71% (55% to 89%) | 42% (26% to 59%) | 62% (62% to 62%) |

**NSCLC.** The GBM pattern holds in direction and is stronger across patients: within slide the DM head reaches 33% of the ceiling (far below GBM's 79%, with low values for the two slides that have fewer than 3,500 myeloid cells), leave-one-patient-out is -19% (below zero in 5 of 5 patients, GBM 41%), and the true ring context restores it to 42%, a gain of 61 points and above within-slide accuracy in 7 of 8 slides.

**Mouse brain (control).** The GBM pattern does not hold here, as expected for the control: cross-animal transfer without context (40%) is higher than within-section (30%), the loss is -9 points (a gain), and the oracle context adds 23 points (62%). Both within-section and leave-one-animal-out stay far below the ceiling, so the brain is high in transfer relative to within-section, not high in absolute terms.

## 3. Comparability diagnosis

Per slide (mean degree, ceiling, focal cells, mean number of labelled neighbors; GBM, NSCLC and brain; full table `comparability_per_slide.csv`): mean degree is 5.8 to 6.0 in all 16 sections (so the graphs are comparable), ceilings are 0.29 to 0.60 in GBM, 0.43 to 0.58 in NSCLC and 0.43 to 0.50 in brain, and the number of focal cells per section differs by two orders of magnitude (GBM 20,000 to 45,000, NSCLC 2,600 to 21,000, brain 1,400 to 1,600). Label mappings: GBM 11 types (OPC, astrocyte, endothelial, fibroblast, lymphoid, microglia, myeloid, neoplastic, neurons, oligodendrocyte, pericytes); NSCLC 9 types (B/plasma, T/NK, endothelial, epithelial, fibroblast, mast, myeloid, neutrophil, tumor; the five tumor clusters are one type); brain 10 types (Glut neuron, GABA neuron, other neuron, astrocyte-ependymal, oligodendrocyte, OPC, endothelial, mural/VLMC, microglia, other immune/OEC); mappings in `nsclc/nsclc_label_mapping.csv` and `brain/brain_label_mapping.csv`.

**Pooled within patient** (all slides of a patient trained together, each slide keeps its block holdout and ceiling; rule fixed in advance: substantial if the pooled DM head gains at least 15 points over within-slide for multi-slide patients). Fraction of the ceiling, DM head:

| dataset | patient/animal | n_slides | within slide DM | pooled DM | pooled kNN | pooled ridge | pooled floor | LOPO DM | LOPO + oracle |
|---|---|---|---|---|---|---|---|---|---|
| nsclc | Lung12 | 1 | 11% | 11% | 9% | 20% | 3% | -30% | 37% |
| nsclc | Lung13 | 1 | 47% | 47% | 41% | 48% | 3% | -39% | 26% |
| nsclc | Lung5 | 3 | 40% | 45% | 35% | 43% | 21% | -9% | 43% |
| nsclc | Lung6 | 1 | 44% | 44% | 41% | 47% | 6% | -1% | 59% |
| nsclc | Lung9 | 2 | 23% | 25% | 15% | 24% | -8% | -14% | 45% |
| brain | animal 1 | 2 | 30% | 31% | 30% | 32% | -8% | 41% | 62% |
| brain | animal 2 | 2 | 30% | 32% | 35% | 33% | -10% | 39% | 62% |

Pooled minus within-slide for the multi-slide groups: NSCLC Lung5 +5.0, Lung9 +1.1 points; brain animal 1 +0.2, animal 2 +1.3 points. **The rise is not substantial** (largest 5.0 points against the 15-point rule), so the within-slide numbers are not explained by training-set size alone. Two further observations: in the brain the block holdout removes whole anatomical regions that the training sections of the same animal also lack, while the other animal's sections contain every region, which is why leave-one-animal-out beats within-section there; and the NSCLC slides with few myeloid cells (Lung9_Rep2 3,431, Lung12 2,622) have within-slide DM at 11% of the ceiling while Lung13 (21,122) reaches 47%, so size matters inside NSCLC even though pooling did not help.

**Tests (c) and (d)** (run because pooling did not help; DM head, ceiling mean over slides; within slide and leave-one-patient/animal-out):

| dataset | variant | focal_cells | ceiling_mean | within sample fraction | LOSO DM fraction |
|---|---|---|---|---|---|
| brain | (c) second focal class: 007 L2/3 IT CTX Glut | 1274 | 0.09 | -361% | -246% |
| brain | (d) microglia, 28 class labels as the target | 1467 | 0.51 | 28% | 36% |
| brain | baseline: microglia, 10 coarse types | 1467 | 0.45 | 30% | 40% |
| nsclc | (c) second focal class: fibroblast | 11677 | 0.40 | 27% | -24% |
| nsclc | (d) myeloid, 22 author labels as the target | 11446 | 0.48 | 40% | -20% |
| nsclc | baseline: myeloid, 9 coarse types | 11446 | 0.48 | 34% | -15% |

**Reading (c) and (d).** NSCLC: with fibroblasts as the focal class the pattern is the same (ceiling 0.40, within-slide DM 27%, leave-one-patient-out -24%), and with the authors' 22 labels as the target the ceiling is unchanged (0.48 against 0.48), within-slide DM is 40% against 34% and leave-one-patient-out -20% against -15%: neither the focal class nor the coarse label set explains the weak NSCLC numbers. Brain: the taxonomy's class labels as the target (28 of the 34 classes occur in these four sections) give a slightly higher ceiling (0.51 against 0.45) and about the same DM numbers (within section 28%, leave-one-animal-out 36%). The brain second focal class (the largest neuron subclass present in every section, L2/3 IT cortical glutamatergic neurons, 1,040 to 1,497 cells per section) has a ceiling of only 0.09: the neighbor composition of these neurons is nearly the same for all of them, there is almost nothing beyond sampling noise to predict, and the fractions of that ceiling (about -250% to -360%) are not interpretable (R2 about -0.04 to -0.13). Only one alternative class per dataset was tested.

**Ring-distribution divergence.** Jensen-Shannon divergence (bits) between the mean ring compositions (annulus and ring, averaged) of each pair of samples, mean over pairs of samples of different patients: GBM 0.079, NSCLC 0.164, brain 0.005. Against the mean leave-one-patient-out loss (within-slide DM minus LOPO DM): GBM 0.38, NSCLC 0.52, brain -0.09. The three datasets order the same way on both axes (brain lowest, GBM middle, NSCLC highest). Per held-out patient (figure `ring_js_vs_lopo_loss.png`, table `ring_js_vs_lopo_loss.csv`) the relation inside a dataset is weak: within GBM the loss ranges 0.22 to 0.60 at almost the same divergence (0.077 to 0.082). Three datasets give a coarse axis, not a fitted relation, and JS is computed on different label sets (9, 10 and 11 types).

## 4. Baselines (gain decomposition, same folds, ceilings and focal classes)
Within-sample and LOSO fraction of the ceiling (Spearman), mean over samples of the mean over repeats. Models: DM head (from the pipeline notebooks), MLP with MSE, multinomial head, Tangram-style mapping (Tangram objective re-implemented, 200 steps, mapping onto 5,000 training cells; NSCLC repeats 0 and 1 only), ridge, kNN, floor, and ENVI latent + ridge head run **spatial-only** (no public dissociated set was used: the dissociated input is a 20,000-cell subset of the training cells with positions removed; 2,000 training steps; repeat 0 for NSCLC and repeats 0 and 1 for brain; at most 100,000 spatial cells per fit, all training focal cells always kept: 61,000 to 100,000 spatial cells for NSCLC within-slide fits, 70,000 to 89,000 for the NSCLC leave-one-patient-out fits, whose cap had to be lowered to 70,000 and 60,000 on restarts after the process was killed for memory at 100,000 on the 17 GB laptop; 22,000 to 26,000 within section and 63,000 to 65,000 leave-one-animal-out for brain; seconds per fit are medians, one NSCLC fit took 3.7 hours under heavy machine load; the SNU21 run used 10,000 steps and about 25 minutes per fold). ENVI was run on fewer repeats and fewer steps than the other models and its numbers should be read as a lower bound.

**Mouse brain**

| method | repeats | within sample | LOSO | seconds per fit |
|---|---|---|---|---|
| DM head | 0,1,2,3,4 | 30% (0.21) | 40% (0.24) |  |
| MLP (MSE) | 0,1,2,3,4 | 28% (0.18) | 34% (0.20) | 2 |
| multinomial head | 0,1,2,3,4 | 31% (0.20) | 35% (0.22) | 1 |
| ridge | 0,1,2,3,4 | 24% (0.21) | 37% (0.25) | 1 |
| ENVI latent + ridge | 0,1 | -24% (-0.00) | -31% (-0.00) | 384 |
| kNN regression | 0,1,2,3,4 | 27% (0.19) | 39% (0.23) | 1 |
| Tangram-style mapping | 0,1,2,3,4 | 9% (0.19) | 13% (0.22) | 7 |
| subtype-mean floor | 0,1,2,3,4 | -8% (nan) | -7% (nan) | 0 |
| DM head, repeats 0,1 (as ENVI) | 0,1 | 33% (0.21) | 39% (0.23) |  |

**CosMx NSCLC**

| method | repeats | within sample | LOSO | seconds per fit |
|---|---|---|---|---|
| DM head | 0,1,2,3,4 | 34% (0.29) | -16% (0.23) |  |
| MLP (MSE) | 0,1,2,3,4 | 30% (0.26) | -21% (0.22) | 2 |
| multinomial head | 0,1,2,3,4 | 32% (0.28) | -19% (0.23) | 2 |
| ridge | 0,1,2,3,4 | 36% (0.30) | -10% (0.24) | 29 |
| ENVI latent + ridge | 0 | 27% (0.28) | -12% (0.21) | 405 |
| kNN regression | 0,1,2,3,4 | 28% (0.25) | -34% (0.18) | 55 |
| Tangram-style mapping | 0,1 | 0% (0.22) | -48% (0.15) | 39 |
| subtype-mean floor | 0,1,2,3,4 | 11% (0.18) | -43% (0.12) | 0 |
| DM head, repeats 0 (as ENVI) | 0 | 27% (0.28) | -15% (0.23) |  |
| DM head, repeats 0,1 (as Tangram-style) | 0,1 | 32% (0.29) | -14% (0.24) |  |

**GBM, SNU21 (earlier runs)**

| method | within sample | LOSO |
|---|---|---|
| DM head | 85% | 63% |
| MLP (MSE) | 80% |  |
| multinomial head | 82% |  |
| ridge | 77% |  |
| ENVI latent + ridge | 78% |  |
| kNN regression | 71% | 34% |
| Tangram-style mapping | 36% |  |
| subtype-mean floor | -1% | -20% |

**Does the ordering DM > MLP > ridge ~ ENVI latent > kNN > Tangram > floor hold, and does any baseline transfer better than the DM head?**

* **GBM (SNU21, earlier runs):** yes, approximately: DM 85% > multinomial 82% > MLP 80% > ENVI latent 78% > ridge 77% > kNN 71% > Tangram 36% > floor -1%; across patients only DM, kNN and the floor were run, and the DM head is best.
* **NSCLC: no.** Within slide ridge is slightly ahead of the DM head (36% against 34%), then multinomial 32%, MLP 30%, kNN 28%, floor 11%, Tangram 0%; ENVI latent (repeat 0) 27% equals the DM head on the same repeat (27%). Across patients every method is below zero; ridge (-10%) and the ENVI latent (-12% against -15% for the DM head on the same repeat) lose a few points less than the DM head (-16%), so two baselines transfer slightly better, but none transfers: nothing is above the floor of zero in the mean.
* **Brain: partly.** DM 30% and multinomial 31% lead within section, then MLP 28%, kNN 27%, ridge 24%; ENVI latent is negative (-24%), below the floor (-8%), and Tangram is 9%. Across animals the DM head is best (40%) with kNN (39%) and ridge (37%) close behind, so no baseline transfers better than the DM head; kNN ties it. DM > MLP holds in both settings, ridge above kNN does not, and ENVI latent as run here fails (spatial-only, 2,000 steps).
* In all three datasets the count likelihood (DM, multinomial) is at or above the MSE MLP within sample (34% against 30% in NSCLC, 30% against 28% in brain, 85% against 80% in GBM) and the Tangram-style mapping is among the weakest models (only the floor, and in brain also ENVI, are lower), but the differences among the top models in NSCLC and brain are within the spread over slides (ranges in the tables), so only the large gaps (Tangram, floor, ENVI in brain) are clear.


Combined figure: `external_baselines.png` (GBM SNU21, NSCLC, brain; within and LOSO bars per method).

Nicheformer embeddings with a DM head and LUNA-derived composition: not run (no GPU time was granted). Public dissociated sets for ENVI (Allen 10x for the brain regions, a public lung tumor atlas for NSCLC): not used; not attempted beyond the decision above.

## 5. Caveats
* Brain within-section training sets are about 1,100 focal cells; NSCLC slides have 2,600 to 21,000; GBM 20,000 and more. Pooling slides of a patient did not change the picture, but different focal-class sizes remain a confound across datasets.
* Brain labels are transferred taxonomy labels, NSCLC labels are the authors' own; the label sets, cell densities and neighbor-type numbers differ across datasets, so fractions of the ceiling are comparable in construction, not in difficulty.
* Tangram is a re-implementation of the objective, not the package; ENVI is spatial-only with few steps and repeats.
* The three-row summary averages over patients or animals; only 2 animals and 5 patients are available.

## 6. Additions: breast (Janesick et al. 2023) and a predictability diagnostic

### 6.1 Breast, 10x Xenium Rep1 and scFFPE-seq
Notebook `breast/breast_pipeline.ipynb`, files `breast/results_breast_*.csv`, figure `breast/breast_summary.png`, mapping `breast/breast_label_mapping.csv`. Data: Xenium FFPE Human Breast Cancer Rep1 (167,780 cells, 313 genes; 10x CDN), the supervised labels of the paper (GEO GSE243280, 20 labels), scFFPE-seq of the same block (GEO GSE243275, GSM7782698, raw barcode matrix, cells called at 2,000 UMI or more: 17,983). Focal class myeloid (Macrophages_1 and _2, IRF7+ and LAMP3+ DCs; 13,590 cells, median 124 panel transcripts per cell), 9 coarse types, edge cap 50 um, mean degree 5.89, ceiling 0.55.

Within sample (block holdout, five repeats), fraction of the ceiling (Spearman): DM head 64% (0.41), ridge 55% (0.39), kNN 55% (0.37), subtype-mean floor 2%. The DM head leads ridge and kNN by 9 points here.

**Transfer to the scFFPE-seq cells.** The scFFPE barcodes have no public labels, so 1,692 myeloid cells were picked by label transfer from the Xenium cells (kNN in 30 principal components of the 313 genes, at least 60% myeloid neighbors; 1,339 Macrophages_1, 195 Macrophages_2, 131 IRF7+ DCs, 27 LAMP3+ DCs), which is circular for cell-type claims and only selects the cells. The DM head with the MMD term (lambda = 1) against the Xenium focal cells gives a Wasserstein-1 distance to the measured Xenium composition of 0.338 within matched (transferred) subtypes and 0.330 over all cells (sd units), against 0.387 and 0.375 without alignment, and the DM flag (threshold flagging 10% of validation cells) marks 17% of the scFFPE myeloid cells with the alignment (held-out Xenium 10%) against 35% without it. So alignment lowers the distance by about 0.05 and halves the flag rate, but 17% flagged against the 10% expected still says the scFFPE cells are out of distribution for a part of the population. Caveat: one section, one scFFPE sample, selection of myeloid cells by transfer, and no scFFPE labels to check subtypes.

**Datasets side by side**

|  | GBM (4 patients) | NSCLC (5 patients) | brain (2 animals) | breast (1 section) |
|---|---|---|---|---|
| within-sample DM | 79% (76% to 85%) | 33% (11% to 47%) | 30% (30% to 30%) | 64% (60% to 67% over 5 repeats) |
| leave one patient out, DM | 41% (17% to 63%) | -19% (-39% to -1%) | 40% (39% to 41%) | not possible (one section) |
| LOSO with oracle context | 71% (55% to 89%) | 42% (26% to 59%) | 62% (62% to 62%) | not possible (one section) |

### 6.2 Predictability diagnostic
Median panel counts per focal cell, panel size, fraction of panel genes that are markers of the neighbor types (rule: at least 20% of a type's cells express the gene and its mean normalized expression is at least 2 times that of the other labelled cells; same rule everywhere; computed on up to 60,000 labelled cells per dataset), and the within-sample DM fraction (`predictability_diagnostic.csv`, `predictability_diagnostic.ipynb`):

| dataset | focal | samples | panel genes | median counts per focal cell | n_types | marker genes | within-sample DM |
|---|---|---|---|---|---|---|---|
| GBM (Xenium) | myeloid | 4 | 347 | 284 | 11 | 270 (78%) | 79% |
| NSCLC (CosMx) | myeloid | 8 | 960 | 211 | 9 | 311 (32%) | 34% |
| brain (MERFISH) | microglia | 4 | 1122 | 178 | 10 | 605 (54%) | 30% |
| breast (Xenium Rep1) | myeloid | 1 | 313 | 124 | 9 | 209 (67%) | 64% |

**One sentence.** Within-sample accuracy follows the share of panel genes that mark the composition types (Spearman across the four datasets 0.8; GBM 78%, breast 67%, brain 54%, NSCLC 32%) better than it follows the counts per cell (0.4; breast has the fewest counts and the second-best accuracy), with the brain the one dataset off the line (its marker share ranks third, its accuracy last, and it has about 1,100 focal training cells per section). With four datasets this is a pattern to look at, not a result: the marker rule is data-driven, the label sets differ, and the focal classes differ.
