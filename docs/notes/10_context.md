# STEP 10 report (running log)

**Origin.** TA meeting. The TA's hypothesis: a model that learns the relation between the expression graph and the spatial graph transfers across patients better than the per-cell DM head. This block tests it. The DM head of STEP9 is the baseline everywhere. The deciding metric is leave-one-patient-out (LOPO) fraction of each patient's own block ceiling (R2 over the split-half ceiling, `ceiling.json`), same folds (block holdout, five repeats), mean of five repeats. Executed notebooks are in `experiments/10_context/`, one commit per item.

**Baseline (R1, DM head, Delaunay-50 composition, 347 genes):** within-patient fraction 77%, 85%, 79%, 76% and LOPO fraction 17%, 63%, 30%, 54% for SNU18, SNU21, SNU25, SNU33; LOPO Spearman 0.33, 0.38, 0.33, 0.46.

**Alignment is not free (relevant to G1).** In D5 (STEP9) Harmony across the four patients on 50 PCs of the 347 genes, followed by the DM head, lowered LOPO accuracy by 11 to 22 points in every patient (patient separability in the embedding fell from AUC 0.99 to 0.80, but the composition signal fell with it). Any G1 or G2 result built on a Harmony space has to be read against that.

**Shared machine.** The COMS 4762 project also uses the VM. Before the single VM run of this block `top` was checked (idle, no other job) and one export script was run (`src/44_export_step10.py`: true 100 um regional composition for the myeloid cells, all-cell expression, labels and Delaunay-50 edges for all four patients; its checks pass: normalized expression equals `xenium_expr.npy` to 1e-6, Delaunay-50 counts rebuilt from the edges equal `xenium_neighbor_counts.npy` exactly, holdouts equal `xenium_meta.csv`). The VM was stopped afterwards.

## G0. Multi-resolution oracle test (LEAKED; kept only as the explanation for G0b)

**Status: leaked.** The 100 um region of G0 contained the cell's own Delaunay-50 neighbors, which are what the head is scored on, so the input partly held the answer (SNU21 reached 105% of its ceiling, above what the ceiling allows). Do not read the numbers below as evidence about tissue context; see G0b.

The DM head of R1 (same architecture, training, folds, seeds, pooled-training input scaling) with two extra input groups next to the 347 genes: the **true regional composition** (fractions of the 11 labeled types among all cells within 100 um of the cell, the cell excluded, from the all-cell graph) and the **patient's type frequencies** (share of each type among the labeled cells of the section). Both are oracle inputs computed from the unseen patient's own tissue labels, and the 100 um region contains the cell's Delaunay-50 neighbors that form the target, so this is an upper bound on what context can give, not a deployable model. Two ablations: regional composition only, and type frequencies only (`g0_oracle_context.ipynb`, `results_g0.csv`, `results_g0_table.csv`). Cells show within-patient / LOPO fraction of the patient's ceiling.

| unseen patient | R1 within | R1 LOPO | G0 regional + frequencies | regional only | frequencies only | Spearman LOPO (R1 / G0) |
|---|---|---|---|---|---|---|
| SNU18 | 77% | 17% | 94% / 82% | 94% / 83% | 77% / 7% | 0.33 / 0.43 |
| SNU21 | 85% | 63% | 110% / 105% | 109% / 107% | 86% / 66% | 0.38 / 0.44 |
| SNU25 | 79% | 30% | 117% / 92% | 117% / 103% | 80% / 1% | 0.33 / 0.41 |
| SNU33 | 76% | 54% | 91% / 80% | 91% / 84% | 76% / 30% | 0.46 / 0.51 |

**One sentence.** With the true 100 um regional composition supplied, SNU18's LOPO goes from 17% to 82% of its ceiling, a 65-point gain that is larger than the whole 60-point R1 gap, so the cross-patient problem is missing tissue context and not something else; the context still leaves a 12-point gap between within-patient and LOPO for SNU18.

Reading notes. (1) The regional composition does all the work: regional only is as good as regional plus frequencies (SNU18 83%), and type frequencies alone do not help and hurt in three of four patients (SNU18 7%, SNU25 1%, SNU33 30%), most likely because three training vectors let the network identify the patient. (2) Fractions above 100% (within-patient 110% for SNU21 and 117% for SNU25) are a sign of the oracle: a split-half ceiling is the reliability of the target given sampling noise, and an input that contains the neighbors themselves can exceed it. Numbers from this arm are therefore a statement about context, not about expression.

## G0b. Multi-resolution context without the neighbor leak

Same DM head, folds, seeds, scaling and scoring as R1. The context inputs are computed on the patient's all-cell Delaunay-50 graph (all cell types) and exclude the cell and its **1-hop and 2-hop Delaunay neighbors**: **annulus 100** = fractions of the 11 labeled types among cells within 100 um after that exclusion (mean 18.8 cells excluded in SNU18); **ring 100-200** = fractions among cells at 100 to 200 um. No type frequencies. These are still oracle inputs (true labels of the unseen patient's surrounding tissue), so the result is an upper bound on what unseen-patient context could give. Notebook `g0b_context_annulus.ipynb`, `results_g0b.csv`, `results_g0b_table.csv`.

| unseen patient | R1 LOPO | annulus 100 | ring 100-200 | both | Spearman LOPO (R1 / both) |
|---|---|---|---|---|---|
| SNU18 | 17% | 48% | 39% | 55% | 0.33 / 0.40 |
| SNU21 | 63% | 88% | 86% | 90% | 0.38 / 0.41 |
| SNU25 | 30% | 65% | 62% | 71% | 0.33 / 0.37 |
| SNU33 | 54% | 73% | 66% | 73% | 0.46 / 0.49 |

Within-patient with both rings: 85% / 96% / 95% / 86% (SNU18 / SNU21 / SNU25 / SNU33; R1: 77 / 85 / 79 / 76%).

**One sentence.** With the leak removed, SNU18's LOPO goes from 17% to 48% with the annulus alone, 39% with the 100 to 200 um ring alone and 55% with both, so true tissue context beyond the immediate neighbors closes about 64% of SNU18's R1 gap but not all of it (G0's 82% was inflated by the leak).

Leak check. The largest mean fraction of ceiling over variants, settings and patients is 96%, below 100%. Single repeats can still exceed 100% (largest 106%; 11 of 60 repeat rows, all in SNU21 and SNU25) because the ceiling is a split-half estimate with its own noise; it is not a leak signature, since the means stay under 100%. Caveat: the annulus still carries spatial autocorrelation from cells 3 or more hops away, which is the intended context and not the target.

## G0c. Estimated context instead of the oracle rings

Nested LOPO so that nothing of the unseen patient's labels is used: the training patients' context is also estimated (by heads trained on the other two training patients), the unseen patient's by heads trained on all three. Local model = the G0b/R1 DM head with the context inputs added, same folds, seeds, scaling, scoring. Notebook `g0c_estimated_context.ipynb`; `results_g0c*.csv`. (i) two extra DM heads predict the annulus-100 and ring 100-200 counts from expression. (ii) the R1-type local head's predictions are averaged over each unseen cell's k nearest cells in the Harmony space (one global Harmony run, 50 PCs, batch = patient; neighbors within the patient; the vector is the immediate-neighbor composition smoothed over expression neighbors, not the annulus).

| unseen patient | R1 LOPO | G0b oracle (both rings) | (i) predicted rings | (ii) k = 30 | (ii) k = 100 | (ii) k = 30 and 100 |
|---|---|---|---|---|---|---|
| SNU18 | 17% | 55% | 20% | 14% | 14% | 18% |
| SNU21 | 63% | 90% | 60% | 61% | 62% | 63% |
| SNU25 | 30% | 71% | 29% | 29% | 28% | 27% |
| SNU33 | 54% | 73% | 53% | 54% | 54% | 54% |

Ring-prediction quality, LOPO, on the held-out blocks (fraction of the ring's own split-half ceiling; Spearman; the ceilings themselves):

| unseen patient | annulus 100 | ring 100-200 | Spearman (annulus / ring) | ceiling (annulus / ring) |
|---|---|---|---|---|
| SNU18 | -26% | -39% | 0.38 / 0.41 | 0.91 / 0.96 |
| SNU21 | 5% | -13% | 0.35 / 0.34 | 0.82 / 0.94 |
| SNU25 | -55% | -95% | 0.28 / 0.29 | 0.74 / 0.88 |
| SNU33 | 21% | 5% | 0.47 / 0.39 | 0.95 / 0.98 |

**One sentence.** Essentially none of the oracle gain survives without labels: with predicted rings SNU18 goes from 17% to 20% (oracle 55%) and the transductive smoothing does not help either (14% at k = 30, 14% at k = 100), and every patient stays within 3 points of R1 in every variant (SNU21 loses 3 points with predicted rings).

Why. Expression predicts the *order* of the ring compositions across cells only weakly (Spearman 0.28 to 0.47) and, across patients, with the wrong levels: the R2 is below zero for the 100 to 200 um ring in three of four patients and for the annulus in two of four (fraction of ceiling -55% to 21% for the annulus, -95% to 5% for the 100 to 200 um ring), so the predicted context carries no more than the expression the model already has. The oracle gain in G0b therefore comes from information in the unseen patient's tissue labels that expression does not provide across patients. Caveat: the ring heads were trained with one seed, and the ceiling uses a random split of the ring members, as defined above.

## G1. Coupling plus transductive graph convolution (pseudo-labelling by coupling)

Method, stated plainly: G1 is **pseudo-labelling by coupling**. (a) Harmony on 50 PCs of the 347 genes gives a shared space (in STEP9 D5 Harmony followed by the DM head lowered LOPO accuracy by 11 to 22 points, so alignment is not free). (b) Entropic OT with no structure term (alpha = 0) couples each target cell to training Xenium cells (8,000 sampled reference cells, chunks of 2,000 target cells, cost = squared distance divided by its mean); balanced (entropy 0.1) and unbalanced (entropy 0.03, marginal penalty 1.0) variants; each target cell inherits the coupled composition. (c) A two-layer GCN (128 hidden, 400 epochs, learning rate 0.003) is trained with the DM loss on the target population's own expression kNN graph (k = 15) to predict the inherited compositions, transductively on the target only. (d) Both the coupling (pseudo-label quality) and the GCN (final quality) are scored against the measured composition. Settings were chosen on an inner split of SNU21's training blocks (`g1_dev.py`), not on scored cells. Notebook `g1_coupling_gcn.ipynb`, `results_g1.csv`, `results_g1_table.csv`. Within patient: reference = training-block cells, target = held-out-block cells with positions stripped. LOPO: reference = three patients, target = the whole unseen patient (one global Harmony run).

Fraction of the patient's own block ceiling, mean of five repeats (pseudo-label quality = coupling columns; final quality = GCN columns):

Within patient.

| patient | DM head (R1) | balanced coupling | balanced GCN | unbalanced coupling | unbalanced GCN |
|---|---|---|---|---|---|
| SNU18 | 77% | 55% | 51% | 57% | 62% |
| SNU21 | 85% | 45% | 42% | 48% | 56% |
| SNU25 | 79% | 42% | 34% | 44% | 49% |
| SNU33 | 76% | 20% | 18% | 23% | 32% |

Leave one patient out.

| unseen patient | DM head (R1) | balanced coupling | balanced GCN | unbalanced coupling | unbalanced GCN |
|---|---|---|---|---|---|
| SNU18 | 17% | -5% | -7% | -16% | -1% |
| SNU21 | 63% | 1% | -3% | -1% | 12% |
| SNU25 | 30% | -24% | -27% | -34% | -10% |
| SNU33 | 54% | 12% | 8% | 16% | 19% |

Result. G1 does not beat the DM head in any patient, within patient or LOPO. Within patient the best variant (unbalanced coupling then GCN) reaches 62%, 56%, 49% and 32% against 77%, 85%, 79% and 76% for the DM head, and the GCN adds 5 to 9 points over its own pseudo-labels only with the unbalanced coupling (it lowers the balanced one). In LOPO the coupling carries almost no composition signal (every variant lies between -34% and 19%; the best is SNU33 with the unbalanced GCN); the DM head's LOPO is higher in all four patients (17, 63, 30, 54%). So the pseudo-labels are the bottleneck, not the graph step. The STEP6 MMD-feature arm was not run, as agreed: G1 with Harmony did not beat the DM head on any LOPO patient. Caveats: one hyperparameter setting tuned on SNU21 only; the reference was a random 8,000-cell subsample; the standard deviation over repeats is 0.07 to 0.36 (`results_g1.csv`).

## G4. Affinity-availability DM (FAILED)

**Status: failed.** With the true patient frequencies as pi it is worse than R1 in all four patients. The explanation is SNU33: its availability of neoplastic cells is 0.71 of all labeled cells, but only 0.12 of its myeloid cells' measured neighbors are neoplastic, so type frequency (availability) is not contact frequency, and the model that multiplies affinities by availability is pushed to a wrong level (SNU33 -110% of ceiling against 54% for R1). The transductive pi estimate also collapses (see below).

Model: DM mean = softmax(log a(x) + log pi), a(x) the network output (11 affinities), pi the patient's type frequencies (all labeled cells, held fixed), concentration from a twelfth output; training patients use their own pi. Same architecture body, loss, early stopping, folds, seeds and scoring as R1. Notebooks `g4_affinity_availability.ipynb`, `g4_scrna.ipynb`, `g4_snu21_affinity.ipynb`; code `g4_lib.py`.

**LOPO**, fraction of the unseen patient's ceiling. pi for the unseen patient from its labels (oracle), transductive (labels unused), or the training patients' mean (control). Transductive estimate: iterate pi <- mean over the unseen patient's myeloid cells of softmax(log a + log pi), started at the training mean, until the mean predicted composition equals pi.

| unseen patient | R1 | G4, pi from labels | G4, control (training mean pi) | G4, transductive pi | neoplastic share, true / estimated |
|---|---|---|---|---|---|
| SNU18 | 17% | 2% | -4% | -371% | 0.28 / 0.05 |
| SNU21 | 63% | 26% | 30% | -371% | 0.15 / 0.00 |
| SNU25 | 30% | -58% | -57% | -1120% | 0.13 / 0.00 |
| SNU33 | 54% | -110% | 55% | -234% | 0.71 / 0.00 |

Result: **G4 is worse than R1 in all four patients, even with the true pi.** With pi from labels it reaches 2%, 26%, -58% and -110%; Spearman stays near R1's (0.31 to 0.44 against 0.33 to 0.46), so the ranking of cells is kept and the levels are wrong. The failure is large where the unseen patient's availability is far outside the training range (SNU33: neoplastic share 0.71 against 0.13 to 0.28 in the others; its myeloid cells' measured neighbors are only 12% neoplastic, so availability is not contact frequency there). The **transductive estimate collapses**: the update is a self-reinforcing map and ran to corners (neoplastic share about 0 in all four patients; myeloid share 0.80, 0.41, 0.001, 0.006), its L1 distance to the true frequencies is 1.0 to 1.8 against 0.3 to 1.0 for simply using the training mean, and the scores are far below zero (-1120% to -234%). The fixed point of this iteration is the contact frequency, not the global frequency, and it is not a stable estimator of either. One seed per repeat, five repeats; standard deviation of the labels variant 0.05 to 0.73 (`results_g4_lopo.csv`).

**scRNA**, within matched myeloid subtypes, distance in sd units of the measured Xenium composition (lower is better), same measure as R3, R4b, R4c; scRNA predictions averaged over five fold models trained with the MMD term (lambda = 1):

| patient | R3 aligned DM | R4b scRNA frequencies | R4c Xenium frequencies | G4 pi = Xenium | G4 pi = scRNA | G4 transductive pi |
|---|---|---|---|---|---|---|
| SNU18 | 0.51 | 0.76 | 0.52 | 0.54 | 0.62 | 0.70 |
| SNU21 | 0.71 | 0.87 | 0.73 | 0.68 | 0.69 | 0.82 |
| SNU25 | 0.42 | 0.55 | 0.46 | 0.44 | 0.54 | 0.61 |
| SNU33 | 0.46 | 0.56 | 0.64 | 0.49 | 0.59 | 0.61 |

G4 with the Xenium pi is within 0.04 of the uncorrected R3 model in each patient (better in SNU21 by 0.04, worse by 0.02 in SNU18, SNU25 and SNU33) and against R4c (the same tissue-prior idea on the old model) it is better in SNU21, SNU25 and SNU33 (SNU33 0.49 against 0.64) and worse in SNU18; with the scRNA frequencies it is worse than with the Xenium ones in every patient. The transductive pi is worse than R3 in all four patients (0.61 to 0.82 against 0.42 to 0.72) and than R4c in three; the estimated neoplastic share is 0 in three patients and 0.12 in SNU18, with myeloid share 0.65 to 0.97 (Xenium 0.05 to 0.33). So estimating pi transductively on scRNA does not remove the dissociation bias; it replaces it with the collapse seen in LOPO.

**Interpretable output, SNU21** (`g4_snu21_affinity_by_subtype.csv`, `g4_snu21_affinity_cells.npz`, `g4_snu21_affinity.png`): a model trained on SNU21 alone (blocks of repeat 0, 86% of ceiling within patient) gives each myeloid cell 11 centered log affinities (positive = contacts that type more than its availability predicts). The large macrophage state mac_5_1_2 (29,504 cells) attracts myeloid (1.8), fibroblast (1.3) and lymphoid (1.2) neighbors and avoids neurons (-3.7) and OPC (-2.1); the microglia states attract microglia (mg_1_3 1.8), astrocyte and OPC and avoid fibroblast (mg_1_3 -3.2); dc attracts myeloid, fibroblast and lymphoid. Caveats: one patient, one seed; affinities for very rare types (neurons 2.5%, OPC 0.3% of cells) are weakly determined; since G4 fails across patients, this describes what the model learned in SNU21 and is not a validated result.

## G2. Graph autoencoder for spatial edges (NOT RUN)

Not run, by decision. Reason: G0c showed that the district-scale composition (annulus and ring) cannot be recovered from expression: a DM head trained on the training patients predicts the rings with negative R2 across patients, and averaging local predictions over expression neighbors in the Harmony space does not help. G1 confirmed this for the coupling route (pseudo-labels from optimal transport carry no cross-patient composition signal). A graph autoencoder for spatial edges (inductive encoder on expression plus the mean of expression-kNN neighbors, decoder scoring pairs of cells) sees the same inputs, expression and the feature graph, so there is no information it could use that G0c and G1 did not already have. The library `g2_lib.py` was written and not run, and no result is reported for it. The planned design followed CellContrast and scHolography for pairing cells from expression and the graph autoencoder of Kipf and Welling (2016) for the encoder and decoder. G3 (coordinate regression) was not run either.

## G0d. Rings from sparse labels

Notebook `g0d_sparse_labels.ipynb`, `results_g0d*.csv`. A random subset of the unseen patient's cells (all types) is treated as labelled at 10%, 3% and 1%, five independent draws each (draw d goes with fold repeat d); the 50 to 100 um annulus (excluding the cell's 1-hop and 2-hop Delaunay neighbors) and the 100 to 200 um ring are computed from the labelled cells only (empty ring = zeros) and fed with the 347 genes to the G0b DM head. Training patients get rings from their own random subsets at the same rate, so training and test inputs carry the same noise. 100% labelled is a reference with the same narrower annulus (G0b's annulus is everything within 100 um after the hop exclusion). LOPO fraction of the unseen patient's ceiling:

| unseen patient | R1 | G0b (all labels) | G0d 100% | G0d 10% | G0d 3% | G0d 1% |
|---|---|---|---|---|---|---|
| SNU18 | 17% | 55% | 55% | 38% | 28% | 22% |
| SNU21 | 63% | 90% | 89% | 80% | 74% | 67% |
| SNU25 | 30% | 71% | 68% | 56% | 43% | 37% |
| SNU33 | 54% | 73% | 72% | 66% | 61% | 57% |

Labelled cells per myeloid cell, mean over patients: annulus 9.3, ring 36 at 10%; annulus 2.8, ring 11 at 3%; annulus 0.9, ring 3.6 at 1% (empty annulus for 44% of cells at 1%). The gain falls smoothly with the labelled fraction and does not vanish at 1% (every patient stays above R1). The one-sentence answer is in the closing section below.

## M1. Multinomial head against MSE and DM (SNU21, rung-2 folds)

Same MLP (347-256-128-11), softmax output, loss = negative multinomial log-likelihood of the observed neighbor counts; same data, folds, paired draws, 1,000-cell validation set and early stopping as STEP9 rungs 2 and 2b; n = 1000 and all, block and random holdout, five repeats. The DM column is retrained with identical code and reproduces the stored STEP9 DM exactly (mean absolute difference 0.000 in fraction of ceiling and in NLL). Notebook `m1_multinomial_head.ipynb`, `results_m1*.csv`.

| holdout | n | MSE | multinomial | DM | multinomial minus DM (points) | NLL multinomial / DM (nats per cell) | folds multinomial higher |
|---|---|---|---|---|---|---|---|
| block | 1000 | 48% | 57% | 64% | -6.9 | 5.11 / 4.99 | 0 of 5 |
| block | all | 80% | 82% | 85% | -3.0 | 4.71 / 4.66 | 0 of 5 |
| random | 1000 | 58% | 66% | 72% | -6.7 | 5.04 / 4.95 | 0 of 5 |
| random | all | 87% | 90% | 91% | -1.7 | 4.62 / 4.59 | 0 of 5 |

Fraction of the split-half ceiling; mean over five folds. The multinomial beats the MSE head in every setting (by 8 to 9 points at n = 1000, about 2 at n = all) and loses to the DM in every setting and every fold (0 of 20 folds higher). It does **not** match the DM within one point; the smallest gap is 1.7 points (random holdout, n = all), the largest 6.9 (block, n = 1000). Held-out NLL is lower for the DM in every setting (it is the richer likelihood; 0.02 to 0.13 nats per cell).

**Fitted DM concentration sums** (A = sum of alpha over held-out cells; (N + A)/(1 + A) is the DM variance inflation over a multinomial at N labeled neighbors, shown at N = 6):

| holdout | n | median A (quartiles) | smallest A | overdispersion at N = 6 (median) |
|---|---|---|---|---|
| block | 1000 | 9.7 (8.6 to 10.8) | 5.7 | 1.47 |
| block | all | 25.4 (20.7 to 29.7) | 6.9 | 1.19 |
| random | 1000 | 10.0 (8.8 to 11.3) | 5.8 | 1.46 |
| random | all | 26.2 (21.6 to 30.9) | 6.5 | 1.18 |

The sums are small, not large: median 10 at n = 1000 and 25 at n = all, no cell above 100 (at most 0.1% above 50), so the DM is clearly overdispersed relative to a multinomial (variance 1.2 to 1.5 times at N = 6) and is **not collapsing to a multinomial**. Why the DM gives better point predictions was not tested here; the observation is that the extra likelihood flexibility is used.

**Abstention test** (block holdout, 10 paired settings; score = log likelihood at the model's own expected counts at N0 = 6; selective R2 of the retained cells):

| n | retained | MSE predictor, DM score | MSE predictor, multinomial score | DM own predictions, DM score | multinomial own predictions, multinomial score |
|---|---|---|---|---|---|
| 1000 | 70% | 19% | 20% | 27% | 23% |
| 1000 | 90% | 19% | 19% | 26% | 22% |
| all | 70% | 32% | 34% | 34% | 34% |
| all | 90% | 31% | 31% | 34% | 32% |

With the **same predictor** the two scores are indistinguishable: the paired difference is at most 1.6 points of selective R2 and its sign changes across folds (DM higher in 0 to 4 of 5 folds), the Spearman between score and error is 0.25 for both. With **each model's own predictions** the DM is better at n = 1000 (+3.8 and +3.6 points at 70% and 90% retained, 5 of 5 folds), but that gain reflects the DM's better point predictions, not a better ordering of cells. The scores do differ on out-of-distribution cells: at the threshold that flags 10% of validation cells, the DM flags 54% (n = 1000) and 87% (n = all) of the SNU21 scRNA cells against 26% and 54% for the multinomial, with the same flag rate on held-out Xenium (11% against 11%); the DM score is the more sensitive to platform shift.

**Decision.** The rule was: rename to "count likelihood" and make the multinomial the default only if it matches the DM within a point. It does not (DM higher by 1.7 to 6.9 points in every setting), so **the DM stays the default and nothing is renamed**; the DM is kept on accuracy grounds, not on abstention: with the same predictor its likelihood score is **not** measurably better at ordering cells than the multinomial's (at n = all and 70% retained the multinomial score is even 1.6 points higher, in 5 of 5 folds), so had the multinomial matched the DM the abstention test would not have saved the DM. The one thing the DM score does differently is flag more of the scRNA cells. The multinomial is a reasonable cheaper alternative to the MSE head when a count likelihood is wanted without the extra concentration output.

## H1. Environmental axes as context

Notebook `h1_environment_axes.ipynb` (its last cell was re-run from `results_h1.csv` after a pandas merge error; the training cells are unchanged), `results_h1*.csv`. Axes per myeloid cell from its own patient's Xenium section: **hypoxia distance** = log(1 + um to the nearest hypoxic-region cell), where the program score is the mean z-scored log expression of VEGFA, BNIP3, HILPDA and ALDOA (the only four canonical hypoxia genes on the 347-gene panel), smoothed over all cells within 200 um, and the region is the top 10% of cells by smoothed score; **vessel distance** = log(1 + um to the nearest endothelial cell). Both ignore the cell and its 1-hop and 2-hop Delaunay neighbors (no composition leak, as in G0b). **LYNX pseudotime is not included**: it exists only for SNU21, so no leave-one-patient-out is possible, and the per-cell values live on the VM (`results/lynx_snu21_t.parquet`), not in the local copy; it is not computed for the other three patients.

**(a) Predicting each axis from expression, LOPO** (fraction of the axis ceiling; R2 / Spearman; held-out blocks, five repeats):

| unseen patient | hypoxia distance: fraction of ceiling | R2 / Spearman | vessel distance: fraction of ceiling | R2 / Spearman |
|---|---|---|---|---|
| SNU18 | 46% | 0.46 / 0.70 | -135% | -1.03 / 0.20 |
| SNU21 | -35% | -0.35 / 0.35 | -32% | -0.28 / 0.32 |
| SNU25 | 1% | 0.01 / 0.41 | -10% | -0.08 / 0.21 |
| SNU33 | -56% | -0.56 / 0.42 | -28% | -0.23 / 0.20 |

The ceilings (split-half of the reference set, Spearman-Brown) are 1.00 for hypoxia distance (the region is large, so halving it barely changes the distance; this ceiling is uninformative) and 0.74 to 0.87 for vessel distance. Expression predicts the hypoxia axis well in SNU18 (R2 0.46, Spearman 0.70) and poorly or not at all elsewhere (R2 below 0.01 in the other three patients); the vessel axis is not predicted across patients in any (R2 below zero everywhere, Spearman 0.19 to 0.32).

**(b), (c) DM head with the axes as context, LOPO** (fraction of the unseen patient's ceiling; same folds, seeds and scoring as R1 and G0b; (c) is nested as in G0c):

| unseen patient | R1 | G0b (oracle rings) | true hypoxia | true vessel | true both | predicted both |
|---|---|---|---|---|---|---|
| SNU18 | 17% | 55% | 17% | 19% | 18% | 16% |
| SNU21 | 63% | 90% | 63% | 64% | 65% | 65% |
| SNU25 | 30% | 71% | 26% | 31% | 25% | 29% |
| SNU33 | 54% | 73% | 53% | 52% | 54% | 54% |

**One sentence per axis.** *Hypoxia distance:* even the true axis gives no gain across patients (SNU18 17% to 17%, all four patients within 4 points of R1), so a one-number gradient toward hypoxic tissue is not the missing district context, although expression predicts it in SNU18. *Vessel distance:* the true axis adds at most 1 to 2 points (SNU18 19%, SNU25 31% against 30%) and it is not predictable across patients, so it does not transfer either. Predicted axes behave like R1 (within 3 points of it everywhere). Compared with G0b, whose 22 ring fractions lift SNU18 to 55%, two scalar axes carry almost none of the district information. Caveats: the hypoxia score uses four genes; the axes are defined at one scale (200 um smoothing); the axes of neighboring cells include this cell's expression in their smoothing, a minor leak that would make axis prediction easier, not harder.

## H3. Quantile mapping of the predicted rings

Notebook `h3_quantile_mapping.ipynb`, `results_h3*.csv`. G0c (i) predicts the annulus and the 100 to 200 um ring from expression with the right order of cells (Spearman 0.25 to 0.46) and the wrong levels. H3 keeps each type's predicted order and replaces the values by the same within-patient quantile of (a) the pooled true ring distribution of the training patients (no label of the unseen patient) or (b) the unseen patient's own true ring distribution per type (G0e, an oracle at tumor level: the marginal only). The 22 mapped fractions feed the G0b DM head, nested as in G0c; LOPO fraction of the unseen patient's ceiling, five repeats.

| unseen patient | R1 | G0b (oracle rings) | G0c (i) raw predicted | H3 (a) pooled training distribution | H3 (b) unseen patient's true distribution |
|---|---|---|---|---|---|
| SNU18 | 17% | 55% | 20% | 17% | 10% |
| SNU21 | 63% | 90% | 60% | 63% | 62% |
| SNU25 | 30% | 71% | 29% | 33% | 33% |
| SNU33 | 54% | 73% | 53% | 52% | 51% |

**Result.** Quantile mapping does not recover the oracle gain: (a) is within 4 points of R1 in every patient (SNU25 33% against 30% is the largest change), and even (b), which gives each ring type exactly the right distribution for the unseen patient, leaves SNU18 at 10% (R1 17%; G0b 55%). The reason is in the ring quality: the mapped fractions still have negative R2 against the true rings (SNU18 annulus -0.93 for (a) and -0.21 for (b)), because matching the marginal spreads the predictions over the full true variance while their rank correlation with the truth is only 0.25 to 0.46, which costs more squared error than it saves. So the missing ingredient is not the level of the context but the cell-by-cell content of it, which expression does not carry. Caveat: one set of ring heads (one seed); (b) uses the unseen patient's labels in aggregate and is shown only as a bound.

## H2. Multicellular-program context (expression only)

Notebook `h2_multicellular_programs.ipynb`, `results_h2*.csv`. A cNMF-style factorization (NMF, 10 programs, all cell types of the patient, 347 genes, usages normalized per cell) is fitted on the **unseen patient's own cells** (expression only, no labels or positions), its programs are matched to 10 reference programs fitted on cells sampled from the three training patients (Hungarian matching on gene-weight cosine; the matched cosine of the top 5 is 0.55 to 0.85 for the unseen patients, lowest for SNU18 and SNU33), and the 5 reference programs with the largest usage variance are kept; training patients are processed the same way. Control: every patient projected onto the reference programs. DM head with the 5 usages as extra inputs, LOPO, same folds, seeds, scaling, scoring.

| unseen patient | R1 | G0b (oracle rings) | H2 own factorization | H2 projection (control) | Spearman with the true rings, own: max / median abs | projection: max / median abs |
|---|---|---|---|---|---|---|
| SNU18 | 17% | 55% | 17% | 16% | 0.67 / 0.27 | 0.67 / 0.23 |
| SNU21 | 63% | 90% | 54% | 63% | 0.66 / 0.14 | 0.65 / 0.22 |
| SNU25 | 30% | 71% | 27% | 25% | 0.57 / 0.09 | 0.59 / 0.09 |
| SNU33 | 54% | 73% | 53% | 53% | 0.79 / 0.10 | 0.58 / 0.13 |

Spearman is between each of the 5 program usages of the unseen patient's myeloid cells and the 22 true ring fractions (annulus and ring, 11 types; 110 pairs); the maximum is a post-hoc selection among 110 pairs and is shown only to say what the programs can contain, the median is the typical pair.

**Result.** The programs do carry district information inside the patient: the strongest pairs reach |rho| 0.57 to 0.79 (for example a program with the 100 to 200 um oligodendrocyte fraction at 0.67 in SNU18, with the annulus astrocyte fraction at 0.79 in SNU33), and they are largely cell-type and tissue-region programs (oligodendrocyte, neuron, pericyte, astrocyte signals), but the typical pair is weak (median |rho| 0.09 to 0.27). They do **not** give a cross-patient context: the DM head with the loadings is at or below R1 in all four patients (SNU18 17% against 17%, SNU21 54% against 63%), as does the projection control. The relation between a program and the surrounding composition is patient-specific, and the matching of programs across patients is imperfect (mean cosine as low as 0.55), so what the programs encode in one tumor cannot be transferred as a learned mapping from the other three. Caveats: one choice of k (10) and of 5 programs; one seed.

## H4. Hierarchical DM: does the model know that it does not know?

Notebook `h4_hierarchical_dm.ipynb`, `results_h4*.csv`. DM head whose concentration has a patient-level random effect, A_i = exp(log A0(x_i) + z_p), z_p ~ N(0, tau^2), the mean composition independent of z; for the unseen patient z is marginalized over the population prior (64 draws). Plain DM head retrained alongside (same folds, seeds, scaling). LOPO, five repeats, held-out blocks; plain / hierarchical:

| unseen patient | fraction of ceiling | 80% interval width | coverage (nominal 80%) | flag rate (10% on validation) | predictive NLL |
|---|---|---|---|---|---|
| SNU18 | 17% / 21% | 0.163 / 0.166 | 92% / 92% | 13% / 18% | 5.93 / 5.77 |
| SNU21 | 63% / 63% | 0.179 / 0.177 | 95% / 95% | 4% / 5% | 5.09 / 5.07 |
| SNU25 | 30% / 21% | 0.184 / 0.177 | 93% / 92% | 10% / 9% | 6.09 / 6.19 |
| SNU33 | 54% / 53% | 0.201 / 0.197 | 94% / 94% | 49% / 42% | 5.62 / 5.67 |

**Result.** Accuracy stays at R1 within noise (SNU18 21% against 17%; SNU25 21% against 30%, standard deviation over repeats 0.09 to 0.20). **The model does not come to know that it does not know**: the intervals are no wider (SNU18 0.166 against 0.163), the coverage is unchanged, and the flag rate on SNU18 rises only from 13% to 18% (SNU33 falls from 49% to 42%). Predictive NLL is better in SNU18 (5.77 against 5.93) and worse in SNU25 and SNU33. Reasons visible in the fit: the estimated patient effects of the training patients are tiny (|z| at most 0.11, `results_h4_tau.csv`), so the data show no patient-to-patient variation in concentration to carry over to a new patient; tau stays near its starting value (about 0.7) because three patients cannot identify it; and SNU18's failure is a bias in the mean composition, which a concentration effect cannot express. Both models over-cover the nominal 80% (92 to 95%) because the observed fractions are discrete at small N. A patient effect on the mean (not tested) would be the natural next model. Caveat: one seed per repeat, three training patients.

## H4b. Hierarchical DM with a patient effect on the mean (final run)

Notebook `h4b_hierarchical_mean.ipynb`, `results_h4b*.csv`. Same as H4 but the patient effect is a per-type additive shift b_p in logit space on the mean composition, m = softmax(f(x) + b_p), b_p ~ N(0, sigma^2 I) with sigma learned; the concentration has no patient effect; the unseen patient gets the population prior (64 draws of b), the point prediction is the mean over the draws. LOPO, five repeats, held-out blocks; plain DM (R1) / hierarchical:

| unseen patient | fraction of ceiling | 80% interval width | coverage (nominal 80%) | flag rate (10% on validation) | predictive NLL |
|---|---|---|---|---|---|
| SNU18 | 17% / 22% | 0.163 / 0.172 | 92% / 92% | 13% / 21% | 5.93 / 5.78 |
| SNU21 | 63% / 59% | 0.179 / 0.186 | 95% / 95% | 4% / 4% | 5.09 / 5.09 |
| SNU25 | 30% / 20% | 0.184 / 0.185 | 93% / 93% | 10% / 6% | 6.09 / 6.16 |
| SNU33 | 54% / 51% | 0.201 / 0.202 | 94% / 94% | 49% / 43% | 5.62 / 5.67 |

**SNU18.** Accuracy 22% against 17% (standard deviation over repeats 0.09, so not a reliable gain); the 80% interval is 0.172 wide against 0.163 (+6%) with the same coverage (92% against 92%); the flag rate rises from 13% to 21%. In the other patients accuracy is at or below R1 (59% against 63%, 20% against 30%, 51% against 54%). The learned sigma is about 0.32 and the fitted shifts of the training patients have norm 0.29 over 11 types (small). **Verdict:** a patient effect on the mean behaves like the concentration effect of H4: the model is somewhat more cautious on SNU18 (flag rate +9 points) but the intervals do not widen in a way that reflects a 60-point loss, and the coverage is unchanged, so it still does not know that it does not know. Three training patients cannot teach a population prior over patient shifts.

## G0e. Tumor-level context distribution (oracle)

Notebook `g0e_tumor_level_context.ipynb`, `results_g0e*.csv`. The G0b model (each cell's true annulus and ring as inputs, trained on the three training patients) is evaluated on the unseen patient with the cell's own context replaced by **K = 50 independent draws** of a 22-vector from the unseen patient's own empirical distribution of true ring vectors (random myeloid cells of that patient, unrelated to the test cell); the 50 predicted compositions are averaged. It is an oracle at tumor level (the unseen patient's labels in aggregate, not cell by cell). Control: the same with draws from the pooled training patients. LOPO fraction of the unseen patient's ceiling, five repeats:

| unseen patient | R1 | own true rings (G0b) | G0e, unseen patient's distribution | control, training patients' distribution |
|---|---|---|---|---|
| SNU18 | 17% | 55% | 28% | 19% |
| SNU21 | 63% | 90% | 63% | 50% |
| SNU25 | 30% | 71% | 50% | 34% |
| SNU33 | 54% | 73% | 40% | 40% |

**Result.** Knowing only the tumor-level distribution of the context is worth something in two patients and not in the others: against R1 it gives 28% against 17% in SNU18 and 50% against 30% in SNU25, the same in SNU21 (63%) and less in SNU33 (40% against 54%). It beats the control with the wrong distribution by 8, 13, 16 and 0 points (SNU18, SNU21, SNU25, SNU33), so the tumor's own distribution carries information that another tumor's does not, but both are far below the cell-level context (G0b: 55%, 90%, 71%, 73%). Averaging predictions over random contexts also asks a model trained on true per-cell contexts to work on inputs it never saw paired with that cell, which is why SNU33 falls below R1. Caveat: oracle, one trained model per fold.

## Tangram baseline on SNU21

Notebook `tangram_baseline.ipynb`, `results_tangram_*.csv`. A Tangram-style mapping (re-implemented objective: gene-wise and cell-wise cosine similarity plus a uniform-density KL term, Adam, learning rate 0.1, 300 steps; `tangram-sc` itself was not installed, so this is not the package) of query cells onto Xenium reference cells at cell resolution; each query cell inherits the M-weighted composition of the reference cells it maps to. SNU21, rung-2 block folds, 3,000 held-out query cells and 8,000 reference cells per fold (the same 3,000 cells are used for all rows of the first table).

| model | fraction of the SNU21 block ceiling (mean of five folds) | Spearman |
|---|---|---|
| subtype-mean floor | -1% | |
| Tangram-style mapping | 36% (sd 0.12) | 0.34 |
| DM head (STEP9 rung 2b, n = all) | 84% (sd 0.16) | 0.40 |

With the 1,287 SNU21 scRNA cells as the query, mapped to the same reference and averaged over the five folds, the distance to the measured Xenium composition (STEP6 measure, sd units, lower is better) is 0.753 within matched subtypes and 0.492 over all cells, against 0.715 and 0.354 for the aligned DM head (R3), 0.727 and 0.432 for R4c, and 0.874 and 0.831 for R4b. **Verdict:** mapping by expression similarity inherits some composition signal (above the floor, 36% of the ceiling) but is far below the DM head (84%) on held-out Xenium, and on scRNA it is worse than the aligned DM head and than R4c within matched subtypes. Caveats: re-implementation, 300 steps and a 3,000 by 8,000 subsample chosen for cost, one seed per fold, no tuning.

## Not run

* **Nicheformer embeddings:** not run; no GPU time was available (the VM was not started).
* **LYNX pseudotime across patients:** not run; only SNU21 has LYNX output and the per-cell values are on the VM.
* **G2 and G3:** not run, reasons in the G2 section.

**Freeze.** With these runs the experiments of STEP10 are closed; the numbers in this report are traced to files by `verify_numbers.py` (`results/FINAL_TABLE.csv`, untraced numbers in `results/untraced_step8_10.txt`).

## STEP10 closing: one table, one figure, decision

Fraction of each unseen patient's own block ceiling, LOPO, mean of five repeats (Spearman in brackets; same folds and scoring for all rows). G0d rings use a 50 to 100 um annulus and a 100 to 200 um ring from the labelled cells only, training patients at the same labelled rate; G0b uses everything within 100 um (minus the 1-hop and 2-hop neighbors) and the 100 to 200 um ring. G0c (ii) is one fixed variant (k = 30 and 100 together); the other two are within 3 points of R1 as well.

| method | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| R1 DM head, within patient (reference) | 77% | 85% | 79% | 76% |
| R1 DM head, LOPO | 17% (0.33) | 63% (0.38) | 30% (0.33) | 54% (0.46) |
| G0b oracle rings (all labels, upper bound) | 55% (0.40) | 90% (0.41) | 71% (0.37) | 73% (0.49) |
| G0c (i) rings predicted from expression | 20% (0.32) | 60% (0.38) | 29% (0.33) | 53% (0.46) |
| G0c (ii) smoothed over Harmony neighbors, k = 30 and 100 | 18% (0.33) | 63% (0.38) | 27% (0.33) | 54% (0.46) |
| G0d rings from 1% labelled cells | 22% (0.34) | 67% (0.38) | 37% (0.34) | 57% (0.46) |
| G0d rings from 3% labelled cells | 28% (0.35) | 74% (0.39) | 43% (0.34) | 61% (0.47) |
| G0d rings from 10% labelled cells | 38% (0.37) | 80% (0.40) | 56% (0.35) | 66% (0.48) |
| G1 best of four (coupling or GCN, balanced or unbalanced) | -1% (0.31) | 12% (0.32) | -10% (0.27) | 19% (0.40) |
| G4 affinity-availability, true pi | 2% (0.31) | 26% (0.35) | -58% (0.31) | -110% (0.44) |
| H1 true environmental axes (hypoxia and vessel distance) | 18% (0.33) | 65% (0.39) | 25% (0.33) | 54% (0.46) |
| H1 predicted environmental axes | 16% (0.32) | 65% (0.38) | 29% (0.33) | 54% (0.46) |
| H2 multicellular programs (own factorization) | 17% (0.32) | 54% (0.38) | 27% (0.33) | 53% (0.46) |
| H3 (a) predicted rings quantile-mapped to the training distribution | 17% (0.33) | 63% (0.38) | 33% (0.33) | 52% (0.46) |
| H3 (b) predicted rings mapped to the unseen patient's true distribution | 10% (0.33) | 62% (0.38) | 33% (0.34) | 51% (0.45) |
| H4 hierarchical DM (population prior) | 21% (0.33) | 63% (0.38) | 21% (0.33) | 53% (0.46) |
| H4b hierarchical DM, patient shift on the mean | 22% (0.33) | 59% (0.38) | 20% (0.33) | 51% (0.46) |
| G0e tumor-level context distribution (oracle, K = 50 draws) | 28% (0.33) | 63% (0.37) | 50% (0.33) | 40% (0.45) |

![LOPO fraction of ceiling by patient](../../experiments/10_context/step10_summary.png)

Figure: `step10_summary.png`, grouped bars per unseen patient, dashed line = R1 within patient. Table as CSV: `results_step10_summary.csv`.

**One sentence (G0d).** The smallest labelled fraction that keeps most of the oracle gain is 10% of cells: it keeps 54 to 65% of the G0b gain over R1 across the four patients (SNU18 from 17% to 38%), 3% keeps 28 to 39% and 1% keeps 13 to 16%. With 10% labelled, SNU18 recovers 21 of the 60 points between its LOPO and within-patient accuracy, with all labels 37 points. Caveats: the labelled cells are a random subset of the Xenium cells of the same tumor with their true types, so a real sparse survey (other platform, noisier labels, spatial clustering of the sampled cells) is harder than this; the 1% case has no labelled cell in the annulus for a third of SNU18 cells (`results_g0d_labelled_counts.csv`); sd over repeats 0.04 to 0.18.

**Decision.** Which model transfers best across patients? The plain DM head on expression (R1) transfers best of everything that uses only expression; none of the label-free routes closes the SNU18 gap. Expression encodes the niche at the contact scale: within a patient the DM head reaches 76 to 85% of the ceiling for the composition of a cell's immediate neighbors. What fails to transfer to an unseen patient is the district scale, the composition of the tissue a few hundred micrometers around the cell. We can show that this context is the missing ingredient: with the true labels of the rings around each cell, LOPO rises in all four patients (SNU18 from 17% to 55%, SNU25 from 30% to 71%). We can also show that it is not recoverable without spatial labels from the other things we tried: not from expression (G0c (i), predicted rings have negative R2 across patients and give no gain), not from the expression feature graph (G0c (ii) smoothing over Harmony neighbors, and the GCN of G1), not from coupling to training cells (G1: pseudo-labels from optimal transport carry no cross-patient composition signal and are below the DM head in every patient), not from environmental gradients (H1: true hypoxia and vessel distances add at most 2 points), not from programs shared across cell types (H2), not from correcting the levels of predicted rings (H3, even with the unseen patient's true marginals), not from a patient-level uncertainty term (H4: the hierarchical DM keeps R1's accuracy and its intervals and flags barely change), and not from patient-level abundance (type frequencies alone hurt in G0, and the affinity-availability model G4 is worse than R1 even with the true frequencies, because availability is not contact frequency, SNU33: 0.71 neoplastic availability against 0.12 neoplastic contact). Knowing only the distribution of the context of the tumor, without which cell has which context (G0e, an oracle), gives part of the gain in two patients (SNU18 28%, SNU25 50%) and none in the others, and a patient effect on the mean of the DM (H4b) does not help either. It is recoverable from a sparse spatial survey of the same tumor: labelling 10% of cells keeps 54 to 65% of the oracle gain and 3% keeps 28 to 39%. The practical reading for the project is that a dissociated-cell model alone will not carry the district context across patients, and that a small spatial survey of each new tumor is what makes the transfer work. Not tested: LYNX pseudotime across patients (only SNU21 has it), the graph autoencoder (G2) and coordinate regression (G3), skipped for the reason given in the G2 section; real survey data instead of labels subsampled from the same Xenium section.

## Addendum A. Inverted forward model (added after the freeze)

Notebook `inverted_forward_model.ipynb`, `results_inverted*.csv`, figure `inverted_forward_model.png`. The additive ridge of the 4762 project is the forward model x = b0 + sum_k b_k c_k (standardized 347-gene expression of a myeloid cell on its 11 neighbor-type fractions; penalty chosen on 1,000 training cells; residual variance per gene from the training fit). It is inverted with a Dirichlet prior on c (mean = training mean composition, total concentration 2.5 from the method of moments), a Gaussian likelihood, a MAP found by gradient descent in softmax coordinates and the posterior mean from a Laplace approximation (exact Hessian, 400 draws). Fraction of the patient's ceiling, five repeats, same folds and cells as the DM head (R1) and a direct ridge x to c:

Within patient, block holdout.

| patient | DM head | direct ridge | inversion, MAP | inversion, posterior mean | training mean |
|---|---|---|---|---|---|
| SNU18 | 77% | 73% | -29% | -188% | -5% |
| SNU21 | 85% | 75% | -20% | -163% | -11% |
| SNU25 | 79% | 73% | -79% | -66% | -13% |
| SNU33 | 76% | 63% | 29% | -31% | -32% |

Leave one patient out.

| unseen patient | DM head | direct ridge | inversion, MAP | inversion, posterior mean | training mean |
|---|---|---|---|---|---|
| SNU18 | 17% | 14% | -56% | -63% | -38% |
| SNU21 | 63% | 50% | -45% | -86% | -45% |
| SNU25 | 30% | 32% | -97% | -206% | -62% |
| SNU33 | 54% | 43% | -36% | -40% | -24% |

**Result.** The inversion does not work: the posterior mean is below even the training-mean composition in 7 of 8 cases (SNU33 within patient ties with it, -31% against -32%), and the MAP is negative in 7 of 8 cases (SNU33 within patient the exception, 29%). Spearman is lower than the DM head's as well (posterior mean 0.29 against about 0.40). The forward model explains only 4% of held-out expression variance from the true composition within patient and -7% leave one patient out (negative), so expression carries almost no additive signal about composition; the Gaussian likelihood treats the 347 genes as independent given c while their residuals are strongly correlated (cell identity), so it is overconfident and the posterior mean chases noise. Discriminative heads (direct ridge 71% within patient, DM head 79%) are far better. Caveats: one forward model (no subtype term, as specified), one prior, no tempering of the likelihood.
