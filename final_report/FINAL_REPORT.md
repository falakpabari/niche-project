---
title: "What of a niche survives dissociation? Predicting the neighbors of glioblastoma myeloid cells from their own expression, and why it does not transfer to a new patient"
author: "Falak Pabari (solo project), BMCS 4480, Fall 2026"
---

## Abstract

Dissociated single-cell data cover many patients but lose each cell's position, so the tissue context that shapes a cell's state is gone. We ask how much of that context can be recovered from a cell's expression alone. For myeloid cells of a four-patient glioblastoma Xenium atlas, we predict the cell types of its Delaunay neighbors with a Dirichlet-multinomial (DM) head on the 347 panel genes, and score every result as a fraction of a split-half noise ceiling. Within a patient the head reaches 76 to 85% of the ceiling, ahead of kNN regression, ridge regression, optimal transport and a Tangram-style mapping. About half of that signal survives when the genes that mark other cell types are removed, and about three fifths survives when only nuclear transcripts are used. The model transfers to a patient's own scRNA at the level of distributions. It does not transfer to an unseen patient (17, 63, 30 and 54% of the ceiling). The missing piece is district-scale context: true labels of the surrounding tissue raise those numbers to 55, 90, 71 and 73%, and labels for 10% of cells of the new tumor recover most of the gain. No expression-only route we tried replaced it, including context built from the dissociated population with a graph. A preregistered test on a second dataset, human cortex, failed on transfer.

## 1. Introduction and datasets

Myeloid cells in glioblastoma change state with their surroundings: tumor cells, vessels, T cells and other myeloid cells. Spatial platforms such as Xenium measure this directly, but for a few hundred genes and few patients. Most atlases are dissociated scRNA-seq, with the whole transcriptome and many patients but no positions. Methods that separate intrinsic from niche-induced expression inside spatial data (SIMVI [3], NCEM [4]), map dissociated cells onto spatial data (Tangram [8], moscot [6], novoSpaRc [7]) or jointly model both (ENVI [9]) mostly return a position or a latent state. None of them reports the quantity a biologist asks for: which cell types sit next to this cell, with a statement of how much of that is knowable.

We make that the target. For each myeloid cell we predict the counts of its neighbors' cell types, 11 types in all, where neighbors are the cells joined to it in a Delaunay triangulation of the section with edges over 50 µm removed. We score each result as a fraction of a noise ceiling, because a model that beats a baseline says little when the target itself is noisy. The question has three parts. Does expression carry the neighbor composition inside a patient? Does it carry it across platforms, to the same patient's scRNA? Does it carry it across patients?

**Datasets.** The Xenium atlas of Sonpatki et al. [2] (Zenodo 10.5281/zenodo.17622242 and 10.5281/zenodo.18029149; authors' per-cell annotations in record 10.5281/zenodo.21929980) has 729,307 cells from four patients on a 347-gene panel. We use the myeloid and microglia cells: 23,454 (SNU18), 34,321 (SNU21), 44,502 (SNU25) and 20,407 (SNU33). Matched scRNA-seq myeloid cells number 4,657, 1,287, 2,900 and 10,795. For checks outside glioblastoma we used a CosMx lung cancer set (He et al. [10]; 5 patients, 960 genes), a mouse brain MERFISH set (Zhuang ABCA-1 and ABCA-2, Allen Brain Cell Atlas [11]; 1,122 genes) and human cortex MERFISH from SEA-AD (Gabitto et al. [12]; 27 donors, 69 sections, 140 genes, 195,620 microglia).

## 2. Methods and algorithms

**Target and ceiling.** The target of cell *i* is the vector of counts of the labelled types among its Delaunay neighbors. A cell with no labelled neighbor has no composition and would be left out; at the 50 µm cap no myeloid cell of the four patients has degree 0 (degree 1 or 2 for 0.1% to 1.2%), so none is dropped. Each cell's neighbors are split at random into two halves, the correlation *r* between the halves' compositions is Spearman-Brown corrected to 2*r*/(1+*r*), and this is the ceiling: the share of variance a perfect model could explain. The block ceilings are 0.425, 0.411, 0.292 and 0.601 for SNU18, SNU21, SNU25 and SNU33. A resampling estimator gives values 0.02 to 0.03 higher with a correlation of 1.000 across cells, so the split-half ceiling is slightly conservative. Every result is R² divided by the ceiling of the same cells and folds.

**Folds.** Within a patient, a 5 by 5 grid of spatial tiles is laid on the section and tiles are held out until about 20% of cells are held out, so that held-out cells are never next to training cells; this is repeated five times. For a new patient we train on the other three and test on the same held-out cells of the unseen patient, five repeats (leave one patient out, LOPO).

**DM head.** The input is log1p(count / total × 10⁴) over the 347 genes, standardized with the training mean and standard deviation (clipped at 10). A network with two hidden layers (256 and 128, ReLU, dropout 0.1) outputs 11 positive concentrations α (softplus plus 10⁻⁴). The loss is the negative log likelihood of the neighbor counts under a Dirichlet-multinomial with those α. The prediction is α normalized to sum to one. Training uses Adam (learning rate 5 × 10⁻⁴, weight decay 10⁻⁴), batches of 128, and early stopping on a validation set of training cells. We chose the DM over a multinomial or squared error because neighbor counts are overdispersed: the variance of the counts is 1.35 to 1.99 times the multinomial value within a cell subtype, and 1.12 to 1.38 times around the model's own prediction (p = 0.002 in every case, the floor of a 500-draw simulation). At n = 1000 training cells the fractions of the ceiling are 48% (squared error), 57% (multinomial) and 64% (DM).

**Baselines.** The subtype-mean floor (predict each cell's subtype average composition); kNN regression; ridge regression; an MLP trained with squared error; ENVI [9] with a ridge head; a Tangram-style mapping [8] (our re-implementation of its objective; the package was not installed); optimal transport with tissue geometry (fused Gromov-Wasserstein through moscot's solver [6]); and a coupling plus graph network, which gave labels to cells through a transport plan.

**Platform transfer.** For a patient's scRNA cells we predict compositions with the model trained on that patient's Xenium cells. Because the platforms differ, we add a maximum-mean-discrepancy (MMD) term [13] between hidden features of Xenium and scRNA cells. Agreement is the one-dimensional Wasserstein distance between predicted scRNA compositions and true held-out Xenium compositions, in standard deviation units, averaged over types and over matched cell subtypes. A cell is flagged when its own DM likelihood falls below the 10th percentile of validation cells.

**Context.** The district scale is a ring from 50 to 100 µm and a ring from 100 to 200 µm around the cell, with the one-hop and two-hop neighbors excluded. A context model receives the type composition of these rings as extra input. "True-label context" uses all labels; "labelled-survey context" uses labels of a random 10%, 3% or 1% of cells of the same section. Estimated context came from predicted rings, smoothing over expression neighbors in a Harmony space [14], environmental axes, multicellular programs, a hierarchical DM with patient effects, and a coupling.

**Context from the dissociated population.** Each variant gives the head what the cell's expression neighbors express. The graph is a 15 or 50 nearest-neighbor graph in a 50-component expression space, built inside the training cells, and at test time inside the target population (the held-out tiles, the unseen patient, or the scRNA cells), with no position and no label. Variant a concatenates the mean expression of the k neighbors to the cell's own. Variant b puts one GraphSAGE layer [15] in front of the head and trains it end to end. Variant c is variant b with the graph built in the Harmony-corrected space.

**Checks of the assumptions.** (i) Gene sets: we retrained on the 63 state genes only, on the 284 genes that mark other cell types, and on response programs, the latter excluding any other type's markers. (ii) Nuclear counts: we rebuilt SNU21 expression from transcripts flagged as overlapping the nucleus (qv ≥ 20) and compared with whole-cell counts thinned at random to each cell's nuclear depth, since nuclei hold 19% of the transcripts. (iii) The neighbor rule: degree counts and cap sensitivity.

## 3. Implementation

All code is Python 3 (PyTorch, scanpy, squidpy, scikit-learn, harmonypy, OTT-JAX, moscot, simvi, scenvi). The pipeline in `src/` builds graphs, targets and ceilings from the Xenium exports; `step8` to `step11` hold the executed notebooks, and each notebook writes the CSV that its table reads. The DM head, folds and scoring live in `experiments/10_context/lopo_lib.py` (shared with `step9`) and `experiments/11_assumptions/common11.py`. A DM head trains in about 3 seconds per fit on CPU, so each table is a few minutes to an hour. SIMVI, used in earlier steps, took 19,116 s for SNU21 on CPU. Compute was a single CPU virtual machine plus a laptop; no GPU was used. Intermediate files carry a hash of the configuration they depend on, and `verify_numbers.py` checks that numbers quoted in text appear in result files. Data are public (Section 1); the README in the submission folder lists every file, the order to run them and the expected outputs.

## 4. Results

**4.1 Within a patient, expression carries the neighbors (Table 2).** The DM head reaches 77, 85, 79 and 76% of the ceiling in SNU18, SNU21, SNU25 and SNU33. In SNU21 it is ahead of every baseline on the same folds: ridge 77%, kNN 71%, an MLP 80%, ENVI with a ridge head 78%, the Tangram-style mapping 36%, the subtype-mean floor at -1%. Optimal transport reached 44 to 60% of the composition ceiling in earlier runs and its structure term added nothing (a positive control that tries to recover position got worse as the structure weight rose), so we report it as a baseline.

**4.2 What the signal is made of.** Three checks bound the claim. With only the 63 state genes the DM head reaches 39% of the ceiling in SNU21 (33% if those genes are renormalized on themselves), against 85% for all 347 genes. With the 284 genes that mark other cell types, it reaches 83%. Response programs built from all panel genes reach 17%, and programs that are not another type's marker reach -8%. So a third to under half of the signal can be read from the cell's own state genes, and the rest cannot be separated here from transcripts that leaked from neighbors. With nucleus-only counts the head reaches 39% (all genes) and 33% (marker genes), against 63% and 58% for whole-cell counts thinned to the same depth. The contact signal survives the removal of cytoplasm and boundary transcripts only in part. We cannot say whether the remainder is leakage of neighbor transcripts into the cytoplasm or the cell's own cytoplasmic RNA.

**4.3 Across platforms, at the level of distributions.** Predicting from scRNA is not accurate cell by cell, but the predicted distribution is close to the measured one once the platforms are aligned (Table 1). Without alignment the flag fires for 67%, 88% and 71% of scRNA cells in SNU18, SNU21 and SNU33, which is a platform shift. After MMD alignment it falls to 18%, 16% and 12%, and stays at 33% in SNU33, where only 53% of scRNA cells belong to a subtype that has Xenium cells. The Tangram-style mapping from expression similarity gives a within-subtype distance of 0.75 in SNU21, against 0.72 for the DM head in the same comparison. Correcting predicted scRNA compositions to the scRNA or Xenium type frequencies made the distance worse in every patient, because dissociation changes which cells survive.

**Table 1. Distance of predicted scRNA composition to Xenium within matched subtypes (sd units, lower is closer), and flag rate on scRNA.**

| patient | no alignment | with MMD | flag rate, none | flag rate, MMD |
|---|---|---|---|---|
| SNU18 | 0.56 | 0.53 | 67% | 18% |
| SNU21 | 0.72 | 0.64 | 88% | 16% |
| SNU25 | 0.57 | 0.45 | 10% | 12% |
| SNU33 | 0.68 | 0.54 | 71% | 33% |

**4.4 Across patients, the head loses most of its accuracy (Table 2, Fig. 1).** For an unseen patient the DM head reaches 17, 63, 30 and 54% of the ceiling, against 77, 85, 79 and 76% within the patient. The loss is not explained by differences in cell-type frequencies, label vocabulary, Harmony correction, a merged vascular label, unlabeled neighbors, relative targets or a hierarchical model with patient effects. What is missing is district-scale context. With true-label rings as input, the unseen-patient scores rise to 55, 90, 71 and 73%. (An early version of this test leaked the answer through overlapping neighborhoods; it is kept in the notebooks only to explain the rerun.) Estimated context does not help: predicted rings 20, 60, 29 and 53%; smoothing over Harmony neighbors 18, 63, 27 and 54%; environmental axes (true hypoxia and vessel distance) 18, 65, 25 and 54%; multicellular programs 17, 54, 27 and 53%; the coupling between -10% and 19%. The tumor-level distribution of types alone helps in two patients (SNU18 28%, SNU25 50%) and hurts in SNU33. Labels from a sparse survey of the same tumor do help: 10% of cells give 38, 80, 56 and 66%, 3% give 28, 74, 43 and 61%, 1% give 22, 67, 37 and 57%.

**Table 2. Fraction of each patient's own ceiling (mean of five repeats).**

| method | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| DM head, within patient | 77% | 85% | 79% | 76% |
| DM head, unseen patient | 17% | 63% | 30% | 54% |
| context predicted from expression (rings) | 20% | 60% | 29% | 53% |
| context from labels of 1% of cells | 22% | 67% | 37% | 57% |
| context from labels of 3% of cells | 28% | 74% | 43% | 61% |
| context from labels of 10% of cells | 38% | 80% | 56% | 66% |
| true-label context (upper bound) | 55% | 90% | 71% | 73% |

![Unseen-patient accuracy by method. Dashed line: the DM head within the patient. Legend key: R1 = DM head; G0b = true-label rings; G0d = labelled-survey rings; G0c = context estimated from expression; G1, G4 = earlier coupling and abundance routes. Source: experiments/10_context/step10_summary.png.](figures/step10_summary.png){width=95%}

**4.5 Context from the dissociated population (Fig. 2, Table 3).** The question is whether population structure on the scRNA side adds context that a single cell does not carry. It adds little. Within a patient the neighbor mean adds 1 to 3 points (better than the plain head in 18 of 20 repeats at k = 50), and one GraphSAGE layer adds under 1. On an unseen patient the neighbor mean helps SNU21 (63 to 69%) and SNU33 (54 to 57%) and does not help SNU18 or SNU25, all far below true-label context (55, 90, 71, 73%). Building the graph in the Harmony space did not change this. The within-subtype distance of predicted scRNA to Xenium did not move reliably: the largest change was a rise in SNU33 from 0.68 to 0.84 for variant c. A function of a cell and the mean of its expression neighbors is close to what variant b computes, so b is near a by construction.

**Table 3. Unseen patient, fraction of ceiling, with the earlier attempts alongside.**

| model | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| plain DM head | 17% | 63% | 30% | 54% |
| a: neighbor mean, k = 15 | 16% | 69% | 28% | 56% |
| a: neighbor mean, k = 50 | 17% | 69% | 29% | 57% |
| b: GraphSAGE | 13% | 65% | 27% | 55% |
| c: GraphSAGE on Harmony graph | 15% | 65% | 29% | 56% |
| rings smoothed over Harmony neighbors | 18% | 63% | 27% | 54% |
| multicellular programs | 17% | 54% | 27% | 53% |
| true-label context (bound) | 55% | 90% | 71% | 73% |

![Context from the dissociated population. Left: unseen patient. Right: distance of predicted scRNA composition to Xenium within subtype. Source: experiments/11_assumptions/fig_3_population_context.png.](figures/fig_3_population_context.png){width=95%}

**4.6 Other datasets.** We tested in advance whether an easier dataset would let transfer hold. The prediction, fixed in a committed file before the download, was that leave-one-donor-out on SEA-AD cortex would lose at most 15 points of ceiling (mean over donors) and that between-donor divergence of neighbor composition would be below the glioblastoma value of 0.079 bits. Divergence was low (0.045 bits) but transfer did not hold: the mean loss was 19 points on the first holdout and 16.5 on a layer-stratified holdout designed afterwards (median 8 and 7), and 8 of 27 donors lost more than 15 points. The first holdout let whole cortical layers fall out of training, so we added the second, which holds out tiles inside each inferred layer band. With the lung and mouse brain sets the pattern is: more divergence between samples goes with a larger loss on a new sample (brain 0.005 bits, loss -9 points; SEA-AD 0.045, 16.5; glioblastoma 0.079, 38; lung 0.164, 52). That ordering held in all four sets, but the claim "low divergence means transfer holds" held in three of four, and SEA-AD is the exception. True-label context also gave the highest cortex score (82% against 17% without it), as in glioblastoma.

**Table 4. SEA-AD cortex, fraction of the section's ceiling (mean over 27 donors).**

| setting | tile holdout | layer-stratified holdout |
|---|---|---|
| within donor, DM head | 9% | 33% |
| leave one donor out, DM head | -10% | 17% |
| leave one donor out, with true-label context | 75% | 82% |
| within donor, subtype-mean floor | -43% | -6% |
| loss on a new donor (points) | 19 | 16.5 |

## 5. Discussion

The main result is a split between two scales. Expression carries the contact scale, the types of a cell's immediate neighbors, inside a patient, and this survives alignment to the same patient's scRNA at the level of distributions. It does not carry the district scale, the tissue a few hundred micrometers around the cell, and that scale is what changes from patient to patient. True labels of the surroundings restore the accuracy in all four patients and in the cortex set, and labels for a tenth of the cells of the new tumor recover most of the gain, so the practical reading is that a dissociated model needs a small spatial survey of each new tumor.

The contact signal is weaker than the headline fractions suggest. Only part of it is readable from state genes alone (39%), and about three fifths survives nuclear counts at matched depth. Some of the neighbor signal is therefore leaked or cytoplasmic RNA of neighbors, and a whole-transcriptome atlas will contain the same leakage. This is a limit on interpretation, not on use: the head predicts neighbors whatever the route.

**Response to the feedback after the presentations.** (1) Gene-set, nuclear-count, dispersion, neighborhood-rule and ceiling checks are in Sections 2 and 4.2; the adjacent-section test-retest the ceiling check suggested is not possible because a cell lives in one section. (2) The easier dataset was tested with a prediction made in advance, and it failed on transfer (Section 4.6). (3) The dissociated-population graph was tested as model input, as a different idea from the earlier coupling that passed labels through a transport plan (Section 4.5). The answer is that it adds little.

**Limitations.** Four patients and one platform; the labelled-survey result is an upper bound, because the labelled cells are a random subset of the same section with true types, while a real survey is noisier and spatially clustered. SNU18 stays at 55% even with all labels. Standard deviations over repeats are 0.03 to 0.25, so single-patient differences under about 5 points are not reliable. The Tangram baseline is a re-implementation, ENVI and Nicheformer were not tuned or run in full, and some results use one seed or one hyperparameter setting. The neighborhood definition is a choice: Delaunay with a 50 µm cap keeps 97% of edges and drops no cell, but other definitions were not exhaustively tested. The SEA-AD layer-stratified holdout was designed after seeing the first result, and its layer bands are inferred from nearby excitatory neurons, matching the annotated layer for 92.8% of the annotated microglia.

## 6. Contributions

This was a solo project. Falak Pabari designed the question and the scoring, wrote the pipeline, ran every analysis, and wrote this report. Code and drafting were done with the help of Claude Code (Anthropic); the author reviewed the code and every reported number against the result files.

## References

[1] Zhang, M., Myers, J. D., Shi, L. et al. SHERLOCK. bioRxiv (2026).

[2] Sonpatki, P. et al. A spatially resolved human glioblastoma atlas. Nat. Commun. (2026).

[3] Dong, M. et al. SIMVI. Nat. Commun. 16, 2990 (2025).

[4] Fischer, D. S. et al. NCEM. Nat. Biotechnol. 41, 332-336 (2023).

[5] Ruiz-Moreno, C. et al. GBmap. Neuro-Oncology 27, 2281-2295 (2025).

[6] Klein, D. et al. moscot. Nature 638, 1065-1075 (2025).

[7] Nitzan, M. et al. novoSpaRc. Nature 576, 132-137 (2019).

[8] Biancalani, T. et al. Deep learning and alignment of spatially resolved single-cell transcriptomes with Tangram. Nat. Methods 18, 1352-1362 (2021).

[9] Haviv, D. et al. ENVI: the covariance environment defines cellular niches for spatial inference. Nat. Biotechnol. (2024).

[10] He, S. et al. High-plex imaging of RNA and proteins at subcellular resolution in fixed tissue by spatial molecular imaging. Nat. Biotechnol. 40, 1794-1806 (2022).

[11] Zhang, M. et al. Molecularly defined and spatially resolved cell atlas of the whole mouse brain. Nature 624, 343-354 (2023); Allen Brain Cell Atlas, release 20230830.

[12] Gabitto, M. I. et al. Integrated multimodal cell atlas of Alzheimer's disease (SEA-AD). Nat. Neurosci. 27, 2366-2383 (2024).

[13] Gretton, A. et al. A kernel two-sample test. J. Mach. Learn. Res. 13, 723-773 (2012).

[14] Korsunsky, I. et al. Fast, sensitive and accurate integration of single-cell data with Harmony. Nat. Methods 16, 1289-1296 (2019).

[15] Hamilton, W., Ying, Z., Leskovec, J. Inductive representation learning on large graphs. NeurIPS (2017).
