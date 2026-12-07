# Final report outline (BMCS 4480)

Assumption: the outline follows the structure of `MANUSCRIPT_SKELETON.md` and the findings of STEP8 to STEP10. Edit freely. Numbers are the ones in `step10/STEP10_REPORT.md` (closing table) and are traced by `verify_numbers.py` (`results/FINAL_TABLE.csv`).

## Working title
What of a niche survives dissociation? Cell-level niche transfer for glioblastoma myeloid cells, and why it does not transfer across patients

## One-sentence claim
Expression carries the contact-scale niche of a cell (the types of its immediate neighbors) inside a tumor, and that transfers to scRNA at the level of distributions; it does not carry the district-scale context across patients, and the only thing that brought that context back was labels from a sparse spatial survey of the same tumor.

## 1. Abstract (about 150 words)
Question; target (composition of Delaunay-50 neighbors, 11 types, SNU21 and three more patients); scored as a fraction of a split-half ceiling; result within patient (77 to 85% of ceiling); transfer to scRNA (distribution level, flags); result across patients (17, 63, 30, 54%); the district-context explanation and the 10% labelled-survey result (38, 80, 56, 66%); what failed.

## 2. Introduction
- Why dissociated atlases need niche information; what ENVI, Nicheformer, Tangram, CellContrast, scHolography do (STEP8 literature table, `step8/LITERATURE.md`); the empty cells of that table (per-cell niche composition from dissociated cells, scored against a noise ceiling, with abstention).
- Aims as proposed and what changed (OT to encoder to count-likelihood head).

## 3. Data and setup
- Four patients, Xenium 347-gene panel, authors' labels, matched scRNA; cell counts per patient (`results/`, STEP2).
- Target: neighbor-type counts and fractions on the Delaunay-50 graph; why not radius 50.
- Ceiling: split-half with Spearman-Brown (block ceilings 0.425, 0.411, 0.292, 0.601 for SNU18, 21, 25, 33; `ceiling.json`).
- Folds: 5 x 5 tile block holdout, five repeats; leave-one-patient-out (LOPO) with pooled-training scaling.

## 4. Results (one claim, one table or figure, one source each)
4.1 Niches are a continuum, signal exists beyond subtype (STEP3 to STEP5; floor and kNN).
4.2 Matching and pseudo-labelling do not beat direct regression: OT with tissue geometry (STEP5), coupling plus GCN (G1: LOPO best-of-four -1, 12, -10, 19%), Tangram-style mapping on SNU21 (36% of the ceiling against 84% for the DM head). Source: `step10` G1 and Tangram sections.
4.3 The count likelihood matters: DM head against MSE and multinomial (rung 2b; M1: block, n = 1000: MSE 48%, multinomial 57%, DM 64%; the DM is overdispersed, median concentration sum 10 to 25). Decision: the DM stays the default.
4.4 Transfer to scRNA works at the distribution level, with abstention (rung 3 and R3, R4b, R4c); the cost of platform shift; flags.
4.5 Across patients the head loses most of its accuracy (R1: LOPO 17, 63, 30, 54% against 77, 85, 79, 76% within patient) and the loss is not explained by prior shift, label vocabulary, Harmony, vascular merge, unlabeled neighbors or relative targets (STEP9 C1 to C3, D5, E1).
4.6 What is missing is district-scale context:
  - with true rings as input (annulus plus 100 to 200 um ring, neighbors excluded) LOPO rises to 55, 90, 71, 73% (G0b); the first version was leaked and is kept only to explain the rerun (G0);
  - estimated context does not help: predicted rings, smoothing over expression neighbors (G0c), quantile mapping (H3), environmental axes (H1), multicellular programs (H2), coupling (G1), patient abundance (G4), patient effects in the DM (H4, H4b);
  - the tumor-level distribution alone gives part of the gain in two patients (G0e: SNU18 28%, SNU25 50%);
  - rings from labelled cells of the same tumor: 10% of cells give 38, 80, 56, 66%; 3% give 28, 74, 43, 61%; 1% give 22, 67, 37, 57% (G0d).
  - **context from the dissociated population** (STEP11 item 3): each cell's expression neighbors in its own population, as model input (neighbor mean at k = 15 or 50; one GraphSAGE layer; the same on a Harmony graph). Within patient it adds 1 to 3 points; leave one patient out it helps SNU21 (63 to 69%) and SNU33 (54 to 57%) and not SNU18 or SNU25, far below the true surroundings (55, 90, 71, 73%); scRNA predictions do not come reliably closer to Xenium. Figure: `step11/fig_3_population_context.png`; source: `step11/results_3_table_*.csv`.
4.7 Figure: grouped bars per patient (`step10/step10_summary.png`); table: `results_step10_summary.csv`.

4.8 External datasets. An easier dataset was tried in advance: SEA-AD human cortex MERFISH (69 sections, 27 donors, 195,620 microglia). Prediction, fixed before the download: leave-one-donor-out holds (mean loss at most 15 points) and between-donor divergence is below GBM's 0.079 bits. Divergence was low (0.045 bits); the prediction **did not hold on transfer**. The layer-stratified holdout was designed after seeing the first result.

**Table (SEA-AD).** Fraction of the section's ceiling; donor means, then mean (median) over donors.

| setting | tile holdout (as run first) | layer-stratified tile holdout |
|---|---|---|
| within donor, DM | 9% (12%) | 33% (35%) |
| leave one donor out, DM | -10% (4%) | 17% (28%) |
| leave one donor out, DM + true surroundings | 75% (79%) | 82% (86%) |
| within donor, floor | -43% (-42%) | -6% (-5%) |
| loss on a new donor | 19 points (8) | 16.5 points (7) |
| donors losing more than 15 points | 10 of 27 | 8 of 27 |

| dataset | between-sample divergence (bits) | loss on a new sample (points) | does "low divergence, so transfer holds" fit? |
|---|---|---|---|
| mouse brain | 0.005 | -9 | yes: low, holds |
| SEA-AD cortex | 0.045 | 16.5 | **no: low, did not hold** |
| GBM | 0.079 | 38 | yes: higher, fails |
| lung | 0.164 | 52 | yes: highest, fails |

The claim held in three of four datasets; SEA-AD, the one it was tested on in advance, is the exception. The weaker statement, that more divergence goes with a larger loss in points, is true of all four. As a share of the within-sample score, SEA-AD (about half) and GBM (about half) are tied, so divergence is a coarse guide and four datasets cannot establish it.

## 5. Discussion
- Plain statement: a dissociated-cell model alone will not carry district context across patients; a small spatial survey of each new tumor does. Which model transfers best: the DM head on expression (R1) among label-free methods.
- What not to claim: the survey result is an upper bound (labelled cells are a random subset of the same Xenium section with true labels); four patients; one platform; hypoxia score from four genes; several results use one seed or one hyperparameter setting.
- Limitations list: SNU18 stays at 55% even with all labels; LOPO standard deviations of 0.03 to 0.25; the Tangram baseline is a re-implementation.

## 6. Methods (pointers)
Data export (`src/44_export_step10.py`), DM head (`step9/lopo_lib.py`, `step10/lopo_lib.py`), ceilings, folds, ring definitions (`step10/make_g0b.py`, `make_g0d.py`), nested LOPO for estimated context (`make_g0c.py`), number tracing (`verify_numbers.py`).

**Neighbor rule (Delaunay, 50 um cap).** A myeloid cell's target is the counts of its labelled Delaunay neighbors (edges up to the cap). A cell with no labelled neighbor has an undefined composition and is left out of training and scoring; any cell with at least one labelled neighbor is kept, however few. At 50 um no myeloid cell of the four patients has degree 0 (degree 1 or 2: 0.1% to 1.2% per patient), so nothing is dropped; at 30 and 40 um on SNU21, 456 and 98 cells would be. Checks: `step10/delaunay_checks.ipynb`, `results_delaunay_checks.csv`.

**Assumptions and their checks** (from `ASSUMPTIONS.md`).

### a. Expression carries information about neighbors

**Evidence already in the repo**
- Within patient, held-out tissue tiles: 85% on SNU21, 76 to 85% across the four patients.
- Placebo (targets permuted across cells): -11% on held-out tiles, -4% on random cells (`step8/STEP8_REPORT.md`).
- On the SIMVI shift target, the 63 myeloid and microglia genes alone recover 81 to 89% of the ceiling, and the 284 other genes (never seen by SIMVI) recover 55 to 66% on SNU21 (`STEP7_REPORT.md`).
- Across four datasets the within-sample accuracy is higher where more genes mark neighbor types (`external/predictability_diagnostic.csv`: GBM 0.78 marker fraction, 79%; breast 0.67, 64%; lung 0.32, 34%; brain 0.54, 30%).

**New check: gene sets without markers of other cell types** (`step11_1a_gene_sets.ipynb`, composition target)

| input genes | genes | fraction of ceiling |
|---|---|---|
| all genes | 347 | 85% |
| 63 myeloid and microglia state genes | 63 | 39% |
| the same, renormalized on their own counts | 63 | 33% |
| neighbor-type marker genes only | 284 | 83% |
| response programs, all panel genes | 21 | 17% |
| response programs that are not another type's marker | 8 | -8% |

Each single program (hypoxia, interferon, TGF-beta, antigen presentation) is at or below zero.

**What it means.** A third to under half of the contact signal survives when genes that mark other cell types are removed. The rest needs those genes, and this test cannot tell the cell's own expression of them from transcripts that leaked from the neighbor. So the assumption holds, but "the cell's own response to its neighbors" is only supported for the smaller part. The response programs in this panel are too few genes to carry the signal by themselves.

**Limits.** The panel types every gene as a marker of some cell type, so the strict response set is only 8 genes. Myeloid and microglia markers can also leak from myeloid neighbors, so 39% is not free of leakage either. The program gene lists were chosen by hand.

**Second check: nucleus-only counts** (`step11_1e_nuclear.ipynb`; SNU21, same cells, genes and folds). Only transcripts that overlap the nucleus are counted, which removes cytoplasm and cell-boundary transcripts. Nuclei hold 19% of the transcripts, so a control thins the whole-cell counts to the same depth.

| input genes | whole cell | whole cell thinned to nuclear depth | nucleus only |
|---|---|---|---|
| all 347 | 85% | 63% | 39% |
| 284 neighbor-marker genes | 83% | 58% | 33% |
| 63 state genes | 39% | 15% | 11% |

**What it means.** The contact signal survives the removal of boundary transcripts, in part: 39% of ceiling against 63% at the same depth, so about three fifths of it. The rest needs cytoplasmic transcripts, either leaked from neighbors or the cell's own cytoplasmic mRNA; this test cannot separate the two. A nuclear transcript can also lie above or below a neighbor in the section, so nucleus-only counts are not guaranteed free of leakage.

### b. Counts over about six neighbors are Dirichlet-multinomial

**Evidence already in the repo**
- Same network, three output heads, SNU21 held-out tiles: mean squared error 80%, multinomial 82%, Dirichlet-multinomial 85% (with 1,000 paired cells: 48%, 57%, 64%).
- Fitted concentration sums are small (median 25 with all cells, 10 with 1,000), which means a variance 1.2 to 1.5 times the multinomial one at six neighbors (`step10/STEP10_REPORT.md`).

**New check: dispersion test per patient** (`step11_1b_dispersion.ipynb`; observed variance of neighbor counts divided by the multinomial expectation)

| patient | within subtype | within subtype, non-overlapping neighborhoods | around the model's held-out prediction |
|---|---|---|---|
| SNU18 | 1.47 | 1.54 | 1.20 |
| SNU21 | 1.49 | 1.63 | 1.14 |
| SNU25 | 1.35 | 1.41 | 1.12 |
| SNU33 | 1.99 | 2.35 | 1.38 |

All twelve have p = 0.002, the smallest value 500 simulations can give. No simulated multinomial dataset reached a ratio above 1.04.

**What it means.** The counts are more spread than a multinomial allows, both within a subtype and after conditioning on expression, so the extra Dirichlet parameter is needed. Neighboring cells share neighbors, so the p-values on all cells are optimistic; the non-overlapping subset gives the same answer. The test shows overdispersion. It does not show that the Dirichlet is the right shape for it, and the ratio around the model also includes model error.

### c. Delaunay with a 50 um cap is the right neighborhood

**Evidence** (no new run)
- Moving the cap from 30 to 70 um on SNU21 changes the mean degree from 5.0 to 5.9 and the DM fraction only between 0.86 and 0.88 (`step10/delaunay_checks.ipynb`).
- No myeloid cell has degree 0 at 50 um in any patient; 0.1 to 1.2% have degree 1 or 2.
- Larger neighborhoods (k nearest, two hops, 100 um radius) raise the ceiling from 0.41 to 0.87 and lower the DM fraction from 87% to 52% (`step9/results_scale_test_table.csv`).

**What it means.** The result does not depend on the cap. The choice of touching neighbors is a choice of question: expression says more, as a share of what is attainable, about contacts than about the wider surroundings. It is not the neighborhood with the highest raw predictability.

### d. The split-half ceiling is the attainable maximum

**Evidence already in the repo**
- Definition: split each cell's neighbors in two at random, correlate the halves, correct to full size (Spearman-Brown).
- By degree bin the ceiling rises with the number of neighbors (0.37 at 2 to 3, 0.47 at 8 or more), as a noise ceiling should.

**New check: a second estimator** (`step11_1d_ceiling.ipynb`). Test-retest on adjacent sections is not possible: a cell lies in one section only. Instead the neighbors are resampled, which gives the sampling variance of each cell's composition and from it the largest reachable R2.

| patient | split-half | resampling |
|---|---|---|
| SNU18 | 0.426 | 0.453 |
| SNU21 | 0.409 | 0.437 |
| SNU25 | 0.292 | 0.314 |
| SNU33 | 0.603 | 0.628 |

**What it means.** The two agree closely (correlation 1.000 over patients and repeats). Resampling is higher by 0.02 to 0.03 everywhere, so fractions quoted against the split-half ceiling would be 4 to 7% lower in relative terms against this one (85% would read as about 80%). Both treat a cell's neighbors as independent draws and neither counts segmentation or labeling error, so "ceiling" means the limit set by neighbor sampling noise, not a limit on all possible error.

## 7. Figures and tables to build
Fig 1 data and setup; Fig 2 floor, kNN, OT, DM, ceiling (within SNU21); Fig 3 scRNA transfer and flags; Fig 4 LOPO collapse and what does not explain it; Fig 5 `step10_summary.png` (the closing figure); Table 1 patients; Table 2 closing table of STEP10; Fig 6 `step11/fig_3_population_context.png` (context from the dissociated population); Table 3 SEA-AD (section 4.8).

## 8. Open before submission
- 31 untraced numbers in STEP8, 231 in STEP9 and 10 in STEP10 (`results/untraced_step8_10.txt`): mostly differences and quantities derived in the text; check or rewrite.
- A traced number matches some results cell at its precision; most match more than one (`n_candidate_sources`), so the tracing is a consistency check, not proof.
- Not run: Nicheformer embeddings (no GPU time), LYNX pseudotime across patients (only SNU21; per-cell values on the VM), the graph autoencoder (G2) and coordinate regression (G3).
- Items already flagged in `FLAGS.md` (citations to verify, VM-only logs) are unchanged.
