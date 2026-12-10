# STEP11 running log: post-presentation block

## Item 1a. Gene sets without other types' markers (done)
SNU21, within patient, held-out tiles. All genes 85%; 63 state genes 39% (33% renormalized on themselves); 284 neighbor-marker genes 83%; response programs 17%; programs that are not another type's marker -8%.
**One sentence:** between a third and under half of the contact signal can be read without genes that mark other cell types; the remaining part cannot be separated here from leaked neighbor transcripts.

## Item 1b. Dispersion of neighbor counts (done)
Variance over multinomial expectation, within subtype: 1.35 to 1.99 (1.41 to 2.35 on non-overlapping neighborhoods); around the model's held-out prediction: 1.12 to 1.38. p = 0.002 in all cases (floor of the simulation).

## Item 1c. Neighborhood definition (writing only)
Taken from the Delaunay checks and the scale test.

## Item 1d. Second ceiling estimator (done)
Adjacent-section test-retest is not feasible (a cell is in one section). Resampling ceiling is 0.02 to 0.03 above split-half in all four patients, correlation 1.000.

## Item 1e. Nucleus-only counts (done)
SNU21, within patient, held-out tiles. Whole cell 85% (284 marker genes 83%); thinned to nuclear depth 63% (58%); nucleus only 39% (33%). Recounted whole-cell matrix equals the stored one exactly; 93 of 34,321 cells have no nuclear count and were kept as zeros.
**One sentence:** the contact signal survives removing cytoplasm and boundary transcripts only in part (39% against 63% at the same depth).

## Item 2. Easier dataset: SEA-AD human cortex MERFISH (done)
Scoping: `DATASET_CANDIDATES_EASY.md`. 69 sections, 27 donors, 140 genes, 195,620 microglia, 8 neighbor types, cap 100 um (same 97% edge rule).

**Prediction** (committed before the download, `PREDICTION_item2.md`): leave-one-donor-out holds without context, and between-donor divergence is low.
**Thresholds** (fixed in the same file): holds = mean loss at most 15 points of ceiling; low = mean between-donor Jensen-Shannon divergence under 0.079 bits (the GBM value).
**Result:** it did **not** hold on transfer. Divergence was low (0.045 bits), and the loss was above the threshold on both holdouts.

Fraction of the section's ceiling; donor means, then mean (median) over donors.

| setting | tile holdout (as run first) | layer-stratified tile holdout |
|---|---|---|
| within donor, DM | 9% (12%) | 33% (35%) |
| leave one donor out, DM | -10% (4%) | 17% (28%) |
| leave one donor out, DM + true surroundings | 75% (79%) | 82% (86%) |
| within donor, floor | -43% (-42%) | -6% (-5%) |
| loss on a new donor | 19 points (8) | 16.5 points (7) |
| donors losing more than 15 points | 10 of 27 | 8 of 27 |

The first holdout let whole cortical layers fall out of training, so its within-donor score was near zero. The second holds out tiles inside each layer band (`step11_2c_seaad_layers.ipynb`); bands are inferred from the nearest excitatory neurons and match the annotated layer on 92.8% of the annotated microglia. It was designed after seeing the first result. The mean misses the 15-point threshold narrowly; the median is well inside it, but the threshold was set on the mean.

With random held-out cells (also added afterwards) the DM reaches 46% within donor. Even then this dataset is not easier than GBM: microglia expression on 140 genes says less about the neighbors than the true surroundings do.

**What this says about divergence.**

| dataset | between-sample divergence (bits) | loss on a new sample (points) | does "low divergence, so transfer holds" fit? |
|---|---|---|---|
| mouse brain | 0.005 | -9 | yes: low, holds |
| SEA-AD cortex | 0.045 | 16.5 | **no: low, did not hold** |
| GBM | 0.079 | 38 | yes: higher, fails |
| lung | 0.164 | 52 | yes: highest, fails |

The claim held in three of four datasets; SEA-AD, the one it was tested on in advance, is the exception. The weaker statement, that more divergence goes with a larger loss in points, is true of all four. As a share of the within-sample score, SEA-AD (about half) and GBM (about half) are tied, so divergence is a coarse guide and four datasets cannot establish it.

## Item 3. Context from the dissociated population with a graph (done)
`step11_3_population_context.ipynb`, `fig_3_population_context.png`. All four patients; five repeats.

Leave one patient out, fraction of ceiling:

| model | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|
| plain DM | 17% | 63% | 30% | 54% |
| a: neighbor mean, k = 15 | 16% | 69% | 28% | 56% |
| a: neighbor mean, k = 50 | 17% | 69% | 29% | 57% |
| b: GraphSAGE | 13% | 65% | 27% | 55% |
| c: GraphSAGE, Harmony graph | 15% | 65% | 29% | 56% |
| G0c(ii): rings smoothed over Harmony neighbors | 18% | 63% | 27% | 54% |
| H2: multicellular programs | 17% | 54% | 27% | 53% |
| true surrounding labels (bound) | 55% | 90% | 71% | 73% |

Within patient: plain 77 / 85 / 79 / 76; a (k = 50) 78 / 89 / 81 / 79; b 77 / 86 / 80 / 78; c 77 / 86 / 79 / 78.
scRNA within-subtype distance (plain / a15 / a50 / b / c): SNU18 0.56 / 0.57 / 0.60 / 0.57 / 0.55; SNU21 0.72 / 0.74 / 0.75 / 0.70 / 0.72; SNU25 0.57 / 0.57 / 0.60 / 0.55 / 0.57; SNU33 0.68 / 0.66 / 0.68 / 0.69 / 0.84.

**Plain answer.** Population structure on the dissociated side adds little that the single cell does not carry. Within patient the neighbor mean adds 1 to 3 points (better in 18 of 20 repeats at k = 50). On a new patient it helps SNU21 (+6) and SNU33 (+3) and not SNU18 or SNU25, far short of the true surroundings. It does not bring scRNA predictions reliably closer to Xenium.
Notes: with a fixed graph and one layer, b is a function of the cell and its neighbor mean, so it is close to a by construction. The scRNA models here have no alignment term, so their distances are comparable to each other and not to the aligned numbers of STEP9.
