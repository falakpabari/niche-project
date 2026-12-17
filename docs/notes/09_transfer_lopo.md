# STEP9: following up Gate A

One loss change per step, SNU21, composition target (11 types), the same block and random folds, the same ceilings (R2 0.411 block, 0.432 random) and the same baselines as STEP8. Executed notebooks and CSVs are in this folder; the numbers below are copied from the CSVs by `make_report9.py`. Run locally. The notes on why 8.2 failed, with references, are in `NOTES.md`.

## Result in one paragraph

Putting the expression into the matching loss helps a lot: joint matching of (x, c) with hidden pairs raises the per-cell correlation from 0.12 (8.2) to 0.33 on block holdout, and the version with x replaced by the subtype one-hot reproduces 8.2 as it should. But the predictions are badly scaled, so the raw R2 is still below the floor (-38% of the ceiling against a floor of -0.6%), and Gate B failed. The learning curve shows where the signal actually comes from: paired Xenium cells. With n = 5,000 paired cells the paired model reaches 66% of the ceiling, with all training cells 80%, and adding the unpaired joint loss on the remaining cells never helps.

## Table (fraction of the split-half composition ceiling)

| model | block | random | mean per-cell correlation (block, random) |
|---|---|---|---|
| noise ceiling | 100% | 100% | |
| paired encoder from STEP7 (upper bound, all training cells) | 83% | 90% | |
| 8.1 floor: subtype-mean composition | -0.6% | 13.0% | |
| 8.2 hidden pairs, stratified MMD | -175% | -142% | 0.12, 0.13 |
| 9.1 joint matching, x = 50 PCs | -38% | -19% | 0.33, 0.41 |
| 9.1 same, oracle rescaling of each dimension with the held-out truth (bound, not a score) | 44% | 48% | |
| 9.1 joint matching, x replaced by subtype one-hot (sanity check for 8.2) | -186% | -157% | 0.10, 0.10 |
| 9.3 scRNA inputs with feature alignment | not run (Gate B failed) | not run | |

9.2 learning curve (block holdout, mean and s.d. over the five block folds; "all" means all training cells of the fold, about 26,000):

| n paired cells | paired only | paired + joint MMD on the unpaired rest |
|---|---|---|
| 50 | 18% (sd 25%) | 18% (sd 18%) |
| 200 | 32% (sd 21%) | 32% (sd 20%) |
| 1000 | 48% (sd 19%) | 44% (sd 21%) |
| 5000 | 66% (sd 18%) | 62% (sd 18%) |
| 20000 | 79% (sd 19%) | 77% (sd 18%) |
| all | 80% (sd 17%) | same as paired |
 9.1 scaling: the x block (50 PCs) has a mean squared pairwise distance of 213.7 among training cells and is multiplied by 0.068; the c block has 0.418 and is multiplied by 1.55, so each block contributes about 1 to the squared distance; RBF bandwidths are sqrt(2) times 0.25, 0.5, 1 and 2.

## The two gates

- Gate B (joint variant at least 10 points of the ceiling above the floor on block holdout): the gain is -38 points, so it failed. 9.3 was not run, as specified. The oracle bound (44% on block) says the per-cell signal is there and the scale is what is wrong: a deterministic model cannot reproduce the noise in c given x, so it spreads its predictions and pays for it in squared error.
- 9.2 (run regardless): the paired curve first reaches 90 percent of its full-data value (80%, so 72%) at n = 20000 (of the tested n). The semi-supervised curve is not above the paired one anywhere on average: differences (semi minus paired, mean over folds, folds of five where semi is higher) are n = 50: -0.7 points (2 of 5); n = 200: +0.9 points (3 of 5); n = 1000: -4.5 points (1 of 5); n = 5000: -3.9 points (1 of 5); n = 20000: -1.8 points (0 of 5). The chosen weight was the lowest value of the grid (1) in every fold and at every n, so a smaller weight would probably be chosen too; the limit of zero weight is the paired model.
- Gate A (STEP8) and Gate B (STEP9) both failed, so no flow (9.4) and no other patients were built.

## What this says about the "no Xenium cells as input" direction

Moving the expression into the loss does carry per-cell information (correlation 0.33 against 0.12), so unpaired joint matching is not ruled out in principle, but with Xenium inputs it still does not beat the floor in squared error, and the scale of the predictions would need a small amount of paired data to fix. With scRNA inputs the matching loss would have to work across a platform shift that already removed all per-cell signal in 8.3 (a cost of about 188 points of the ceiling), and that case (9.3) was not tested because Gate B failed. In these experiments a few thousand paired Xenium cells buy much more (66% of the ceiling at n = 5,000, 48% at n = 1,000) than any unpaired loss tried, and the unpaired joint loss adds nothing on top of them.

## Open question for the TA

Would a small paired calibration set (for example a few hundred Xenium cells used only to fit a scale and offset for each composition type of an otherwise unpaired model) still count as "no Xenium cells as input", given that 32% of the ceiling is already reached by n = 200 paired cells alone?

## Choices and caveats

- A fixed validation set of 1,000 labeled training cells is used for early stopping and the weight choice in both curves (not counted in n), so small-n values are optimistic and the comparison between the two curves is fair.
- Hyperparameters of 9.1 were set once (learning rate 3e-4, batch 512 per side, up to 4,000 steps, early stopping on the same loss on held-out training cells) and not tuned. The weight grid for 9.2 was 1, 10 and 100.
- The paired model here is trained with per-cell MSE on composition only (softmax output); it reaches 80% with all cells, a little below the STEP7 encoder trained jointly on shift and composition (83%).


## What the unpaired direction can and cannot do

Added after 9.1b and 9.1c (no further experiments). Spearman is the correlation between predicted and measured composition per composition type across held-out cells, averaged over the 11 types; it was computed from 9.1 onward and not for 8.2 or the 9.2 curve (Pearson only there). One figure with the 9.2 curve and the unpaired variants: `fig_9_summary.png`.

![fraction of the composition ceiling against the number of paired cells, with the unpaired variants](../../experiments/09_transfer_lopo/fig_9_summary.png)

| model | uses paired cells? | block | random | Spearman (block, random) | Pearson (block, random) |
|---|---|---|---|---|---|
| 8.2 hidden pairs, stratified MMD | no | -175% | -142% | not computed | 0.12, 0.13 |
| 9.1 joint matching, deterministic | no | -38% | -19% | 0.28, 0.33 | 0.33, 0.41 |
| 9.1b joint matching, stochastic head (mean of 32 samples) | no | -26% | -11% | 0.29, 0.33 | 0.35, 0.41 |
| 9.1c 9.1 calibrated with an affine scale per type fitted on **200 paired cells** | 200 cells | 31% (sd over models 14%) | 45% | 0.28, 0.33 | 0.33, 0.41 |
| oracle rescaling of 9.1 (fitted on the held-out truth, a bound) | held-out truth | 44% | 48% | | |
| 9.1b oracle rescaling of the stochastic mean (a bound) | held-out truth | 46% | 48% | | |
| 9.2 paired model with n = 200 paired cells | 200 cells | 32% | not run | | |
| 9.2 paired model, all training cells | all | 80% | not run | | |

**Gate C** (9.1b within 10 points of the 44 percent oracle bound on block): the block fraction is -26%, so it is 69 points below the bound and the gate failed. The stochastic head improved the raw fraction over the deterministic model (from -38% to -26% on block, -19% to -11% on random) and its oracle bound is slightly higher (46%), but the mean of its samples is still badly scaled. A single sample is worse than the mean (-38% on block). The sample spread is not a usable uncertainty estimate: the Spearman correlation between a cell's sample standard deviation and its squared error is -0.18 on block and -0.15 on random, so cells with a larger spread are, if anything, predicted better.

**What it can do.** With no paired cell in the loss, joint matching recovers the rank order of compositions across held-out Xenium cells to a Spearman correlation of about 0.28 (block) and 0.33 (random), which 8.2 could not do (Pearson 0.12). The information is identifiable once x is in the loss; the stochastic head changes it little (0.29 and 0.33).

**What it cannot do.** It cannot set the scale: all of the unpaired variants stay below the floor in R2, and the gap to the oracle bound is a calibration problem. A calibration with 200 paired cells fixes most of it (31% on block and 45% on random, recovering 85 and 95 percent of the gap to the oracle bound), but then it is no longer unpaired, and on block holdout it lands at the same level as a paired model trained on 200 cells alone (32% in 9.2). The 9.2 number is optimistic because that curve also used 1,000 validation labels, so this comparison does not show that the unpaired stage helps or hurts label efficiency; it shows that it does not obviously help. No paired comparison at 200 cells was run for random holdout.

For the TA question: a 200-cell calibration set is enough to bring an unpaired joint-matching model to about 31% of the ceiling on block holdout, and the same 200 cells used directly give about as much. Whether that counts as "no Xenium cells as input" is a framing choice; the numbers do not show a benefit of the unpaired stage over using the paired cells directly.


## Diagnostics D1 and D2 (no new model design)

**D1, did the noise input in 9.1b do anything?** The 16-dimensional noise vector was supplied in training and at test time. The per-cell standard deviation across the 32 samples, averaged over held-out cells and the 11 types, is 0.015 on block and 0.014 on random, against a standard deviation of the true compositions across held-out cells of 0.116 and 0.121. The ratio is 0.13 on block and 0.12 on random, below 0.2, so the stochastic test did not happen: the network almost ignores the noise and behaves like the deterministic model, which is why its numbers are close to 9.1 and its spread is not an uncertainty estimate. (`results_d1_sample_spread.csv`; the sample spread comes from the 9.1b run, the true spread is computed from the data.)

**D2, Spearman for the paired models** (block holdout, mean over five folds; the 9.2 paired runs were re-executed with identical code and seeds because Spearman had not been stored, and all 15 reproduce the 9.2 fractions exactly; `results_d2_table.csv`):

| model | R2 | fraction of ceiling | Spearman | paired cells used |
|---|---|---|---|---|
| floor (subtype mean) | -0.003 | -1% | 0.143 | none |
| 9.1 joint matching, unpaired | -0.158 | -38% | 0.280 | none |
| 9.1c calibrated with 200 paired cells | 0.127 | 31% | 0.280 | 200 |
| oracle rescaling of 9.1 (bound) | 0.179 | 44% | 0.280 | held-out truth |
| paired n = 200 | 0.129 | 32% | 0.278 | 200 |
| paired n = 1000 | 0.198 | 48% | 0.319 | 1000 |
| paired, all training cells | 0.328 | 80% | 0.387 | all |

Is the unpaired gap mostly scale or mostly ranking? Mostly scale: rescaling alone takes the unpaired model from R2 -0.158 to 0.179, which is 69 percent of its R2 gap to the paired model trained on all cells (0.328), and the rest is ranking (Spearman 0.28 against 0.39).

## Closing paragraph for rung 1

On this data, unpaired distribution-level supervision is worth roughly 637 paired cells in R2 terms: the paired curve reaches the oracle-rescaled bound of the unpaired model (44% of the ceiling) at about n = 637 (log-linear interpolation between n = 200, 32%, and n = 1,000, 48%), but that bound uses the held-out truth to set the scale; on ranking alone it is worth about 200 cells (Spearman 0.280 against 0.278 for the paired model at n = 200). With 200 paired cells to set the scale, the unpaired model reaches 31%, the same as 200 paired cells alone (32%), and adding the unpaired joint loss on all remaining cells to 200 paired cells gives 32% against 32%, a difference of +0.9 points (semi higher in 3 of 5 folds). The remaining gap to the full paired model (80%) is closed only by adding paired cells: the curve rises to 48% at 1,000, 66% at 5,000 and 80% with all cells, and the unpaired loss did not close any part of it at any n (semi minus paired, in points: -0.7 at 50, +0.9 at 200, -4.5 at 1000, -3.9 at 5000, -1.8 at 20000).


## Rung 2: paired conditional flow, 2b Dirichlet-multinomial head, 2c abstention

Running log; notebooks `step9_r2_flow.ipynb`, `step9_r2b_dm.ipynb`, `step9_r2c_abstention.ipynb`. All three models are trained on paired cells at n = 1000 and n = all, five repeats, block and random holdout, with the same folds, paired draws and the same 1,000-cell labeled validation set as 9.2 (so the n = 1000 numbers share the validation caveat of 9.2). The flow run first crashed after its first fold because of a bug in the density-score code (a missing detach before numpy); it was fixed and rerun from the start, and the numbers below are from the rerun. The neighbor type counts for the DM head were recovered from the stored composition and the myeloid-myeloid edge list (exact for 93 percent of cells, smallest consistent total for the rest; `notebook_data/snu21/README.md`).

**Point prediction** (fraction of the composition ceiling, Spearman, R2; mean over five folds):

| holdout | n | MLP fraction | flow fraction | DM fraction | MLP Spearman | flow Spearman | DM Spearman | MLP R2 | flow R2 | DM R2 |
|---|---|---|---|---|---|---|---|---|---|---|
| block | 1000 | 48% | 32% | 64% | 0.319 | 0.249 | 0.366 | 0.198 | 0.131 | 0.263 |
| block | all | 80% | 61% | 85% | 0.387 | 0.333 | 0.401 | 0.328 | 0.249 | 0.348 |
| random | 1000 | 58% | 43% | 72% | 0.350 | 0.282 | 0.398 | 0.251 | 0.186 | 0.313 |
| random | all | 87% | 68% | 91% | 0.422 | 0.366 | 0.439 | 0.378 | 0.294 | 0.394 |

Held-out NLL (nats per cell, lower is better; the DM NLL is the count likelihood, the flow NLL is a density in ALR space, so compare within a family only):

| holdout | n | flow NLL (ALR) | Gaussian reference (ALR) | DM NLL (counts) | constant-alpha DM reference |
|---|---|---|---|---|---|
| block | 1000 | 3.98 | 16.04 | 4.99 | 6.09 |
| block | all | -17.59 | 15.98 | 4.66 | 6.09 |
| random | 1000 | 3.01 | 15.48 | 4.95 | 6.04 |
| random | all | -17.12 | 15.43 | 4.59 | 6.03 |

**Decision: the flow is dropped; this section stays as a negative result.** The flow is worse than the MLP at point prediction at every n and holdout (for example 61% against 80% on block with all cells). Note on the flow: ALR with a pseudocount is a poor fit for sparse count compositions. Several composition types are exactly zero in most cells (OPC 99%, astrocyte 95%, neurons 97% of cells have a zero), so their ALR values sit on a near-discrete spike; the flow's NLL is dominated by those dimensions (it moves from about 4 at n = 1000 to about -18 at n = all, a change that reflects spike modeling and not predictive quality), and the posterior mean is a noisy average of samples. The DM head is the matched likelihood for counts.

**2b, DM head.** It is the best point predictor in this table: 64% of the ceiling at n = 1000 on block against 48% for the MLP and 32% for the flow, and 85% with all cells against 80% and 61% (random holdout: 72% and 91%); its Spearman is also the highest. Its held-out NLL (4.66 on block with all cells) is below the constant-alpha reference (6.09). At n = 1000 the DM head is worth about 16% of the ceiling more than the MLP, which on the 9.2 curve is roughly the difference between 1,000 and 5,000 MLP cells; the gain comes from using the counts and their totals, not from more pairs. The unpaired standard deviations over block folds are large (fraction sd about 0.16 to 0.19) because the folds differ in difficulty, but the paired-by-fold differences are consistent (2d below).

**2c, abstention three ways** (block holdout; predictor = the paired MLP at the same n for all three scores, so that only the choice of cells differs; selective R2 of the retained cells relative to the global held-out mean; scRNA cells standardized with the Xenium training statistics; the threshold flags 10 percent of the in-distribution validation cells):

| n | score | selective R2 at 70% retained | at 90% retained | at 10% retained | false-alarm rate on held-out Xenium blocks (nominal 0.10) | detection rate on scRNA |
|---|---|---|---|---|---|---|
| all | density (STEP7 hidden space) | 0.301 (sd 0.071) | 0.319 (sd 0.069) | 0.322 | 0.217 | 0.822 |
| all | flow log-likelihood | 0.335 (sd 0.072) | 0.332 (sd 0.070) | 0.419 | 0.121 | 0.218 |
| all | DM log-likelihood | 0.319 (sd 0.083) | 0.315 (sd 0.072) | 0.512 | 0.107 | 0.868 |
| 1000 | density (STEP7 hidden space) | 0.204 (sd 0.074) | 0.200 (sd 0.075) | 0.233 | 0.263 | 0.588 |
| 1000 | flow log-likelihood | 0.207 (sd 0.077) | 0.199 (sd 0.077) | 0.274 | 0.100 | 0.122 |
| 1000 | DM log-likelihood | 0.194 (sd 0.088) | 0.188 (sd 0.078) | 0.374 | 0.104 | 0.544 |

Reference at 70 percent retained (random order, oracle order, all cells):

| n | random | oracle | all cells |
|---|---|---|---|
| all | 0.330 | 0.522 | 0.328 |
| 1000 | 0.198 | 0.415 | 0.198 |

![selective accuracy, three scores](../../experiments/09_transfer_lopo/fig_r2c_selective.png)

**Gate 2 (new wording).** The most selective score at 70 and 90 percent retained is the flow log-likelihood at both n. At n = all it beats the density score at both fractions (0.335 against 0.301 and 0.332 against 0.319), so by the rule it replaces the density score; at n = 1000 it does not beat it at both fractions (0.207 against 0.204 and 0.199 against 0.200), so the density score stays. The margin at n = all is small, and it needs to be read against the references: the density score is below the all-cell value at 70 percent retained (0.301 against 0.328), so keeping the most in-distribution cells in hidden space keeps cells that are, on average, predicted worse than the rest, while the flow log-likelihood is only 0.7 points above the all-cell value and about as selective as a random ordering (0.330). None of the three scores is close to the oracle ordering (0.522 at 70 percent). The scores differ more at the tail: with 10 percent retained the DM log-likelihood reaches 0.512, the flow 0.419 and the density 0.322 (n = all).

**What the flag rates say.** On held-out Xenium blocks the density score flags 22 percent of cells (n = all) at a threshold set for 10 percent, so it raises false alarms on new tissue blocks; the flow and DM log-likelihoods flag 12 and 11 percent, close to the nominal 10. On scRNA the density score flags 82 percent and the DM log-likelihood 87 percent, so both see the platform shift, while the flow log-likelihood flags only 22 percent. The DM log-likelihood therefore combines a near-nominal flag rate on held-out Xenium blocks with a high flag rate on scRNA, which neither the density score (too many false alarms on blocks) nor the flow (misses the platform shift) does; it is not the most selective for per-cell error at 70 to 90 percent retained.

**First version of the abstention comparison** (rung 2 as first specified: the flow's posterior mean as the predictor for both the flow log-likelihood and the density score, `fig_r2_selective.png`): at n = all the likelihood is above the density score at 70 and 90 percent retained (0.253 against 0.228 and 0.252 against 0.243) and the gate passed; at n = 1000 it did not (0.133 against 0.134 at 90 percent). The pattern is the same as with the MLP predictor.

Not done: rung 3 and rung 4. No unpaired flow was trained (the rung-2 design changed to the paired form).


## Decisions

The Dirichlet-multinomial head replaces the MLP as the model; the flow is dropped (its section above stays as a negative result with the pseudocount explanation); abstention is scored as the false-alarm rate on held-out Xenium blocks (target 0.10) and the detection rate on SNU21 scRNA, with the selective R2 shown once (the 2c figure and table above) and explained below by the noise ceiling.

**Why selective R2 is flat.** The composition ceiling is 0.41 on block holdout: more than half of the variance of a cell's composition is neighbor sampling noise that its expression cannot predict. Which cells end up with a large error is therefore mostly the noise draw and not a property of the expression, and a label-free score can pick up only the small predictable part of the error. The oracle ordering, which uses the true error, reaches 0.52 at 70 percent retained against 0.33 for all cells at n = all; the three scores stay close to the random ordering (0.33) at 70 and 90 percent retained, and their gains appear only in the tail.

## 2d: significance of the DM gain over the MLP

`step9_r2d_significance.ipynb`, `results_r2d_significance.csv`. Paired-by-fold differences in the fraction of the ceiling (DM minus MLP, same folds and paired draws):

| holdout | n | per-fold differences | mean (points) | DM higher in | paired t | t p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| block | 1000 | +0.189 +0.098 +0.134 +0.147 +0.228 | +15.9 | 5 of 5 | 7.05 | 0.002 | 0.0625 |
| block | all | +0.016 +0.059 +0.026 +0.080 +0.063 | +4.9 | 5 of 5 | 4.01 | 0.016 | 0.0625 |
| random | 1000 | +0.158 +0.143 +0.142 +0.124 +0.145 | +14.3 | 5 of 5 | 26.21 | 0.000 | 0.0625 |
| random | all | +0.048 +0.028 +0.051 +0.035 +0.030 | +3.8 | 5 of 5 | 8.14 | 0.001 | 0.0625 |

DM is higher in all five folds in every setting, for the fraction (above), R2 and Spearman (CSV). With five folds the exact Wilcoxon test cannot go below p = 0.0625, so it cannot reach 0.05 even when all signs agree; the paired t test is below 0.05 in all four settings. The n = all block gain survives: DM is higher in 5 of 5 folds by 4.9 points on average (paired t p = 0.016), a small gain compared with the 16 points at n = 1000. The folds share training cells, so these p-values are optimistic.

## 2e: literature check on count likelihoods for neighbor composition

Details and sources in `experiments/09_transfer_lopo/NOTES.md`. From the papers' own pages, abstracts and secondary summaries (no methods sections read): none of NCEM, Nicheformer, CellCharter, BANKSY or ENVI was seen to model neighbor composition with a multinomial or Dirichlet-multinomial likelihood as a prediction target; NCEM conditions expression on composition (the reverse direction), CellCharter and BANKSY use neighborhood information as clustering features, ENVI uses a covariance representation, and Nicheformer predicts composition but its loss could not be confirmed. The nearest statistics are FICT (a multinomial on neighbor counts given a latent class, in an unsupervised cell-typing model) and TopSpace (Dirichlet priors in a topic model). Reading the Nicheformer methods and the NCEM and ENVI code is needed before claiming the head is new.

## Rung 3: the production model, DM head plus MMD alignment to scRNA

`step9_r3_production.ipynb`. Loss = DM negative log-likelihood + lambda x MMD between hidden features of Xenium and scRNA batches (the STEP6 term; lambda = 0 is the DM head without alignment and reproduces 2b exactly, lambda = 1 is the STEP6 setting, lambda = 10 a sensitivity check). Paired Xenium cells at n = 1000 and n = all, five folds, same splits as 2b. (b) to (d) use block holdout.

**(a) In-distribution cost of alignment** (held-out Xenium, mean over five folds; domain AUC is how well a logistic regression separates held-out Xenium from scRNA in hidden space, 1.0 = fully separable, 0.5 = aligned):

| holdout | n | lambda | fraction of ceiling | Spearman | R2 | domain AUC |
|---|---|---|---|---|---|---|
| block | 1000 | 0 | 64% | 0.366 | 0.263 | 1.00 |
| block | 1000 | 1 | 65% | 0.362 | 0.265 | 0.93 |
| block | 1000 | 10 | 60% | 0.348 | 0.247 | 0.88 |
| block | all | 0 | 85% | 0.401 | 0.348 | 1.00 |
| block | all | 1 | 84% | 0.399 | 0.344 | 0.90 |
| block | all | 10 | 82% | 0.394 | 0.336 | 0.84 |
| random | 1000 | 0 | 72% | 0.398 | 0.313 | 1.00 |
| random | 1000 | 1 | 71% | 0.395 | 0.308 | 0.92 |
| random | 1000 | 10 | 66% | 0.382 | 0.287 | 0.83 |
| random | all | 0 | 91% | 0.439 | 0.394 | 1.00 |
| random | all | 1 | 90% | 0.436 | 0.391 | 0.78 |
| random | all | 10 | 89% | 0.433 | 0.383 | 0.72 |

Alignment at the STEP6 setting costs 1.1 points of the ceiling on block at n = all (85% to 84%), and -0.5 points at n = 1000 (within noise); lambda = 10 costs 3 points at n = all. The hidden-space domain AUC falls from about 1.0 to 0.90 (block) and 0.78 (random), so the alignment is partial.

**(b) Distance of predicted scRNA compositions from the held-out Xenium compositions** (STEP6 definition, sd units, block holdout):

| n | lambda | all cells | within matched subtypes |
|---|---|---|---|
| 1000 | 0 | 0.594 | 0.762 |
| 1000 | 1 | 0.461 | 0.713 |
| 1000 | 10 | 0.442 | 0.706 |
| all | 0 | 0.597 | 0.720 |
| all | 1 | 0.355 | 0.639 |
| all | 10 | 0.366 | 0.670 |

For reference, the STEP6 paired encoder had 0.532 and 0.768 without a domain term and 0.406 and 0.715 with MMD, and the scRNA-first model of 8.3 had 0.727 and 0.745. With alignment the DM head moves the all-cell distance from 0.60 to 0.36 and the within-subtype distance from 0.72 to 0.64 (n = all), a gap that is still far from zero; no per-cell transfer to scRNA is claimed.

**(c) Abstention with the DM log-likelihood** (threshold flags 10 percent of the 1,000 validation cells; block folds):

| n | lambda | false-alarm rate on held-out Xenium blocks (nominal 0.10) | detection rate on scRNA |
|---|---|---|---|
| 1000 | 0 | 0.104 | 0.544 |
| 1000 | 1 | 0.102 | 0.233 |
| 1000 | 10 | 0.098 | 0.171 |
| all | 0 | 0.107 | 0.868 |
| all | 1 | 0.104 | 0.155 |
| all | 10 | 0.105 | 0.164 |

The false-alarm rate on held-out blocks is 0.098 to 0.107 in every variant, so the score is calibrated across blocks with or without alignment. The detection rate on scRNA changes completely with alignment: without it the score flags 87 percent of scRNA cells at n = all (the platform shift is visible), with the STEP6 term 16 percent. The alignment hides the platform shift from the abstention score, and the remaining flags concentrate on subtypes without a Xenium counterpart (n = all, summed over folds; fraction of the subtype flagged):

| scRNA subtype | cells | present in Xenium labels | no alignment | lambda = 1 | lambda = 10 |
|---|---|---|---|---|---|
| mg_4_1 | 21 | no | 0.99 | 0.61 | 0.70 |
| granulocyte | 245 | yes | 1.00 | 0.48 | 0.37 |
| mg_1_2 | 302 | no | 0.99 | 0.18 | 0.27 |
| mg_1_3 | 256 | yes | 0.90 | 0.03 | 0.04 |
| mg_1_1 | 341 | yes | 0.78 | 0.02 | 0.04 |
| monocyte | 17 | yes | 0.79 | 0.01 | 0.08 |
| dc | 4 | yes | 0.90 | 0.00 | 0.00 |
| mac_5_1_2 | 34 | yes | 0.25 | 0.00 | 0.00 |
| mac_5_1_3 | 45 | yes | 0.40 | 0.00 | 0.01 |
| mac_prolif | 3 | no | 0.60 | 0.00 | 0.00 |
| mg_prolif | 19 | yes | 0.67 | 0.00 | 0.00 |

![flag rates by alignment and by scRNA subtype](../../experiments/09_transfer_lopo/fig_r3_flags.png)

Two separate questions, not a trade-off. First, is there a platform shift between Xenium and scRNA? Yes, always: before alignment the hidden-space domain AUC is 1.00, so a score that flags 87 percent of scRNA cells only repeats that fact and is not something the flag needs to answer. The alignment is the response to it. Second, after alignment, which scRNA cells remain untrustworthy? The flag answers that: it detects unseen or rare subtypes (mg_4_1 61 percent flagged, granulocyte 48 percent, mg_1_2 18 percent; the first and last have no Xenium counterpart, granulocyte has only 80 Xenium cells) and flags 0 to 4 percent of the well-represented shared subtypes (mg_1_1, mg_1_3, mac_5_1_2, mac_5_1_3, mg_prolif, dc, monocyte). What it does not detect is residual distortion within the shared subtypes: those cells are not flagged, yet the within-subtype distance to Xenium is still 0.64 sd (n = all), and that is what the distance in (b) reports. The flag therefore says which subtypes to leave out, the within-subtype distance says how far the rest are from Xenium, and neither says that a particular unflagged cell is predicted correctly.

**(d) Conformal interval from the DM predictive variance.** Per composition type, the interval is the DM expected fraction plus or minus q times the DM predictive standard deviation (p(1-p)(N0+A)/(N0(1+A)) with N0 = 6), where q is the 90 percent split-conformal quantile of |truth - prediction| / standard deviation on the 1,000 validation cells; coverage is measured on the held-out blocks:

| n | lambda | coverage per type (mean over 11 types, nominal 0.90) | all 11 types inside their intervals | mean interval width |
|---|---|---|---|---|
| 1000 | 0 | 0.896 | 0.344 | 0.194 |
| 1000 | 1 | 0.896 | 0.339 | 0.195 |
| 1000 | 10 | 0.897 | 0.332 | 0.199 |
| all | 0 | 0.892 | 0.340 | 0.178 |
| all | 1 | 0.891 | 0.338 | 0.178 |
| all | 10 | 0.892 | 0.340 | 0.182 |

Marginal per-type coverage is 0.891 on held-out blocks (n = all, lambda = 1), per type from 0.88 to 0.91, essentially unchanged by alignment, so it holds under the block shift. This is per-type marginal coverage: each type's interval covers that type's measured fraction about 90 percent of the time, not a joint statement (all 11 types fall inside their intervals together for only 34 percent of cells). Trivially covered types: OPC (zero in 99%, coverage 0.89), astrocyte (zero in 95%, coverage 0.88), neurons (zero in 97%, coverage 0.89). For a type that is zero in at least 90 percent of cells a zero lies inside any interval that contains 0, so the coverage of those types (shown above) says little; types that are zero in 85 to 87 percent of cells (microglia 87%, pericytes 86%) are largely trivial as well. The informative coverage is that of the remaining types (zero in 10 to 85 percent of cells: endothelial, fibroblast, lymphoid, myeloid, neoplastic, oligodendrocyte), where per-type coverage is endothelial 0.89, fibroblast 0.90, lymphoid 0.89, myeloid 0.89, neoplastic 0.90, oligodendrocyte 0.88. No coverage claim is made for scRNA, where there is no truth.

Rung 4 not started.

## R-series: leave-one-patient-out, label shift, scRNA biology, per-patient transfer, audit

### R1. Leave-one-patient-out (LOPO) DM

The DM head is trained on the Xenium myeloid cells of three patients (block-held-out validation cells for early stopping) and scored on the held-out spatial blocks of the fourth patient, five block folds. Within patient is the same head trained and tested inside the patient (STEP9 setting).

| unseen patient | split-half ceiling (R2 scale, Spearman-Brown) | within-patient DM | LOPO DM (pooled scaling) | LOPO DM (own-statistics scaling) | LOPO kNN | LOPO subtype mean | Spearman within | Spearman LOPO |
|---|---|---|---|---|---|---|---|---|
| SNU18 | 0.43 | 77% | 17% | 10% | -10% | -26% | 0.42 | 0.33 |
| SNU21 | 0.41 | 85% | 63% | 33% | 34% | -20% | 0.40 | 0.38 |
| SNU25 | 0.29 | 79% | 30% | -6% | 8% | -62% | 0.37 | 0.33 |
| SNU33 | 0.60 | 76% | 54% | 39% | 43% | -10% | 0.49 | 0.46 |

Cells in the five middle columns are the fraction of the patient's own ceiling reached (mean of five block folds); Spearman is the mean over composition types. Caption: the ceilings differ by patient, from 0.29 (SNU25) to 0.60 (SNU33), so a fraction of the ceiling is a fraction of a different number in each row. Pooled scaling uses the training patients' expression mean and sd; own-statistics scaling standardizes the unseen patient with its own statistics.

![LOPO results](../../experiments/09_transfer_lopo/fig_r1_lopo.png)

LOPO loses 22% to 60% of the ceiling relative to within patient. Rank agreement (Spearman) drops far less, from 0.42 to 0.33 for SNU18 for example, so most of the loss is in calibration (level and scale of the predicted fractions), not in ordering. The DM head beats kNN and the subtype mean for every unseen patient. Own-statistics scaling is worse than pooled scaling for all four patients, so per-patient re-standardization of expression does not repair the loss.

### R4. Label-shift correction for the unseen patient (Finding 1)

Using only the unseen patient's cell-type frequencies (share of each of the 11 types among the labeled cells of its Xenium sections, no neighbor information), one multiplicative factor per composition type is fitted (iterative proportional fitting) so that the mean predicted composition over the patient's myeloid cells equals those frequencies; predictions are renormalized to the simplex and then scored. The oracle prior column sets the target to the measured mean neighbor composition of the unseen myeloid cells. It uses neighbor information, so it is not deployable; it bounds what any prior correction could give.

| unseen patient | within-patient DM | LOPO DM uncorrected | LOPO DM label-shift corrected | oracle prior (reference, not deployable) | KL(patient frequencies, pooled training frequencies) | loss, within minus LOPO |
|---|---|---|---|---|---|---|
| SNU18 | 77% | 17% | 10% | 28% | 0.17 | 60% |
| SNU21 | 85% | 63% | 44% | 74% | 0.36 | 22% |
| SNU25 | 79% | 30% | 51% | 55% | 0.54 | 49% |
| SNU33 | 76% | 54% | -229% | 58% | 0.76 | 22% |

Fraction of the patient's own ceiling (ceiling range 0.29 to 0.60, mean of five block folds). Spearman, same order (within-patient DM, LOPO uncorrected, LOPO corrected):

| unseen patient | within | LOPO uncorrected | LOPO corrected |
|---|---|---|---|
| SNU18 | 0.417 | 0.328 | 0.321 |
| SNU21 | 0.401 | 0.381 | 0.371 |
| SNU25 | 0.369 | 0.331 | 0.332 |
| SNU33 | 0.491 | 0.458 | 0.399 |

**Finding 1.** The label-shift correction from the patient's own type frequencies helps one patient of four (SNU25, 30% to 51%), hurts SNU18 and SNU21, and breaks SNU33 (-229%). Spearman barely moves, so the correction changes level, not ordering. SNU33 fails because the frequency of its labeled cells is 71% neoplastic while the neighborhoods of its myeloid cells are only 12% neoplastic: the frequencies of all cells are a different quantity from the composition around myeloid cells, and forcing the mean to the wrong target pushes every prediction. Even the oracle prior recovers only 4% (SNU33), 10% (SNU21), 11% (SNU18) and 25% (SNU25) of the ceiling, in points, out of losses of 22%, 22%, 60% and 49%. The size of the correction does not track the loss: KL is smallest for SNU18 (0.17) which has the largest loss (60%), and largest for SNU33 (0.76) whose loss is 22%. Most of the LOPO loss is therefore not a shift in the type frequencies.

The same correction on scRNA (R4b, aligned DM + MMD predictions, scRNA type frequencies) is in the table below with R4c.

### R4b and R4c. The same correction on scRNA

The aligned DM + MMD predictions on each patient's scRNA myeloid cells (mean of the five fold models of the R3 per-patient run) are corrected so that their mean composition equals (b) the patient's scRNA type frequencies, or (c) the matched patient's Xenium type frequencies, the tissue prior. Distance is the STEP6 definition (Wasserstein distance per composition type over the sd of that type in the Xenium reference, mean over types; within matched subtypes weighted by scRNA cell count), reference all Xenium myeloid cells of the patient. Zero frequencies are floored at 0.001 before renormalizing.

| patient | within-subtype: uncorrected | R4b scRNA frequencies | R4c Xenium frequencies | all-cell: uncorrected | R4b | R4c |
|---|---|---|---|---|---|---|
| SNU18 | 0.514 | 0.759 | 0.516 | 0.356 | 0.845 | 0.400 |
| SNU21 | 0.715 | 0.874 | 0.727 | 0.354 | 0.831 | 0.432 |
| SNU25 | 0.422 | 0.554 | 0.462 | 0.397 | 0.573 | 0.435 |
| SNU33 | 0.462 | 0.558 | 0.636 | 0.347 | 0.618 | 0.640 |

Both corrections raise the distance for every patient, in both distances. R4b is the larger harm (within-subtype +0.10 to +0.24 sd) because scRNA frequencies are dissociation-biased: astrocytes, neurons, OPC and pericytes are absent from the scRNA labels and tumor and microglia shares reflect what survived dissociation, which needs factors up to e^5.4. R4c uses the tissue prior and needs smaller factors (up to e^3.4), and changes the within-subtype distance by +0.002 to +0.174 sd (SNU18 and SNU21 near zero, SNU25 +0.04, SNU33 +0.17). It does not help anywhere. The reason is the one seen in R4: the Xenium frequency of a type among all cells is not the neighbor composition of the myeloid cells (71% neoplastic in SNU33 against a predicted mean of 12%). Caveat for R4b: scRNA frequencies are dissociation-biased, so R4b is a statement about what happens if dissociated frequencies were trusted, not a recommended step.

### R5. Why SNU18 was not flagged (Finding 2)

For each LOPO fold the hidden-space domain AUC (logistic regression, training patients against the unseen patient, 5-fold cross-validated) is placed next to the DM-likelihood flag rate on the unseen patient's held-out blocks (threshold at the 10 percent quantile of the validation cells, so nominal 0.10) and the accuracy loss. Means over five folds; per-fold values are in `results_r5_table.csv` and the notebook.

| unseen patient | hidden-space domain AUC | DM flag rate (nominal 0.10) | accuracy loss, fraction of ceiling | KL(patient, pooled) |
|---|---|---|---|---|
| SNU18 | 0.969 | 0.125 | 60% | 0.17 |
| SNU21 | 0.952 | 0.042 | 22% | 0.36 |
| SNU25 | 0.945 | 0.103 | 49% | 0.54 |
| SNU33 | 0.970 | 0.492 | 22% | 0.76 |

Per LOPO fold (D4; fold = block repeat 0 to 4; accuracy loss = within-patient minus LOPO fraction of that patient's ceiling):

| unseen patient | fold | hidden-space domain AUC | DM flag rate (nominal 0.10) | within-patient fraction | LOPO fraction | accuracy loss |
|---|---|---|---|---|---|---|
| SNU18 | 0 | 0.969 | 0.125 | 79% | 31% | 48% |
| SNU18 | 1 | 0.973 | 0.150 | 81% | 21% | 61% |
| SNU18 | 2 | 0.970 | 0.199 | 77% | 18% | 59% |
| SNU18 | 3 | 0.969 | 0.131 | 80% | 12% | 68% |
| SNU18 | 4 | 0.963 | 0.022 | 67% | 5% | 62% |
| SNU21 | 0 | 0.953 | 0.111 | 87% | 67% | 20% |
| SNU21 | 1 | 0.956 | 0.053 | 89% | 68% | 21% |
| SNU21 | 2 | 0.952 | 0.024 | 96% | 69% | 28% |
| SNU21 | 3 | 0.954 | 0.005 | 58% | 35% | 23% |
| SNU21 | 4 | 0.944 | 0.019 | 97% | 78% | 19% |
| SNU25 | 0 | 0.937 | 0.225 | 89% | 58% | 31% |
| SNU25 | 1 | 0.943 | 0.052 | 65% | 23% | 42% |
| SNU25 | 2 | 0.944 | 0.116 | 82% | 28% | 54% |
| SNU25 | 3 | 0.949 | 0.046 | 80% | 38% | 43% |
| SNU25 | 4 | 0.952 | 0.077 | 80% | 3% | 77% |
| SNU33 | 0 | 0.967 | 0.811 | 74% | 37% | 37% |
| SNU33 | 1 | 0.969 | 0.186 | 73% | 59% | 14% |
| SNU33 | 2 | 0.975 | 0.324 | 70% | 58% | 13% |
| SNU33 | 3 | 0.969 | 0.566 | 81% | 58% | 23% |
| SNU33 | 4 | 0.969 | 0.571 | 82% | 58% | 24% |

**Finding 2.** The DM likelihood detects covariate shift in expression, not shift in the composition prior. SNU33 is the first kind: its expression is unlike the training patients and 49% of its cells are flagged (above 0.18 in every fold, up to 0.81), with a loss of 22%. SNU18 is the case that was missed: it is flagged at 13%, which is the false-alarm rate, while it loses 60% of the ceiling, the largest loss of the four. The flag did not catch SNU18 and nothing here softens that.

**The SNU18 LOPO loss is unexplained.** The hypothesis that it is a shift in the composition prior was tested and rejected: SNU18's type frequencies are the closest to the pooled training frequencies (KL 0.17, the smallest of the four), and even the oracle prior of R4 (a correction that uses measured neighbor composition) recovers only 11 of its 60 points. The hidden-space domain AUC does not rank the patients by loss either (0.95 to 0.97 for all four). Harmonizing the expression across patients (D5) does not recover it. What is left is untested.

### R3. Per-patient scRNA transfer with DM + MMD

Per patient, the DM head is trained on that patient's Xenium myeloid cells (five block folds), without (lambda 0) and with (lambda 1) the STEP6 MMD term on the patient's scRNA cells. Within-subtype and all-cell distance are the STEP6 definition (sd units, reference all Xenium myeloid cells of the patient) averaged over the five fold models. Flag rate uses the 10 percent validation threshold on the DM log-likelihood; a scRNA cell is flagged when at least 3 of the 5 fold models flag it.

| patient | within-subtype distance, no alignment | with MMD | all-cell, no alignment | with MMD | false alarm on held-out Xenium (with MMD) | scRNA flag rate, no alignment | scRNA flag rate, with MMD | share of scRNA cells with a Xenium counterpart subtype |
|---|---|---|---|---|---|---|---|---|
| SNU18 | 0.558 | 0.528 | 0.510 | 0.361 | 0.118 | 0.668 | 0.179 | 73% |
| SNU21 | 0.715 | 0.639 | 0.587 | 0.354 | 0.104 | 0.880 | 0.161 | 75% |
| SNU25 | 0.574 | 0.445 | 0.538 | 0.421 | 0.083 | 0.104 | 0.122 | 80% |
| SNU33 | 0.682 | 0.540 | 0.575 | 0.512 | 0.134 | 0.714 | 0.326 | 53% |

MMD lowers the within-subtype distance in all four patients (SNU18 0.56 to 0.53, SNU21 0.72 to 0.64, SNU25 0.57 to 0.44, SNU33 0.68 to 0.54); the drop is 0.03 (SNU18), 0.08 (SNU21), 0.13 (SNU25) and 0.14 (SNU33) sd, and the aligned distance stays at 0.44 to 0.64 sd. Without alignment the novelty flag fires on 67%, 88% and 71% of the scRNA cells of SNU18, SNU21 and SNU33 and on 10% for SNU25, which is a platform shift. After alignment it falls to 18%, 16% and 12%, and stays at 33% for SNU33.

**SNU33.** Only 53% of its scRNA cells belong to a subtype with Xenium cells in the training data (the share of subtypes is 73% for every patient: mg_4_1, mg_1_2 and mac_prolif have no Xenium counterpart anywhere; STEP7's 53 percent is a share of cells, not of subtypes). The two large no-counterpart subtypes are mg_1_2 (3520 cells) and mg_4_1 (1584 cells), and SNU33 holds 47% of its cells there. After alignment the flag rate is 2.39 on cells without a counterpart and 0.95 on cells with one; the latter is high mainly because mg_1_3 is flagged at 0.36 and mg_1_1 at 0.17. SNU18, SNU21 and SNU25 give 2.12/0.45, 1.04/0.72 and 0.88/0.54 on the same split (without/with a counterpart). The flag therefore detects unseen subtypes; within shared subtypes the within-subtype distance, not the flag, reports the residual distortion.

Flag rate by scRNA subtype with alignment, SNU18 / SNU25 / SNU33 (cells, Xenium cells of the training folds, flag rate):

SNU18

| subtype | scRNA cells | Xenium cells | flag rate |
|---|---|---|---|
| mg_4_1 | 471 | 0 | 0.64 |
| granulocyte | 51 | 462 | 0.55 |
| mg_1_2 | 772 | 0 | 0.30 |
| dc | 84 | 2672 | 0.17 |
| mg_1_3 | 359 | 829 | 0.12 |
| mg_1_1 | 2556 | 1997 | 0.08 |
| mg_prolif | 45 | 634 | 0.07 |
| mac_5_1_2 | 174 | 8370 | 0.03 |
| mac_5_1_3 | 104 | 2422 | 0.03 |
| monocyte | 38 | 761 | 0.03 |
| mac_prolif | 3 | 0 | 0.00 |

SNU25

| subtype | scRNA cells | Xenium cells | flag rate |
|---|---|---|---|
| monocyte | 72 | 740 | 0.57 |
| granulocyte | 65 | 77 | 0.38 |
| mg_4_1 | 128 | 0 | 0.30 |
| mac_prolif | 188 | 0 | 0.21 |
| mg_1_3 | 257 | 3892 | 0.18 |
| mac_5_1_3 | 379 | 384 | 0.16 |
| dc | 42 | 973 | 0.12 |
| mg_1_2 | 278 | 0 | 0.10 |
| mg_1_1 | 1267 | 6595 | 0.05 |
| mg_prolif | 66 | 1297 | 0.05 |
| mac_5_1_2 | 158 | 20941 | 0.03 |

SNU33

| subtype | scRNA cells | Xenium cells | flag rate |
|---|---|---|---|
| mg_4_1 | 1584 | 0 | 0.59 |
| granulocyte | 91 | 391 | 0.45 |
| mg_1_2 | 3520 | 0 | 0.43 |
| mg_1_3 | 929 | 2076 | 0.36 |
| mg_1_1 | 4119 | 2639 | 0.17 |
| mac_prolif | 4 | 0 | 0.15 |
| mg_prolif | 24 | 451 | 0.04 |
| dc | 113 | 361 | 0.02 |
| mac_5_1_3 | 65 | 1572 | 0.02 |
| monocyte | 174 | 419 | 0.01 |
| mac_5_1_2 | 172 | 6182 | 0.00 |

![flag rates per patient](../../experiments/09_transfer_lopo/fig_r3p_flags.png)

### R2. Does the transferred niche carry biological meaning outside the 347-gene panel? (as run: correlation across all cells)

On the unflagged scRNA cells (aligned DM + MMD model of R3, flagged when at least 3 of 5 fold models flag), the aligned predicted composition (11 types plus four groups: tumor, vascular, immune, neural) is correlated (Spearman, rank-standardized) with full-transcriptome expression of genes outside the panel and detected in at least 10 percent of the cells. For each gene set the statistic is the AUC of the set's correlations against all other genes. The null shuffles the predicted compositions among cells of the same subtype (B = 300), which keeps the subtype-to-composition relation and breaks the cell-to-cell link. Multiple testing: Benjamini-Hochberg within patient. Gene sets are the Ivy GAP signatures of Sonpatki et al. (Supplementary Data 7: CT, CT_control, HBV_ccGSC, LE_GM, LE_WM, MVP, PAN, PNZ_ccGSC, up to 50 genes each, outside the panel). **The Greenwald 2024 layer gene lists could not be obtained from the paper files available here, so that part of the test was not run.** No student model was built.

| patient | unflagged cells | genes tested | tests | nominal p < 0.05 | FDR < 0.05 |
|---|---|---|---|---|---|
| SNU18 | 3873 of 4657 | 7058 | 90 | 14 (about 4 by chance) | 8 |
| SNU21 | 1085 of 1287 | 5260 | 60 | 9 (about 3 by chance) | 0 |
| SNU25 | 2566 of 2900 | 6473 | 90 | 12 (about 4 by chance) | 0 |
| SNU33 | 7586 of 10795 | 4634 | 60 | 31 (about 3 by chance) | 23 |

SNU21 first, as specified (six strongest of 60 tests):

| component | gene set | genes | AUC observed | AUC null mean | p | FDR |
|---|---|---|---|---|---|---|
| pericytes | PNZ_ccGSC | 25 | 0.591 | 0.521 | 0.0033 | 0.100 |
| vascular | PNZ_ccGSC | 25 | 0.696 | 0.621 | 0.0033 | 0.100 |
| endothelial | PNZ_ccGSC | 25 | 0.553 | 0.510 | 0.0066 | 0.100 |
| fibroblast | PNZ_ccGSC | 25 | 0.753 | 0.698 | 0.0066 | 0.100 |
| oligodendrocyte | CT_control | 12 | 0.335 | 0.433 | 0.0133 | 0.159 |
| neural | CT_control | 12 | 0.336 | 0.431 | 0.0166 | 0.166 |

**Result.** Not a pass. SNU21, the planned first test, has no test at FDR 0.05 (smallest FDR 0.100); 9 of 60 reach p < 0.05 where about 3 are expected. SNU25 also has none (smallest FDR 0.060). SNU18 has 8 and SNU33 23 tests at FDR 0.05, but the sign is not stable across patients: of the 60 component and gene-set pairs tested in all four patients only 6 point the same way in all four. The most repeated signal is that vascular, pericyte and fibroblast components go with the perinecrotic-zone set PNZ_ccGSC in three of four patients (SNU25 goes the opposite way), which is a stromal and vascular signal, not a niche-specific one, and could come from composition alone. The many hits in SNU33 come with a null sd near 0.01 (7586 cells), so they reflect power at that cell count, not a larger effect: observed AUCs there mostly sit within about 0.1 of the null mean. Statement: the evidence that the transferred composition carries expression structure outside the panel is weak and inconsistent in this test, and it is not a demonstration of biological meaning. Per-patient tables are in `results_r2e_enrichment.csv`. **R2 did not partial out subtype in the statistic**: the correlations were taken across all unflagged cells and only the null shuffled within subtype, so subtype-level differences entered the observed correlations. R2f below reruns it within subtype.

SNU33 (largest count, six strongest):

| component | gene set | genes | AUC observed | AUC null mean | p | FDR |
|---|---|---|---|---|---|---|
| neural | HBV_ccGSC | 37 | 0.313 | 0.399 | 0.0033 | 0.009 |
| neurons | HBV_ccGSC | 37 | 0.333 | 0.387 | 0.0033 | 0.009 |
| oligodendrocyte | HBV_ccGSC | 37 | 0.308 | 0.390 | 0.0033 | 0.009 |
| immune | HBV_ccGSC | 37 | 0.704 | 0.620 | 0.0033 | 0.009 |
| immune | PNZ_ccGSC | 24 | 0.615 | 0.573 | 0.0033 | 0.009 |
| OPC | PNZ_ccGSC | 24 | 0.361 | 0.418 | 0.0033 | 0.009 |

### R2f. R2 rerun within subtype

The statistic is now computed inside each subtype: expression and predicted components are rank-standardized within each subtype (subtypes with fewer than 30 unflagged cells dropped), so the correlation is the cell-count-weighted mean of within-subtype Spearman correlations; the null still shuffles predictions within subtype (B = 300), BH FDR within patient. Everything else is as in R2 (same cells, genes, Ivy GAP sets of Sonpatki et al.; no Greenwald lists).

| patient | FDR < 0.05 in R2 (across cells) | tests | nominal p < 0.05 in R2f | FDR < 0.05 in R2f |
|---|---|---|---|---|
| SNU18 | 8 | 90 | 20 (about 4 by chance) | 12 |
| SNU21 | 0 | 60 | 25 (about 3 by chance) | 8 |
| SNU25 | 0 | 90 | 27 (about 4 by chance) | 24 |
| SNU33 | 23 | 60 | 27 (about 3 by chance) | 18 |

SNU21 first (seven strongest of 60):

| component | gene set | genes | AUC observed | AUC null mean | p | FDR |
|---|---|---|---|---|---|---|
| tumor | PAN | 32 | 0.721 | 0.503 | 0.0033 | 0.028 |
| tumor | PNZ_ccGSC | 25 | 0.751 | 0.498 | 0.0033 | 0.028 |
| fibroblast | PNZ_ccGSC | 25 | 0.734 | 0.498 | 0.0033 | 0.028 |
| neoplastic | PNZ_ccGSC | 25 | 0.751 | 0.498 | 0.0033 | 0.028 |
| neurons | HBV_ccGSC | 36 | 0.218 | 0.498 | 0.0033 | 0.028 |
| neoplastic | PAN | 32 | 0.721 | 0.503 | 0.0033 | 0.028 |
| OPC | HBV_ccGSC | 36 | 0.290 | 0.501 | 0.0033 | 0.028 |

**What changed.** With the statistic within subtype, every patient has enrichment above the shuffled-prediction null (SNU21 8, SNU18 12, SNU25 24, SNU33 18 tests at FDR 0.05, against 0, 8, 0 and 23 in R2). So the R2 result for SNU21 and SNU25 ("no test at FDR 0.05") does not survive the within-subtype statistic; R2 as run was a weaker test. The hits fall on the three sets HBV_ccGSC (24), PNZ_ccGSC (25) and PAN (13).

**What did not change.** The hits are not a stable pattern across patients. Of the 60 component and gene-set pairs tested in all four patients, 8 point the same way in all four, and 0 of them have an AUC at least 0.1 from the null mean in all four. The components are not independent (tumor and neoplastic are the same variable, the groups are sums of types, and the 11 fractions sum to one), so the hit counts overstate the number of independent findings. The pairs with the same sign in every patient (AUC minus null mean):

| component | gene set | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|---|
| astrocyte | HBV_ccGSC | -0.01 | -0.20 | -0.37 | -0.22 |
| immune | HBV_ccGSC | +0.07 | +0.16 | +0.42 | +0.26 |
| microglia | PAN | -0.14 | -0.06 | -0.21 | -0.14 |
| myeloid | HBV_ccGSC | +0.09 | +0.18 | +0.42 | +0.24 |
| neoplastic | HBV_ccGSC | -0.08 | -0.18 | -0.34 | -0.10 |
| neurons | HBV_ccGSC | -0.02 | -0.28 | -0.36 | -0.20 |
| oligodendrocyte | PAN | -0.14 | -0.12 | -0.03 | -0.01 |
| tumor | HBV_ccGSC | -0.08 | -0.18 | -0.34 | -0.10 |

Statement: within subtype, the predicted composition of unflagged scRNA cells is associated with Ivy GAP signature genes outside the panel in every patient, which is a weak positive for the transfer carrying information beyond the panel genes the model sees. It is not a demonstration: the direction is not consistent across patients, the gene sets are bulk anatomical signatures that may not describe a myeloid cell's response, and the Greenwald layer lists were not available. R2 as run was negative for SNU21 and SNU25; R2f is mixed. Both are reported.

### D3. Within-panel replication

For each patient, the Spearman correlation of each of the 347 panel genes with each composition component was computed within subtype and averaged over subtypes (weights: the patient's unflagged scRNA cells per subtype; subtypes with at least 30 cells on both sides). In Xenium the component is the measured neighbor composition; in the same patient's unflagged scRNA cells it is the aligned DM model's predicted composition. The table gives the correlation between the 347-long Xenium and scRNA vectors (Pearson; Spearman mean also shown) across components, against a null that shuffles the predicted compositions within subtype (B = 500).

| patient | subtypes used | mean correlation (Pearson) | lowest component | highest component | mean Spearman | null mean (sd) | components above the null (p < 0.05) |
|---|---|---|---|---|---|---|---|
| SNU18 | 7 | 0.44 | 0.27 (endothelial) | 0.57 (microglia) | 0.39 | -0.000 (0.068) | 15 of 15 |
| SNU21 | 5 | 0.36 | 0.08 (fibroblast) | 0.53 (tumor) | 0.30 | +0.001 (0.067) | 14 of 15 |
| SNU25 | 8 | 0.37 | 0.25 (fibroblast) | 0.59 (myeloid) | 0.33 | -0.000 (0.061) | 15 of 15 |
| SNU33 | 7 | 0.24 | 0.16 (OPC) | 0.40 (myeloid) | 0.25 | +0.002 (0.059) | 15 of 15 |

![within-panel replication](../../experiments/09_transfer_lopo/fig_d3_replication.png)

The gene-composition relations measured in Xenium reappear in scRNA through the transferred model: almost every component is well above a null centered at zero with an sd of about 0.06, in all four patients. SNU33 is the weakest (mean 0.24) and SNU18 the strongest (0.44); fibroblast in SNU21 is the lowest single value (0.08). This is a check that the transferred function behaves like the measured relation inside the panel. It is not independent evidence of biology: the predicted composition is computed from the same panel genes in the scRNA cell, so some agreement is built in. R2 and R2f test genes outside the panel for that reason. R2 did not partial out subtype; R2f does, and is reported above.

### D5. Cross-patient integration with Harmony

Harmony (patient as batch) on 50 principal components of the 347 shared genes of all 122,684 Xenium myeloid cells of the four patients (expression only; it sees the unseen patient's expression but no labels), then the DM head (same training as R1, 50-dimensional input) trained on three patients and scored on the fourth, five block folds. The unharmonized arm uses the same 50 PCs without Harmony, so the effect of Harmony is separate from the effect of reducing to 50 components. Patient separability in the embedding (mean one-vs-rest AUC): 0.99 before Harmony, 0.80 after.

| unseen patient | within-patient DM (R1) | LOPO DM, 347 genes (R1) | LOPO DM, 50 PCs, no Harmony | LOPO DM, Harmony | Spearman R1 | Spearman 50 PCs | Spearman Harmony | false alarm R1 / Harmony |
|---|---|---|---|---|---|---|---|---|
| SNU18 | 77% | 17% | 11% | -5% | 0.328 | 0.326 | 0.322 | 0.13 / 0.12 |
| SNU21 | 85% | 63% | 62% | 45% | 0.381 | 0.380 | 0.364 | 0.04 / 0.03 |
| SNU25 | 79% | 30% | 29% | 19% | 0.331 | 0.329 | 0.315 | 0.10 / 0.08 |
| SNU33 | 76% | 54% | 51% | 42% | 0.458 | 0.457 | 0.437 | 0.49 / 0.26 |

Fraction of the patient's own ceiling (range 0.29 to 0.60), mean of five folds; sd over folds is 0.10 to 0.20 for the LOPO arms (see the notebook).

**It does not help.** Harmony lowers the fraction of the ceiling in all four patients relative to R1 (-22, -18, -11 and -12 points for SNU18, SNU21, SNU25 and SNU33), and Spearman falls slightly. The 50 PCs alone cost a little (SNU33 51% against 54%), so most of the loss comes from Harmony itself. Harmony does remove much of the patient signal (separability 0.99 to 0.80), and SNU33's false-alarm rate falls from 0.49 to 0.26, but accuracy on composition falls, so what Harmony removes includes signal the head needs (the cause was not isolated). Aligning patients in expression space is not a route to better transfer here; the SNU18 loss is not recovered (-5%).

### C1. Cross-patient diagnosis of the LOPO loss

The LOPO DM models of R1 (pooled scaling, same seeds; the retrained fractions equal R1 to 1e-16) are scored on each unseen patient's held-out block cells. Per composition type: ordinary least squares of the **true on the predicted** composition (slope, intercept) and the correlation r, mean over the five folds; variance of the true composition on the held-out cells. The oracle affine column is the fraction of the ceiling reached after a per-type affine map fitted on the held-out cells themselves (an upper bound for any affine recalibration, not deployable).

| unseen patient | hidden-space domain AUC | DM flag rate | within-patient fraction | LOPO fraction | loss | oracle affine fraction | mean slope | mean abs intercept | mean r | sum of type variances |
|---|---|---|---|---|---|---|---|---|---|---|
| SNU18 | 0.969 | 0.125 | 77% | 17% | 60% | 50% | 0.68 | 0.028 | 0.36 | 0.225 |
| SNU21 | 0.952 | 0.042 | 85% | 63% | 22% | 79% | 0.85 | 0.014 | 0.47 | 0.209 |
| SNU25 | 0.945 | 0.103 | 79% | 30% | 49% | 68% | 1.01 | 0.026 | 0.43 | 0.190 |
| SNU33 | 0.970 | 0.492 | 76% | 54% | 22% | 64% | 0.98 | 0.014 | 0.52 | 0.300 |

Per type, slope / intercept / r (left four columns) and variance of the true composition (right four), order SNU18, SNU21, SNU25, SNU33:

| type | SNU18 | SNU21 | SNU25 | SNU33 | var SNU18 | var SNU21 | var SNU25 | var SNU33 |
|---|---|---|---|---|---|---|---|---|
| OPC | 0.13 / -0.000 / 0.13 | 0.46 / -0.000 / 0.28 | 3.16 / +0.009 / 0.23 | 0.05 / -0.000 / 0.09 | 0.0000 | 0.0004 | 0.0035 | 0.0002 |
| astrocyte | 0.96 / +0.004 / 0.22 | 0.79 / +0.001 / 0.43 | 0.53 / -0.001 / 0.33 | 1.48 / -0.005 / 0.58 | 0.0022 | 0.0029 | 0.0057 | 0.0188 |
| endothelial | 0.57 / +0.004 / 0.43 | 1.03 / -0.007 / 0.53 | 1.07 / -0.003 / 0.55 | 0.97 / -0.013 / 0.50 | 0.0046 | 0.0079 | 0.0081 | 0.0141 |
| fibroblast | 0.72 / -0.002 / 0.49 | 1.01 / +0.026 / 0.48 | 0.80 / -0.001 / 0.63 | 1.38 / -0.012 / 0.73 | 0.0075 | 0.0214 | 0.0041 | 0.0430 |
| lymphoid | 0.53 / +0.006 / 0.31 | 0.97 / +0.016 / 0.44 | 1.22 / +0.018 / 0.47 | 0.78 / -0.011 / 0.48 | 0.0132 | 0.0149 | 0.0123 | 0.0158 |
| microglia | 0.88 / +0.009 / 0.50 | 0.48 / -0.013 / 0.32 | 0.65 / +0.089 / 0.24 | 1.23 / +0.015 / 0.44 | 0.0190 | 0.0070 | 0.0298 | 0.0403 |
| myeloid | 0.82 / -0.025 / 0.51 | 1.03 / +0.033 / 0.56 | 0.72 / +0.135 / 0.41 | 1.11 / -0.028 / 0.62 | 0.0670 | 0.0730 | 0.0549 | 0.0729 |
| neoplastic | 0.57 / +0.146 / 0.29 | 1.25 / -0.020 / 0.51 | 0.59 / +0.011 / 0.36 | 1.16 / -0.012 / 0.54 | 0.0485 | 0.0284 | 0.0221 | 0.0392 |
| neurons | 0.54 / +0.005 / 0.12 | 0.74 / +0.000 / 0.51 | 0.65 / -0.001 / 0.50 | 0.73 / -0.013 / 0.50 | 0.0016 | 0.0042 | 0.0047 | 0.0124 |
| oligodendrocyte | 1.14 / +0.014 / 0.74 | 1.03 / -0.005 / 0.68 | 0.82 / -0.008 / 0.57 | 1.01 / -0.017 / 0.72 | 0.0297 | 0.0405 | 0.0411 | 0.0303 |
| pericytes | 0.63 / +0.086 / 0.14 | 0.60 / -0.001 / 0.40 | 0.85 / +0.002 / 0.41 | 0.89 / -0.013 / 0.53 | 0.0316 | 0.0083 | 0.0036 | 0.0132 |

**Label definitions (C1b, `step9_c1b_label_definitions.ipynb`).** The types are the `major` label of the authors' annotation table (Zenodo 21929980), one table for all samples (SNU18 = S6, SNU21 = EGFR-4, SNU25 = S1, S2, S5, S34, SNU33 = s1-3). All four patients have exactly the same 11 `major` labels and the same 48 `celltype` strings (no string is absent from any patient), and the `combine` column equals `major:celltype` for every labeled cell. Two differences exist. (1) The subtype string `gbmEndoPeri` is assigned to `endothelial` for some cells and to `pericytes` for others in every patient, in different proportions (49% endothelial in SNU18, 63% in SNU21, 23% in SNU25, 61% in SNU33). (2) Subtype membership differs by patient: the `Pericyte` subtype makes up 44% of SNU18's pericyte cells against 3% (SNU21), 30% (SNU25) and 6% (SNU33); DC is 18% of SNU18's myeloid cells against 1% to 4% elsewhere; and 6% of SNU18's table rows have no `major` label (those cells are dropped from compositions), against 1% to 2% in the others.

**Diagnosis.** The loss is not low target variance: SNU18's summed type variance (0.225) is in the range of the other patients (0.209 to 0.300), and per-type r is lower for low-variance types in general (Spearman 0.49 across the 44 patient-type cells) but not specifically in SNU18. It is not an inconsistency in the label vocabulary, which is the same in all four patients. It is partly affine miscalibration: for SNU18 the per-type mean slope is 0.68 (SNU21 0.85, SNU25 1.01, SNU33 0.98), the intercepts of neoplastic (+0.146) and pericytes (+0.086) are far from zero, and an oracle per-type affine map takes SNU18 from 17% to 50%, which is 33 of its 60 lost points (SNU25 38 of 49, SNU21 16 of 22, SNU33 10 of 22). The affine part is concentrated in pericytes: SNU18 has the highest pericyte variance of the four (0.0316 against 0.0083 to 0.0132), a true mean of 0.10 against a predicted 0.02, and r of 0.14. The remaining 27 points of the SNU18 loss are not explained by affine miscalibration. The SNU18-specific pericyte and endothelial labeling mix (the `Pericyte` subtype share, `gbmEndoPeri`, 6% unlabeled rows) is a candidate for what the model cannot transfer, but this analysis does not show it to be the cause.

### C2. Relative-niche target

An MLP (347-256-128-11, MSE) is trained on composition standardized per type within each training patient (against that patient's own mean and s.d.), LOPO, five repeats, same cells and seeds as R1. The unseen patient is scored two ways: own-stats (its true composition standardized with its own mean and s.d. from its non-test blocks, which uses its neighbor labels and is not deployable) and pooled-stats (the honest version: predictions mapped back with the three training patients' mean and s.d.). The ceiling is a split-half ceiling on the same standardized target (neighbors of each test cell split in two halves, standardized the same way, Spearman-Brown). Spearman does not depend on the standardization.

| unseen patient | within-patient DM (R1, raw) | LOPO DM (R1, raw) | C2 pooled-stats, honest (z scale) | C2 own-stats, not honest (z scale) | C2 raw fraction after mapping back | C2 within-patient MLP (z scale) | Spearman within (R1) | Spearman LOPO (R1) | Spearman C2 LOPO |
|---|---|---|---|---|---|---|---|---|---|
| SNU18 | 77% | 17% | -12% | 8% | 14% | 73% | 0.417 | 0.328 | 0.276 |
| SNU21 | 85% | 63% | 56% | 38% | 57% | 78% | 0.401 | 0.381 | 0.364 |
| SNU25 | 79% | 30% | 15% | -6% | 20% | 79% | 0.369 | 0.331 | 0.322 |
| SNU33 | 76% | 54% | 52% | 12% | 52% | 71% | 0.491 | 0.458 | 0.449 |

The relative target does not help. Honest pooled-stats fractions are -12%, 56%, 15% and 52% (SNU18, SNU21, SNU25, SNU33), against 17%, 63%, 30% and 54% for the raw LOPO DM, and Spearman is the same or slightly lower in all four. Even the non-deployable own-stats version, which gives the model the patient's own per-type mean and scale, is below R1 in all four patients (8%, 38%, -6%, 12%), so removing the patient-level mean and scale from the target does not make the within-patient pattern transfer. The fractions are on the standardized scale, where every type counts equally, including rare types such as OPC and neurons whose noise ceiling is low; they are not directly comparable to the raw fractions of R1, so the direct comparison is the raw fraction after mapping back (sixth column) and Spearman. **What is lost:** the absolute composition of a patient (its mean level and the scale of its spread per type), which in the honest version is replaced by the training patients' average. **What is kept:** the ordering of cells along each type within a patient. In these results the ordering is no better transferred than in R1 (Spearman 0.28, 0.36, 0.32, 0.45 against 0.33, 0.38, 0.33, 0.46 for R1).

### C3. Per-patient calibration from 200 paired cells

The LOPO DM predictions of C1 are recalibrated with a per-type affine map (true = a + b x predicted, clipped to [0, 1]) fitted on 200 random paired cells of the unseen patient, drawn from its non-test blocks of that fold so that the 200 never overlap the scored cells; five draws for each of the five folds (25 values per patient). The shift-only column fits only the intercept. Oracle affine (C1) is the same map fitted on the scored cells themselves.

| unseen patient | within-patient DM (R1) | LOPO DM (R1) | LOPO + shift, 200 cells | LOPO + affine, 200 cells | oracle affine (upper bound) | Spearman LOPO | Spearman after affine | Spearman within (R1) |
|---|---|---|---|---|---|---|---|---|
| SNU18 | 77% | 17% | 41% | 44% (sd 0.04) | 50% | 0.328 | 0.345 | 0.417 |
| SNU21 | 85% | 63% | 70% | 69% (sd 0.15) | 79% | 0.381 | 0.391 | 0.401 |
| SNU25 | 79% | 30% | 54% | 56% (sd 0.12) | 68% | 0.331 | 0.333 | 0.369 |
| SNU33 | 76% | 54% | 52% | 51% (sd 0.08) | 64% | 0.458 | 0.485 | 0.491 |

Fraction of the patient's own ceiling. Calibration on 200 paired cells recovers most of what an oracle affine map could for SNU18 (17% to 44%) and SNU25 (30% to 56%), helps SNU21 a little (63% to 69%), and does not help SNU33 (54% to 51%). In every patient it stays well below within-patient training (the gap is 33, 16, 23 and 25 points), and the draw-to-draw sd is large for SNU21 and SNU25 (0.15 and 0.12), since a slope fitted on 200 cells is noisy for rare types. Spearman moves by 0.00 to 0.03 only, so the gain is in level and scale, not in ordering. The calibration uses 200 Xenium cells with measured composition from the unseen patient, so it is not a zero-paired-cell method (the open question to the TA from STEP9).

### C4. Three-hypothesis biology test on scRNA (could not be run as designed with this panel)

Hypotheses (each with an expected positive sign): H1 hypoxia TAM program against the predicted neoplastic fraction (the 11 types have no necrosis class, so tumor-cell share is the stand-in, which is an assumption); H2 perivascular TAM program against the predicted vascular fraction (endothelial, pericytes, fibroblast); H3 homeostatic microglia program against the predicted non-neoplastic brain fraction (astrocyte, neurons, oligodendrocyte, OPC). Statistic: within each subtype (at least 50 unflagged cells), cells are put in quintiles of the predicted component and the Spearman correlation between quintile and the program score (`scanpy.tl.score_genes`, full-transcriptome log2 CPM) is taken; the patient value is the cell-weighted mean over subtypes; null from shuffling predictions within subtype (B = 500). Criterion: same sign and outside the null (two-sided p < 0.05) in all four patients.

**Gene verification (Sattiraju 2023, Kloosterman 2024, Antunes 2021, Hara 2021, Greenwald 2024, Liu 2024).** Read for the primary text where open; Antunes was read only via its abstract and a review, the Greenwald check used the preprint, and supplementary gene tables were not read, so several calls are weak. Kept with a named source: VEGFA, SLC2A1 (Sattiraju), BNIP3 (Antunes via review), HILPDA (Liu), NDRG1, CA9 (Greenwald, not myeloid-specific); GPNMB, APOE, APOC1 (Kloosterman), FABP5 (Antunes via review); LYVE1, CD163 (Sattiraju, with no overt expression among TAMs); P2RY12 (Kloosterman, Hara), TMEM119 (Sattiraju), SALL1 (Kloosterman), CX3CR1 (Hara, weak). **Dropped:** ADM, F13A1, FOLR2, SELENOP and SLC2A5 (not found in any of the six papers); LGALS3 and TREM2 (pan-macrophage module in Kloosterman, not lipid-specific); SPP1 (tumor ligand in Sattiraju, perinecrotic hypoxic mesenchymal signal in Liu); MRC1 (hypoxic TAM gene in Sattiraju, not perivascular); CSF1R (lower in mesenchymal macrophages in Hara). The paper citation for Sattiraju 2023 is "Hypoxic niches attract and sequester tumor-associated macrophages and cytotoxic T cells and reprogram them for immunosuppression"; the Liu 2024 paper is "Spatial transcriptomics reveals segregation of tumor cell states in glioblastoma and marked immunosuppression within the perinecrotic niche".

**Panel overlap.** Most verified genes are among the 347 panel genes and were removed (outside the panel only): VEGFA, BNIP3, HILPDA, CD163, P2RY12, TMEM119, CX3CR1 and GPNMB. The tested verified lists are H1 SLC2A1, NDRG1, CA9; **H2 LYVE1 only; H3 SALL1 only**. H2 and H3 are single-gene tests. No replacement outside the panel could be confirmed in the six papers.

| hypothesis | patient | genes | cells | Spearman (quintile vs score) | null 2.5 to 97.5% | p |
|---|---|---|---|---|---|---|
| H1 hypoxia TAM | SNU18 | 3 | 3767 | -0.072 | -0.034 to +0.031 | 0.002 |
| H2 perivascular TAM | SNU18 | 1 | 3767 | +0.129 | -0.032 to +0.031 | 0.002 |
| H3 homeostatic microglia | SNU18 | 1 | 3767 | +0.025 | -0.033 to +0.032 | 0.136 |
| H1 hypoxia TAM | SNU21 | 3 | 955 | +0.145 | -0.065 to +0.071 | 0.002 |
| H2 perivascular TAM | SNU21 | 1 | 955 | +0.081 | -0.062 to +0.055 | 0.016 |
| H3 homeostatic microglia | SNU21 | 1 | 955 | +0.064 | -0.055 to +0.058 | 0.032 |
| H1 hypoxia TAM | SNU25 | 3 | 2453 | +0.135 | -0.043 to +0.042 | 0.002 |
| H2 perivascular TAM | SNU25 | 1 | 2453 | -0.020 | -0.039 to +0.042 | 0.337 |
| H3 homeostatic microglia | SNU25 | 1 | 2453 | +0.039 | -0.040 to +0.038 | 0.060 |
| H1 hypoxia TAM | SNU33 | 3 | 7558 | -0.075 | -0.021 to +0.022 | 0.002 |
| H2 perivascular TAM | SNU33 | 1 | 7558 | +0.112 | -0.022 to +0.025 | 0.002 |
| H3 homeostatic microglia | SNU33 | 1 | 7558 | +0.020 | -0.020 to +0.023 | 0.074 |

![program scores across quintiles of the predicted component](../../experiments/09_transfer_lopo/fig_c4_programs.png)

**Result: this test could not be run as designed with this panel, so it is not a negative.** After removing the in-panel genes, H2 and H3 are single-gene programs (LYVE1 alone, SALL1 alone) and H1 has three genes, two of them only weakly supported, so there is no program to score for H2 and H3. For the record, the trends were: H1: signs -++- across SNU18, SNU21, SNU25, SNU33, outside the null in 4 of 4, but opposite in SNU18 and SNU33 (negative) and SNU21 and SNU25 (positive), so the hypoxia program does not follow the predicted tumor-cell fraction in a consistent direction. H2: signs ++-+, outside the null in 3 of 4, the sign flips in SNU25, and the program is a single gene. H3: positive in all four (++++) but outside the null in only 1 of 4 (SNU21; SNU25 p = 0.060, SNU33 p = 0.074), and it is a single gene with small effects (0.02 to 0.06). Sensitivity with the originally proposed genes (panel genes removed; no literature filter), same method:

| hypothesis | patient | genes | Spearman | p |
|---|---|---|---|---|
| H1 hypoxia TAM | SNU18 | 4 | -0.054 | 0.002 |
| H2 perivascular TAM | SNU18 | 4 | -0.021 | 0.234 |
| H3 homeostatic microglia | SNU18 | 3 | +0.158 | 0.002 |
| H1 hypoxia TAM | SNU21 | 4 | +0.115 | 0.002 |
| H2 perivascular TAM | SNU21 | 4 | -0.022 | 0.481 |
| H3 homeostatic microglia | SNU21 | 3 | +0.193 | 0.002 |
| H1 hypoxia TAM | SNU25 | 4 | +0.188 | 0.002 |
| H2 perivascular TAM | SNU25 | 4 | -0.146 | 0.002 |
| H3 homeostatic microglia | SNU25 | 3 | -0.055 | 0.010 |
| H1 hypoxia TAM | SNU33 | 4 | -0.140 | 0.002 |
| H2 perivascular TAM | SNU33 | 4 | +0.077 | 0.002 |
| H3 homeostatic microglia | SNU33 | 3 | +0.168 | 0.002 |

The original-list sensitivity gives the same picture (no consistent direction): H1 flips sign across patients again, H2 is negative in SNU18, SNU21 and SNU25, and H3 is positive in three patients but negative in SNU25 (p = 0.010). These numbers neither support nor refute the hypotheses. The version that can be run with this panel, with the in-panel marker genes held out of the model, is E2 below; testing genes beyond the panel needs a dataset with a larger spatial panel.

### E2. Held-out-marker biology test (within-panel validation)

The in-panel marker genes were removed from the model input (VEGFA, HILPDA, BNIP3 for hypoxia; CD163, MRC1 for perivascular; P2RY12, CX3CR1, TMEM119 for homeostatic microglia; SLC2A1, NDRG1, CA9, LYVE1 and F13A1 are not in the panel, so 339 of 347 genes remain). The per-patient aligned DM + MMD model of R3 was retrained on the remaining genes (SNU21 first, then the others; the marker-free model's within-subtype distance is 0.52, 0.65, 0.45, 0.52 sd for SNU18, SNU21, SNU25, SNU33 against 0.53, 0.64, 0.44, 0.54 with all genes, and its scRNA flag rate 17%, 14%, 13%, 32%). Each marker set is then scored from the held-out genes (mean per-gene z-score; rank-based statistics within subtype, so the two platforms' normalizations do not matter) and compared with the component it should track: hypoxia with neoplastic share (a stand-in, there is no necrosis class), perivascular with vascular share (endothelial, pericytes, fibroblast), homeostatic microglia with non-neoplastic brain share (astrocyte, neurons, oligodendrocyte, OPC). Statistic: within-subtype Spearman, averaged over subtypes shared by both datasets (at least 30 cells each, weights = the patient's unflagged scRNA counts), null by shuffling the component within subtype (B = 300). Step 1 (positive control) is in Xenium on cells held out in at least one block fold, against the measured composition; the marker-free model's prediction on the same cells is also shown. Step 2 is on the unflagged scRNA cells, against the model's predicted component. Criterion: in all four patients, scRNA has the sign of the Xenium measured association and at least half its magnitude.

| marker set | patient | Xenium measured | Xenium model-predicted | scRNA model-predicted | scRNA / Xenium measured | passes |
|---|---|---|---|---|---|---|
| hypoxia | SNU21 | +0.055 (p 0.033) | +0.057 | +0.083 (p 0.007) | +1.50 | yes |
| hypoxia | SNU18 | +0.051 (p 0.007) | +0.097 | +0.020 (p 0.282) | +0.40 | no |
| hypoxia | SNU25 | +0.088 (p 0.003) | +0.210 | +0.128 (p 0.003) | +1.46 | yes |
| hypoxia | SNU33 | -0.008 (p 0.505) | +0.004 | -0.000 (p 0.993) | +0.04 | no |
| perivascular | SNU21 | +0.025 (p 0.382) | +0.001 | -0.002 (p 0.953) | -0.09 | no |
| perivascular | SNU18 | -0.006 (p 0.721) | +0.024 | +0.124 (p 0.003) | -22.02 | no |
| perivascular | SNU25 | -0.016 (p 0.143) | -0.141 | -0.101 (p 0.003) | +6.34 | yes |
| perivascular | SNU33 | +0.129 (p 0.003) | +0.126 | +0.097 (p 0.003) | +0.75 | yes |
| homeostatic microglia | SNU21 | +0.310 (p 0.003) | +0.274 | +0.080 (p 0.020) | +0.26 | no |
| homeostatic microglia | SNU18 | +0.255 (p 0.003) | +0.360 | +0.115 (p 0.003) | +0.45 | no |
| homeostatic microglia | SNU25 | +0.078 (p 0.003) | +0.075 | -0.071 (p 0.003) | -0.91 | no |
| homeostatic microglia | SNU33 | +0.181 (p 0.003) | +0.245 | +0.194 (p 0.003) | +1.07 | yes |

![held-out-marker test](../../experiments/09_transfer_lopo/fig_e2_markers.png)

**Result: the criterion is not met for any set, and for two sets the test is not informative.** The positive control fails for **hypoxia** (Xenium association +0.06, +0.05, +0.09, -0.01 for SNU21, SNU18, SNU25, SNU33, none above 0.09 and SNU33 at zero) and for **perivascular** (+0.02, -0.01, -0.02, +0.13; SNU18 and SNU25 are not positive at all), so with these genes and these stand-in components the marker score does not track the measured composition even in Xenium, and a scRNA comparison cannot reproduce what is not there. (Perivascular is two genes, one of them, MRC1, contested.) The positive control works for **homeostatic microglia** (Xenium +0.31, +0.25, +0.08, +0.18, all significant; the marker-free model recovers the same association on held-out Xenium cells: +0.27, +0.36, +0.07, +0.25). In scRNA the association has the right sign in three patients and the wrong sign in SNU25 (-0.07), and reaches half the Xenium magnitude only in SNU33 (ratios 0.26, 0.45, -0.91, 1.07). The held-out genes are therefore recovered in Xenium from the other genes but the association transfers to scRNA weakly and not consistently. This is within-panel validation: the genes are panel genes hidden from the model. Testing genes beyond the panel needs a dataset with a larger spatial panel.

### E1. Vascular merge and unlabeled neighbors (E1 and E1b)

Endothelial and pericytes are merged into one `vascular` class (10 types; neighbor counts summed, composition = counts / labeled neighbors, unlabeled neighbors excluded as before). Per-patient ceilings are recomputed for each arm by random split-half of each cell's neighbors on the held-out block cells (Spearman-Brown, mean of 6 splits); for the 11-type arm this method gives 0.426, 0.409, 0.291, 0.601 against the stored 0.425, 0.411, 0.292, 0.601 (SNU18, SNU21, SNU25, SNU33), so the two ceiling methods agree. Within-patient DM, LOPO DM and LOPO + 200-cell affine calibration are rerun for both arms with the same cells and seeds, five repeats. Each cell shows 11 types / 10 types; fractions are of that arm's own ceiling (the 11-type column differs from R1 by up to 0.01 because of the ceiling method).

| unseen patient | ceiling | within-patient DM | LOPO DM | LOPO + 200-cell affine | loss (within minus LOPO) | Spearman LOPO |
|---|---|---|---|---|---|---|
| SNU18 | 0.426 / 0.426 | 77% / 77% | 16% / 18% | 44% / 45% | 61% / 59% | 0.328 / 0.336 |
| SNU21 | 0.409 / 0.423 | 87% / 87% | 63% / 64% | 69% / 70% | 24% / 22% | 0.381 / 0.393 |
| SNU25 | 0.291 / 0.303 | 79% / 79% | 29% / 30% | 56% / 58% | 50% / 50% | 0.331 / 0.345 |
| SNU33 | 0.601 / 0.608 | 76% / 76% | 54% / 54% | 51% / 52% | 22% / 22% | 0.458 / 0.479 |

**How much of SNU18's loss the merge explains: almost none.** The SNU18 loss goes from 61% (11 types) to 59% (10 types), a change of 1.4 points of the 60.8, and the other patients change by -0.0 to 1.7 points. LOPO moves from 16% to 18% and the calibrated version from 44% to 45%. The ambiguous endothelial and pericyte labels (`gbmEndoPeri`, the `Pericyte` subtype share) are therefore not the reason SNU18 transfers badly, at least as far as the merged class is concerned. **Unlabeled neighbors counted as an `unlabeled` class (E1b, `step9_e1b_unlabeled_class.ipynb`).** The per-cell number of unlabeled neighbors was exported from the all-cell Delaunay-50 graph on the VM (its labeled counts matched the earlier export exactly for all four patients). Unlabeled neighbors are rare: mean per cell 0.095 in SNU18, 0.013 in SNU21, 0.018 in SNU25 and 0.068 in SNU33. With an extra `unlabeled` class (composition = share of all neighbors) the arms are:

| unseen patient | ceiling (excl. / +unl.) | within-patient DM | LOPO DM | LOPO + 200-cell affine | loss | Spearman LOPO |
|---|---|---|---|---|---|---|
| SNU18 | 0.426 / 0.440 | 77% / 78% | 18% / 25% | 45% / 47% | 59% / 54% | 0.336 / 0.341 |
| SNU21 | 0.423 / 0.423 | 87% / 87% | 64% / 63% | 70% / 70% | 22% / 24% | 0.393 / 0.367 |
| SNU25 | 0.303 / 0.304 | 79% / 80% | 30% / 32% | 58% / 58% | 50% / 48% | 0.345 / 0.329 |
| SNU33 | 0.608 / 0.607 | 76% / 76% | 54% / 55% | 52% / 52% | 22% / 21% | 0.479 / 0.456 |

Each cell is 10 types with unlabeled excluded / 10 types + unlabeled class. Counting unlabeled as a class changes the SNU18 loss from 59% to 54% for the merged 10 types (5.8 points; for the unmerged 11 types 61% to 58%, 2.6 points), and the other patients by -1.9 to 1.9 points. **Both changes together (merge and unlabeled class) take the SNU18 loss from 61% to 54%, 7.1 of 60.8 points.** The larger effect in SNU18 fits its higher share of unlabeled neighbors, but most of the loss (54 points) remains under either label treatment.

### Neighborhood scale test (SNU21, block holdout, five repeats, DM head)

Five graphs were built on all 95,210 annotated cells of the SNU21 section (`src/41_export_scale_graphs.py`, run on the VM; its Delaunay-50 counts equal the earlier export for every cell) and the composition of the same 34,321 myeloid cells was recomputed over all 11 labeled types with unlabeled neighbors excluded: Delaunay-50 (the default), 2-hop Delaunay-50 (all cells within two hops, the cell excluded), kNN-10 and kNN-30 (each cell's own nearest cells, so the degree is exactly 10 and 30; symmetrized 11.3 and 33.0), and radius-100 um. Ceiling is split-half with Spearman-Brown on the held-out block cells; recovery is R2 divided by that graph's own ceiling (executed notebook `scale_test.ipynb`, `results_scale_test.csv`, `results_scale_test_table.csv`, mean over five repeats with s.d. in parentheses).

| graph | mean degree (s.d.) | median edge (um) | ceiling | subtype-mean floor, fraction | kNN regression, fraction | DM R2 | DM, fraction of ceiling |
|---|---|---|---|---|---|---|---|
| Delaunay-50 (default) | 5.8 (1.2) | 19 | 0.41 (0.09) | -3% | 71% | 0.35 (0.07) | 87% (8%) |
| 2-hop Delaunay-50 | 18.1 (3.8) | 31 | 0.67 (0.10) | -6% | 53% | 0.44 (0.11) | 64% (8%) |
| kNN-10 | 10.0 (0.0) | 23 | 0.59 (0.10) | -4% | 55% | 0.39 (0.08) | 66% (5%) |
| kNN-30 | 30.0 (0.0) | 39 | 0.78 (0.09) | -6% | 48% | 0.45 (0.12) | 57% (11%) |
| radius-100 um | 94.9 (44.0) | 70 | 0.87 (0.05) | -11% | 43% | 0.46 (0.16) | 52% (16%) |

![ceiling and DM recovery against neighborhood size](../../experiments/09_transfer_lopo/fig_scale_test.png)

**Does a larger neighborhood raise the ceiling?** Yes, at every step: 0.41 with Delaunay-50 (5.8 neighbors), 0.59 with kNN-10, 0.67 with 2-hop Delaunay-50, 0.78 with kNN-30 and 0.87 with radius-100 (95 neighbors), because averaging over more neighbors removes sampling noise from the target. **Does recovery as a fraction of the ceiling go up or down?** Down: the DM head goes from 87% to 66% (kNN-10), 64%, 57% and 52%. Its absolute R2 still rises (0.35 to 0.46) and so does its Spearman (0.40 to 0.52), but by less than the ceiling does, so a larger neighborhood adds structure that a single cell's expression does not carry. **Does the ordering of methods change?** No: the DM head is above kNN regression, and kNN regression is above the subtype-mean floor, at every graph. The DM advantage over kNN regression narrows from 15 points at Delaunay-50 to 8 points at radius-100, and the subtype-mean floor is below zero everywhere (-3% to -11%).

**Which graph for comparability across patients?** Delaunay-50. In the existing graph exports (`results/graph_metrics_64426e85.csv`) its mean degree is 5.68 to 5.97 across the four patients and 5.54 to 5.97 across all seven sections, with a 50 um cap on edge length in every one, while kNN-10 fixes the count at 10.0 but not the reach: the share of its edges longer than 50 um is 0% in SNU33 and 8% in section S5, so the same k means a different distance in different tissue. Delaunay-50 keeps both the number of neighbors and the distance scale within a narrow band.

| patient | sections | Delaunay-50 mean degree | kNN-10 mean degree | kNN-10 share of edges over 50 um |
|---|---|---|---|---|
| SNU18 | S6 | 5.89 | 10.0 | 2% |
| SNU21 | SNU21 | 5.77 | 10.0 | 4% |
| SNU25 | S34, S1, S2, S5 | 5.80, 5.70, 5.69, 5.54 | 10.0 | 3%, 5%, 5%, 8% |
| SNU33 | SNU33 | 5.97 | 10.0 | 0% |

### Leave-one-patient-out at three neighborhood scales

R1 (DM head, three patients train and the fourth is scored on its held-out blocks, five repeats, pooled-training scaling) was repeated with the composition target built from Delaunay-50, 2-hop Delaunay-50 and kNN-30, each unseen patient scored against its own ceiling at that scale (executed notebook `lopo_scales.ipynb`, `results_lopo_scales.csv`, `results_lopo_scales_table.csv`; counts from `src/41_export_scale_graphs.py` and `src/42_export_scale_graphs_patients.py`, whose Delaunay-50 counts equal the earlier exports for all four patients). The Delaunay-50 column reproduces the E1 and R1 numbers (LOPO 16%, 63%, 29%, 54%). Each cell is ceiling / within-patient fraction / LOPO fraction / loss in points (within minus LOPO).

| unseen patient | Delaunay-50 | 2-hop Delaunay-50 | kNN-30 |
|---|---|---|---|
| SNU18 | 0.43 / 77% / 16% / 61 | 0.70 / 66% / -6% / 72 | 0.79 / 65% / -5% / 70 |
| SNU21 | 0.41 / 87% / 63% / 24 | 0.67 / 64% / 36% / 27 | 0.78 / 57% / 28% / 29 |
| SNU25 | 0.29 / 79% / 29% / 50 | 0.54 / 49% / -3% / 52 | 0.66 / 41% / -12% / 53 |
| SNU33 | 0.60 / 76% / 54% / 22 | 0.83 / 64% / 41% / 22 | 0.88 / 60% / 35% / 25 |

**Does the cross-patient loss shrink at larger scales? No, it grows slightly:** the mean loss over the four patients is 39 points at Delaunay-50, 43 at 2-hop and 44 at kNN-30, and SNU18's goes from 61 to 72 and 70 points; the within-patient fraction falls with scale (as in the scale test) but the LOPO fraction falls faster, and for SNU18 and SNU25 the absolute LOPO R2 goes to or below zero (-0.04 and -0.01 at 2-hop, -0.04 and -0.07 at kNN-30, against 0.07 and 0.09 at Delaunay-50). SNU33 is the exception in absolute terms (LOPO R2 0.32, 0.34, 0.31). The SNU18 story is unchanged: a larger neighborhood does not rescue it.

### Baselines: ridge regression and ENVI (SNU21, composition target)

Executed notebooks `baseline_ridge.ipynb` and `baselines_table.ipynb`; ENVI by `make_baseline_envi.py` (isolated environment, scenvi 0.4.6) on inputs from `src/43_export_envi_input.py`. Fractions are R2 over the regime's split-half ceiling (block 0.411, random 0.432), mean over five repeats (s.d. in parentheses for block), against the Delaunay-50 composition of the 34,321 SNU21 myeloid cells, all training cells, same folds as every SNU21 result. Ridge: 347 standardized genes, `RidgeCV` with the penalty chosen by inner 5-fold cross-validation (the largest value of the grid, 3162, in all ten fits). ENVI: default settings, block folds only.

| method | block: fraction of ceiling | block: Spearman | random: fraction | random: Spearman | training time per fit |
|---|---|---|---|---|---|
| ridge on 347 genes | 77% (16%) | 0.39 | 84% | 0.43 | 173 s |
| kNN regression | 71% (17%) | 0.38 | 84% | 0.45 | not timed |
| MLP | 80% | 0.39 | 87% | 0.42 | not timed |
| DM head | 85% | 0.40 | 91% | 0.44 | 2.9 s |
| ENVI, own niche reconstruction (cell-type niche) | -42% (31%) | 0.25 | n/a | n/a | 1,576 s |
| ENVI latent + ridge head on paired cells | 78% (18%) | 0.39 | n/a | n/a | 1,576 s |

**Paired by fold (block holdout, five folds).** Differences in fraction of the ceiling, in points, fold 0 to 4 (the same folds for all three models):

| difference | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean | folds where DM is higher | paired t (4 df) | p |
|---|---|---|---|---|---|---|---|---|---|
| DM head minus ridge on the genes | +6.5 | +8.6 | +7.9 | +8.6 | +9.8 | +8.3 | 5 of 5 | 15.13 | <0.001 |
| DM head minus ENVI latent + ridge head | +6.1 | +5.6 | +6.2 | +10.4 | +4.9 | +6.6 | 5 of 5 | 6.80 | 0.002 |

The DM head is above the ridge in 5 of 5 folds and above the ENVI latent with a ridge head in 5 of 5; with five folds the paired t has 4 degrees of freedom, so these p-values are indicative, not strong evidence.

**Which ENVI row to quote.** ENVI's own niche output targets the covariance of gene expression among a cell's 8 nearest neighbors (COVET), not the composition of its contacts, and the cell-type niche is a nearest-neighbor average in that covariance space. It also under-fit its own target (R2 -0.24 against the composition of the 8 nearest cells), so its own-niche row is not a fair estimate of what ENVI can do for composition. **The latent + ridge row is the comparison to quote.** In both rows the matched scRNA was supplied to ENVI as back-converted counts from log-normalized data (expm1 of log1p of counts per 10,000, rounded), because the repository holds the scRNA only in that form.

**ENVI details and settings.** ENVI was run with default settings (10,000 steps, batch 128, latent 512, k = 8 nearest spatial neighbors for its niche, 64 COVET genes; it used the 347 shared genes instead of the 2,048 highly variable genes it could choose) and no setting was changed. It differs from a default run only in its inputs: the Xenium side is the raw counts of all 95,210 cells of the section outside the held-out tiles, all cell types, with the authors' labels (so its niche is computed over every cell type, the 75,349 training cells per fold), and the matched scRNA (1,287 cells) exists in this repository only as log1p of counts per 10,000, so ENVI received expm1 of it, rounded, as pseudo-counts. The two derivations of composition were scored on the held-out myeloid cells of the held-out tiles: (a) ENVI's own niche reconstruction (`infer_niche_celltype`: decoded COVET niche of the cell, then a 5-nearest-neighbor average of the training cells' neighbor cell types), applied to held-out Xenium cells through the spatial encoder, with the unlabeled column dropped and the rest renormalized; (b) a ridge head on ENVI's 512-dimensional latent trained on the paired training-block myeloid cells with their measured Delaunay-50 composition. ENVI's own niche is the composition of the 8 nearest cells, which is close to Delaunay-50 (R2 of the 8-nearest-cell composition against Delaunay-50: 0.78), but its reconstruction also fits its own target poorly (R2 -0.24). Training took 1,466 s per fold (1,576 s with initialization and inference), on 8 CPU cores; the DM head trains in about 3 s on the same fold, ridge in 173 s because of the inner cross-validation. Practical notes: scenvi 0.4.6 needed jax 0.4.35 and numpy below 2 to import with its pinned tensorflow-probability; the first process died on fold 3 with no error message (probably memory), so folds 3 and 4 were run in a second process, with identical code and seeds.

**Where the DM head differs from ENVI in what it provides, not in accuracy.** The latent of ENVI carries the information (a ridge on it reaches 78%, the same as the ridge on the genes, 77%), so on this target ENVI is a representation, not a better predictor, and its own niche output is not a usable composition estimate. What separates the two is what each returns around the prediction. The DM head is trained on neighbor counts and returns a distribution over them: its prediction is scored against a measured split-half ceiling, so a result reads as a fraction of what is attainable (85% of 0.41 on block holdout); every cell gets a log-likelihood at its own expected counts, which is label-free and calibrated to the held-out blocks (false-alarm rate 9.8 to 10.7 percent at a 10 percent threshold), and a predictive standard deviation behind per-type conformal intervals, so the model can say which cells it should not be trusted on and about what. ENVI, in the version used, exposes a latent, imputed expression, decoded COVET and a nearest-neighbor niche cell-type average, but no ceiling, no distribution over the niche composition, no score of how well a cell fits the training data and no abstention rule: its nearest-neighbor mapping returns a composition for every cell, including cells far from the training niches. ENVI provides things the DM head does not (a joint latent for Xenium and scRNA, imputation of genes outside the panel), and in the final model that role is played by the MMD alignment term rather than by a shared generative model.

## Audit: division by a per-composition-type standard deviation

The R3 per-patient run produced SNU18 distances of about 10^4 because in one block fold (SNU18 fold 3) the held-out cells have OPC fraction 0 for every cell. The reference sd of that type is then 0 (the old code added 1e-9, so the type contributed a distance over 1e-9). Reproduce with `src/39_audit_composition_scale.py` (reconstructs the exact reference sets; writes `results/audit_composition_scale.json`) and `step9_audit_composition_scale.ipynb`.

| place | what is divided by a per-type sd | sets checked | constant type (sd < 1e-6) | smallest sd | numbers change |
|---|---|---|---|---|---|
| `src/mlplib.py` `agree` (STEP6, scripts 26, 18, 30) and `experiments/08_supervision/make_8_3.py` | reference sd of each composition type | 8 STEP6 reference sets (SNU21 random holdouts x5; SNU18, SNU25, SNU33 8000-cell samples), 5 SNU21 block folds | none | 0.0044 (OPC; fold 3 of SNU21 blocks 0.0044) | no |
| `src/18_conformal_outlier.py` composition distance | reference sd, test-patient sample | 20 (4 patients x 5 repeats) | none | 0.0044 (OPC) | no |
| MLP target standardization `Y.std(0) + 1e-6` (scripts 12 to 31, 18, 20) | training-set sd | 60 training sets | none | 0.0040 (OPC) | no |
| `experiments/08_supervision/make_8_5.py` window composition distance | sd over the 458 myeloid cells of the window | 1 | none | 0.0277 (fibroblast) | no |
| STEP9 per-type Spearman (`make_r1`, `make_r4`, `make_2b`, `make_r3`, `make_d`) | no sd division; columns with sd below 1e-9 are skipped | all | not needed | n/a | no |
| STEP9 conformal per-type coverage (`make_r3.py`, DM predictive sd) | sd from p(1-p)(N0+A)/(N0(1+A)), not a data sd; alpha is at least 1e-4 so p and the sd are strictly positive | all | cannot be constant | n/a | no |
| Split-half noise ceilings (`src/09_noise_ceiling.py`, `src/20_heldout_sections.py`, `ceiling.json`) | none: Pearson correlation of the pooled, centered matrices | all | not applicable | n/a | no |
| R3 per-patient distance (`make_r3p.py`), R4b, R4c (`make_r4b.py`, `make_r4c.py`) | reference sd per type | 20 block folds (4 patients x 5), 4 patient references | **SNU18 fold 3: OPC = 0** | 0 | **yes, SNU18 only** (guarded) |

Population context: OPC is the rarest type everywhere; non-zero OPC cells are 19 of 23454 in SNU18, 90 of 20407 in SNU33, 292 of 34321 in SNU21 and 11652 of 85287 in SNU25 (the SNU25 sd minimum is fibroblast, 0.059). With 19 non-zero cells, a 5 x 5 block fold of SNU18 can easily hold none. The smallest sd among the other R3 block folds is 0.00146.

**Previously reported numbers that change: only the first run of the R3 per-patient distances for SNU18, which had not been reported.** Old (division by 1e-9) and new (types with sd below 1e-6 left out of the mean, as in the code now), mean over five folds:

| SNU18 | old | new |
|---|---|---|
| within-subtype distance, no alignment | 7335.0 | 0.558 |
| within-subtype distance, MMD | 1871.7 | 0.528 |
| all-cell distance, no alignment | 9777.5 | 0.510 |
| all-cell distance, MMD | 4706.0 | 0.361 |
| fold 3, no alignment, all-cell / within | 48885.7 / 36672.9 | 0.553 / 0.582 |
| fold 3, MMD, all-cell / within | 23528.4 / 9356.3 | 0.380 / 0.549 |

SNU21, SNU25 and SNU33 are unchanged to three decimals (0.715, 0.574, 0.682 no alignment; 0.639, 0.445, 0.540 with MMD, within-subtype). All R3, R4b and R4c reported values in this file use the guarded version. The flag rates, predictions and fractions of the ceiling do not use this division and did not change.

Check of the earlier STEP6 and STEP8 numbers: the stored per-type distances of 116 STEP6 composition rows were rescaled with the recomputed reference sd; 94 reproduce the stored normalized distance to within 0.001, and no row has a constant type (largest stored value 1.34, so none was inflated). The other 22 rows come from the per-patient runs (SNU18, SNU25, SNU33) where the reconstruction of the 8000-cell draw does not reproduce the original sample (largest gap 0.039); for those the stored values are all of order 1, and the probability that the original sample held no OPC cell at all is below 0.001 for the patient with the fewest (SNU18). The 360 STEP8 conformal composition rows reproduce to 9.3e-04. **None of the previously reported STEP6, STEP7, STEP8 or STEP9 numbers changes.** One sensitivity, not a correction: the all-cell normalized distance of SNU18 in STEP6 is dominated by how OPC (sd about 0.005) is weighed; dropping types with sd below 0.01 would change individual rows by up to -0.46 sd and the SNU18 mean by -0.07. The guard is now `sd > 1e-6` in `make_r3p.py`, `make_r4b.py` and `make_r4c.py`; `src/mlplib.py` (`agree`) and `experiments/08_supervision/make_8_3.py` now carry the same guard (constant reference columns are skipped); they were edited after the audit and nothing was rerun, and since no earlier reference set had a constant type, no earlier output changes.

Teacher-student model (rung 4) not started.
