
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

![LOPO fraction of ceiling by patient](step10_summary.png)

Figure: `step10_summary.png`, grouped bars per unseen patient, dashed line = R1 within patient. Table as CSV: `results_step10_summary.csv`.

**One sentence (G0d).** The smallest labelled fraction that keeps most of the oracle gain is 10% of cells: it keeps 54 to 65% of the G0b gain over R1 across the four patients (SNU18 from 17% to 38%), 3% keeps 28 to 39% and 1% keeps 13 to 16%. With 10% labelled, SNU18 recovers 21 of the 60 points between its LOPO and within-patient accuracy, with all labels 37 points. Caveats: the labelled cells are a random subset of the Xenium cells of the same tumor with their true types, so a real sparse survey (other platform, noisier labels, spatial clustering of the sampled cells) is harder than this; the 1% case has no labelled cell in the annulus for a third of SNU18 cells (`results_g0d_labelled_counts.csv`); sd over repeats 0.04 to 0.18.

**Decision.** Which model transfers best across patients? The plain DM head on expression (R1) transfers best of everything that uses only expression; none of the label-free routes closes the SNU18 gap. Expression encodes the niche at the contact scale: within a patient the DM head reaches 76 to 85% of the ceiling for the composition of a cell's immediate neighbors. What fails to transfer to an unseen patient is the district scale, the composition of the tissue a few hundred micrometers around the cell. We can show that this context is the missing ingredient: with the true labels of the rings around each cell, LOPO rises in all four patients (SNU18 from 17% to 55%, SNU25 from 30% to 71%). We can also show that it is not recoverable without spatial labels from the other things we tried: not from expression (G0c (i), predicted rings have negative R2 across patients and give no gain), not from the expression feature graph (G0c (ii) smoothing over Harmony neighbors, and the GCN of G1), not from coupling to training cells (G1: pseudo-labels from optimal transport carry no cross-patient composition signal and are below the DM head in every patient), not from environmental gradients (H1: true hypoxia and vessel distances add at most 2 points), not from programs shared across cell types (H2), not from correcting the levels of predicted rings (H3, even with the unseen patient's true marginals), not from a patient-level uncertainty term (H4: the hierarchical DM keeps R1's accuracy and its intervals and flags barely change), and not from patient-level abundance (type frequencies alone hurt in G0, and the affinity-availability model G4 is worse than R1 even with the true frequencies, because availability is not contact frequency, SNU33: 0.71 neoplastic availability against 0.12 neoplastic contact). Knowing only the distribution of the context of the tumor, without which cell has which context (G0e, an oracle), gives part of the gain in two patients (SNU18 28%, SNU25 50%) and none in the others, and a patient effect on the mean of the DM (H4b) does not help either. It is recoverable from a sparse spatial survey of the same tumor: labelling 10% of cells keeps 54 to 65% of the oracle gain and 3% keeps 28 to 39%. The practical reading for the project is that a dissociated-cell model alone will not carry the district context across patients, and that a small spatial survey of each new tumor is what makes the transfer work. Not tested: LYNX pseudotime across patients (only SNU21 has it), the graph autoencoder (G2) and coordinate regression (G3), skipped for the reason given in the G2 section; real survey data instead of labels subsampled from the same Xenium section.
