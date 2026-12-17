"""Builds docs/notes/10_context.md (running log) from the CSVs in this folder. Re-run after each item."""
import os, pandas as pd
PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]; pc = lambda x: f"{100 * x:.0f}%"
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
W1 = b.xs("DM, within patient", level=1).fraction; L1 = b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction; S1 = b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman
md = """# STEP 10 report (running log)

**Origin.** TA meeting. The TA's hypothesis: a model that learns the relation between the expression graph and the spatial graph transfers across patients better than the per-cell DM head. This block tests it. The DM head of STEP9 is the baseline everywhere. The deciding metric is leave-one-patient-out (LOPO) fraction of each patient's own block ceiling (R2 over the split-half ceiling, `ceiling.json`), same folds (block holdout, five repeats), mean of five repeats. Executed notebooks are in `experiments/10_context/`, one commit per item.

**Baseline (R1, DM head, Delaunay-50 composition, 347 genes):** within-patient fraction {w} and LOPO fraction {l} for SNU18, SNU21, SNU25, SNU33; LOPO Spearman {s}.

**Alignment is not free (relevant to G1).** In D5 (STEP9) Harmony across the four patients on 50 PCs of the 347 genes, followed by the DM head, lowered LOPO accuracy by 11 to 22 points in every patient (patient separability in the embedding fell from AUC 0.99 to 0.80, but the composition signal fell with it). Any G1 or G2 result built on a Harmony space has to be read against that.

**Shared machine.** The COMS 4762 project also uses the VM. Before the single VM run of this block `top` was checked (idle, no other job) and one export script was run (`src/44_export_step10.py`: true 100 um regional composition for the myeloid cells, all-cell expression, labels and Delaunay-50 edges for all four patients; its checks pass: normalized expression equals `xenium_expr.npy` to 1e-6, Delaunay-50 counts rebuilt from the edges equal `xenium_neighbor_counts.npy` exactly, holdouts equal `xenium_meta.csv`). The VM was stopped afterwards.
""".format(w=", ".join(pc(W1[p]) for p in PATS), l=", ".join(pc(L1[p]) for p in PATS), s=", ".join(f"{S1[p]:.2f}" for p in PATS))
# ---- G0
if os.path.exists("results_g0_table.csv"):
    g = pd.read_csv("results_g0_table.csv").set_index(["variant", "unseen"]); V = ["regional + frequencies (the G0 test)", "regional composition only", "type frequencies only"]
    rows = "\n".join(f"| {p} | {pc(W1[p])} | {pc(L1[p])} | " + " | ".join(f"{pc(g.loc[(v, p), 'within'])} / {pc(g.loc[(v, p), 'lopo'])}" for v in V) + f" | {S1[p]:.2f} / {g.loc[(V[0], p), 'sp_lopo']:.2f} |" for p in PATS)
    s18 = g.loc[(V[0], "SNU18")]; gap = W1["SNU18"] - L1["SNU18"]
    md += f"""
## G0. Multi-resolution oracle test (LEAKED; kept only as the explanation for G0b)

**Status: leaked.** The 100 um region of G0 contained the cell's own Delaunay-50 neighbors, which are what the head is scored on, so the input partly held the answer (SNU21 reached 105% of its ceiling, above what the ceiling allows). Do not read the numbers below as evidence about tissue context; see G0b.

The DM head of R1 (same architecture, training, folds, seeds, pooled-training input scaling) with two extra input groups next to the 347 genes: the **true regional composition** (fractions of the 11 labeled types among all cells within 100 um of the cell, the cell excluded, from the all-cell graph) and the **patient's type frequencies** (share of each type among the labeled cells of the section). Both are oracle inputs computed from the unseen patient's own tissue labels, and the 100 um region contains the cell's Delaunay-50 neighbors that form the target, so this is an upper bound on what context can give, not a deployable model. Two ablations: regional composition only, and type frequencies only (`g0_oracle_context.ipynb`, `results_g0.csv`, `results_g0_table.csv`). Cells show within-patient / LOPO fraction of the patient's ceiling.

| unseen patient | R1 within | R1 LOPO | G0 regional + frequencies | regional only | frequencies only | Spearman LOPO (R1 / G0) |
|---|---|---|---|---|---|---|
{rows}

**One sentence.** With the true 100 um regional composition supplied, SNU18's LOPO goes from {pc(L1['SNU18'])} to {pc(s18['lopo'])} of its ceiling, a {round(100 * (s18['lopo'] - L1['SNU18']))}-point gain that is larger than the whole {round(100 * gap)}-point R1 gap, so the cross-patient problem is missing tissue context and not something else; the context still leaves a {round(100 * (s18['within'] - s18['lopo']))}-point gap between within-patient and LOPO for SNU18.

Reading notes. (1) The regional composition does all the work: regional only is as good as regional plus frequencies (SNU18 {pc(g.loc[(V[1], 'SNU18'), 'lopo'])}), and type frequencies alone do not help and hurt in three of four patients (SNU18 {pc(g.loc[(V[2], 'SNU18'), 'lopo'])}, SNU25 {pc(g.loc[(V[2], 'SNU25'), 'lopo'])}, SNU33 {pc(g.loc[(V[2], 'SNU33'), 'lopo'])}), most likely because three training vectors let the network identify the patient. (2) Fractions above 100% (within-patient {pc(g.loc[(V[0], 'SNU21'), 'within'])} for SNU21 and {pc(g.loc[(V[0], 'SNU25'), 'within'])} for SNU25) are a sign of the oracle: a split-half ceiling is the reliability of the target given sampling noise, and an input that contains the neighbors themselves can exceed it. Numbers from this arm are therefore a statement about context, not about expression.
"""

g0b = pd.read_csv("results_g0b_table.csv").set_index(["variant", "unseen"]); rb = pd.read_csv("results_g0b.csv"); VB = ["annulus 100", "ring 100-200", "annulus 100 + ring 100-200"]
rowsb = "\n".join("| %s | %s | %s | %s | %s | %s |" % (p, pc(L1[p]), *[pc(g0b.loc[(v, p), "lopo"]) for v in VB], "%.2f / %.2f" % (S1[p], g0b.loc[(VB[2], p), "sp_lopo"])) for p in PATS)
withinb = " / ".join(pc(g0b.loc[(VB[2], p), "within"]) for p in PATS)
md += f"""
## G0b. Multi-resolution context without the neighbor leak

Same DM head, folds, seeds, scaling and scoring as R1. The context inputs are computed on the patient's all-cell Delaunay-50 graph (all cell types) and exclude the cell and its **1-hop and 2-hop Delaunay neighbors**: **annulus 100** = fractions of the 11 labeled types among cells within 100 um after that exclusion (mean 18.8 cells excluded in SNU18); **ring 100-200** = fractions among cells at 100 to 200 um. No type frequencies. These are still oracle inputs (true labels of the unseen patient's surrounding tissue), so the result is an upper bound on what unseen-patient context could give. Notebook `g0b_context_annulus.ipynb`, `results_g0b.csv`, `results_g0b_table.csv`.

| unseen patient | R1 LOPO | annulus 100 | ring 100-200 | both | Spearman LOPO (R1 / both) |
|---|---|---|---|---|---|
{rowsb}

Within-patient with both rings: {withinb} (SNU18 / SNU21 / SNU25 / SNU33; R1: 77 / 85 / 79 / 76%).

**One sentence.** With the leak removed, SNU18's LOPO goes from {pc(L1['SNU18'])} to {pc(g0b.loc[(VB[0], 'SNU18'), 'lopo'])} with the annulus alone, {pc(g0b.loc[(VB[1], 'SNU18'), 'lopo'])} with the 100 to 200 um ring alone and {pc(g0b.loc[(VB[2], 'SNU18'), 'lopo'])} with both, so true tissue context beyond the immediate neighbors closes about {round(100 * (g0b.loc[(VB[2], 'SNU18'), 'lopo'] - L1['SNU18']) / (W1['SNU18'] - L1['SNU18']))}% of SNU18's R1 gap but not all of it (G0's 82% was inflated by the leak).

Leak check. The largest mean fraction of ceiling over variants, settings and patients is {pc(max(g0b.lopo.max(), g0b.within.max()))}, below 100%. Single repeats can still exceed 100% (largest {pc(max(rb.lopo.max(), rb.within.max()))}; {int(((rb.lopo > 1) | (rb.within > 1)).sum())} of {len(rb)} repeat rows, all in SNU21 and SNU25) because the ceiling is a split-half estimate with its own noise; it is not a leak signature, since the means stay under 100%. Caveat: the annulus still carries spatial autocorrelation from cells 3 or more hops away, which is the intended context and not the target.
"""

g0c = pd.read_csv("results_g0c_table.csv").set_index("unseen"); q = pd.read_csv("results_g0c_ring_quality_table.csv", header = [0, 1], index_col = 0); VC = ["(i) predicted rings", "(ii) smoothed, k=30", "(ii) smoothed, k=100", "(ii) smoothed, k=30 and 100"]
rowsc = "\n".join("| %s | %s | %s | %s | %s | %s | %s |" % (p, pc(g0c.loc[p, "R1 LOPO"]), pc(g0c.loc[p, "G0b oracle, both rings"]), *[pc(g0c.loc[p, v]) for v in VC]) for p in PATS)
rowsq = "\n".join("| %s | %s | %s | %s | %s |" % (p, pc(q.loc[p, ("fraction", "ann")]), pc(q.loc[p, ("fraction", "ring")]), "%.2f / %.2f" % (q.loc[p, ("spearman", "ann")], q.loc[p, ("spearman", "ring")]), "%.2f / %.2f" % (q.loc[p, ("ceiling", "ann")], q.loc[p, ("ceiling", "ring")])) for p in PATS)
md += f"""
## G0c. Estimated context instead of the oracle rings

Nested LOPO so that nothing of the unseen patient's labels is used: the training patients' context is also estimated (by heads trained on the other two training patients), the unseen patient's by heads trained on all three. Local model = the G0b/R1 DM head with the context inputs added, same folds, seeds, scaling, scoring. Notebook `g0c_estimated_context.ipynb`; `results_g0c*.csv`. (i) two extra DM heads predict the annulus-100 and ring 100-200 counts from expression. (ii) the R1-type local head's predictions are averaged over each unseen cell's k nearest cells in the Harmony space (one global Harmony run, 50 PCs, batch = patient; neighbors within the patient; the vector is the immediate-neighbor composition smoothed over expression neighbors, not the annulus).

| unseen patient | R1 LOPO | G0b oracle (both rings) | (i) predicted rings | (ii) k = 30 | (ii) k = 100 | (ii) k = 30 and 100 |
|---|---|---|---|---|---|---|
{rowsc}

Ring-prediction quality, LOPO, on the held-out blocks (fraction of the ring's own split-half ceiling; Spearman; the ceilings themselves):

| unseen patient | annulus 100 | ring 100-200 | Spearman (annulus / ring) | ceiling (annulus / ring) |
|---|---|---|---|---|
{rowsq}

**One sentence.** Essentially none of the oracle gain survives without labels: with predicted rings SNU18 goes from {pc(g0c.loc['SNU18', 'R1 LOPO'])} to {pc(g0c.loc['SNU18', VC[0]])} (oracle {pc(g0c.loc['SNU18', 'G0b oracle, both rings'])}) and the transductive smoothing does not help either ({pc(g0c.loc['SNU18', VC[1]])} at k = 30, {pc(g0c.loc['SNU18', VC[2]])} at k = 100), and every patient stays within 3 points of R1 in every variant (SNU21 loses 3 points with predicted rings).

Why. Expression predicts the *order* of the ring compositions across cells only weakly (Spearman 0.28 to 0.47) and, across patients, with the wrong levels: the R2 is below zero for the 100 to 200 um ring in three of four patients and for the annulus in two of four (fraction of ceiling {pc(q[('fraction','ann')].min())} to {pc(q[('fraction','ann')].max())} for the annulus, {pc(q[('fraction','ring')].min())} to {pc(q[('fraction','ring')].max())} for the 100 to 200 um ring), so the predicted context carries no more than the expression the model already has. The oracle gain in G0b therefore comes from information in the unseen patient's tissue labels that expression does not provide across patients. Caveat: the ring heads were trained with one seed, and the ceiling uses a random split of the ring members, as defined above.
"""

g1 = pd.read_csv("results_g1_table.csv"); g1r = pd.read_csv("results_g1.csv")
def gv(setting, ot, stage, p): return g1[(g1.setting == setting) & (g1.ot == ot) & (g1.stage == stage) & (g1.patient == p)].fraction.iloc[0]
def g1rows(setting, base): return "\n".join("| %s | %s | %s | %s | %s | %s |" % (p, pc(base[p]), pc(gv(setting, "balanced", "coupling", p)), pc(gv(setting, "balanced", "gcn", p)), pc(gv(setting, "unbalanced", "coupling", p)), pc(gv(setting, "unbalanced", "gcn", p))) for p in PATS)
md += f"""
## G1. Coupling plus transductive graph convolution (pseudo-labelling by coupling)

Method, stated plainly: G1 is **pseudo-labelling by coupling**. (a) Harmony on 50 PCs of the 347 genes gives a shared space (in STEP9 D5 Harmony followed by the DM head lowered LOPO accuracy by 11 to 22 points, so alignment is not free). (b) Entropic OT with no structure term (alpha = 0) couples each target cell to training Xenium cells (8,000 sampled reference cells, chunks of 2,000 target cells, cost = squared distance divided by its mean); balanced (entropy 0.1) and unbalanced (entropy 0.03, marginal penalty 1.0) variants; each target cell inherits the coupled composition. (c) A two-layer GCN (128 hidden, 400 epochs, learning rate 0.003) is trained with the DM loss on the target population's own expression kNN graph (k = 15) to predict the inherited compositions, transductively on the target only. (d) Both the coupling (pseudo-label quality) and the GCN (final quality) are scored against the measured composition. Settings were chosen on an inner split of SNU21's training blocks (`g1_dev.py`), not on scored cells. Notebook `g1_coupling_gcn.ipynb`, `results_g1.csv`, `results_g1_table.csv`. Within patient: reference = training-block cells, target = held-out-block cells with positions stripped. LOPO: reference = three patients, target = the whole unseen patient (one global Harmony run).

Fraction of the patient's own block ceiling, mean of five repeats (pseudo-label quality = coupling columns; final quality = GCN columns):

Within patient.

| patient | DM head (R1) | balanced coupling | balanced GCN | unbalanced coupling | unbalanced GCN |
|---|---|---|---|---|---|
{g1rows("within", W1)}

Leave one patient out.

| unseen patient | DM head (R1) | balanced coupling | balanced GCN | unbalanced coupling | unbalanced GCN |
|---|---|---|---|---|---|
{g1rows("lopo", L1)}

Result. G1 does not beat the DM head in any patient, within patient or LOPO. Within patient the best variant (unbalanced coupling then GCN) reaches {pc(gv("within", "unbalanced", "gcn", "SNU18"))}, {pc(gv("within", "unbalanced", "gcn", "SNU21"))}, {pc(gv("within", "unbalanced", "gcn", "SNU25"))} and {pc(gv("within", "unbalanced", "gcn", "SNU33"))} against {pc(W1["SNU18"])}, {pc(W1["SNU21"])}, {pc(W1["SNU25"])} and {pc(W1["SNU33"])} for the DM head, and the GCN adds 5 to 9 points over its own pseudo-labels only with the unbalanced coupling (it lowers the balanced one). In LOPO the coupling carries almost no composition signal (every variant lies between {pc(g1[g1.setting == "lopo"].fraction.min())} and {pc(g1[g1.setting == "lopo"].fraction.max())}; the best is SNU33 with the unbalanced GCN); the DM head's LOPO is higher in all four patients (17, 63, 30, 54%). So the pseudo-labels are the bottleneck, not the graph step. The STEP6 MMD-feature arm was not run, as agreed: G1 with Harmony did not beat the DM head on any LOPO patient. Caveats: one hyperparameter setting tuned on SNU21 only; the reference was a random 8,000-cell subsample; the standard deviation over repeats is 0.07 to 0.36 (`results_g1.csv`).
"""

g4t = pd.read_csv("results_g4_table.csv").set_index("unseen"); g4pi = pd.read_csv("results_g4_pi_estimates.csv").groupby("unseen").mean(numeric_only = True); g4s = pd.read_csv("results_g4_scrna_table.csv").set_index("patient"); g4a = pd.read_csv("g4_snu21_affinity_by_subtype.csv").set_index("state")
rows4 = "\n".join("| %s | %s | %s | %s | %s | %s |" % (p, pc(g4t.loc[p, "R1 LOPO"]), pc(g4t.loc[p, "G4 pi: labels"]), pc(g4t.loc[p, "G4 pi: control (training mean)"]), pc(g4t.loc[p, "G4 pi: transductive"]), "%.2f / %.2f" % (g4pi.loc[p, "neo_true"], g4pi.loc[p, "neo_em"])) for p in PATS)
cols4 = ["R3 aligned DM, uncorrected", "R4b: scRNA frequencies", "R4c: Xenium frequencies", "G4, pi = Xenium frequencies", "G4, pi = scRNA frequencies", "G4, transductive pi"]
rows4s = "\n".join("| %s | %s |" % (p, " | ".join("%.2f" % g4s.loc[p, c] for c in cols4)) for p in PATS)
md += f"""
## G4. Affinity-availability DM (FAILED)

**Status: failed.** With the true patient frequencies as pi it is worse than R1 in all four patients. The explanation is SNU33: its availability of neoplastic cells is {g4pi.loc['SNU33', 'neo_true']:.2f} of all labeled cells, but only {g4pi.loc['SNU33', 'true_mean_comp_neo']:.2f} of its myeloid cells' measured neighbors are neoplastic, so type frequency (availability) is not contact frequency, and the model that multiplies affinities by availability is pushed to a wrong level (SNU33 {pc(g4t.loc['SNU33', 'G4 pi: labels'])} of ceiling against {pc(g4t.loc['SNU33', 'R1 LOPO'])} for R1). The transductive pi estimate also collapses (see below).

Model: DM mean = softmax(log a(x) + log pi), a(x) the network output (11 affinities), pi the patient's type frequencies (all labeled cells, held fixed), concentration from a twelfth output; training patients use their own pi. Same architecture body, loss, early stopping, folds, seeds and scoring as R1. Notebooks `g4_affinity_availability.ipynb`, `g4_scrna.ipynb`, `g4_snu21_affinity.ipynb`; code `g4_lib.py`.

**LOPO**, fraction of the unseen patient's ceiling. pi for the unseen patient from its labels (oracle), transductive (labels unused), or the training patients' mean (control). Transductive estimate: iterate pi <- mean over the unseen patient's myeloid cells of softmax(log a + log pi), started at the training mean, until the mean predicted composition equals pi.

| unseen patient | R1 | G4, pi from labels | G4, control (training mean pi) | G4, transductive pi | neoplastic share, true / estimated |
|---|---|---|---|---|---|
{rows4}

Result: **G4 is worse than R1 in all four patients, even with the true pi.** With pi from labels it reaches {pc(g4t.loc['SNU18', 'G4 pi: labels'])}, {pc(g4t.loc['SNU21', 'G4 pi: labels'])}, {pc(g4t.loc['SNU25', 'G4 pi: labels'])} and {pc(g4t.loc['SNU33', 'G4 pi: labels'])}; Spearman stays near R1's (0.31 to 0.44 against 0.33 to 0.46), so the ranking of cells is kept and the levels are wrong. The failure is large where the unseen patient's availability is far outside the training range (SNU33: neoplastic share 0.71 against 0.13 to 0.28 in the others; its myeloid cells' measured neighbors are only 12% neoplastic, so availability is not contact frequency there). The **transductive estimate collapses**: the update is a self-reinforcing map and ran to corners (neoplastic share about 0 in all four patients; myeloid share {g4pi.loc['SNU18', 'myeloid_em']:.2f}, {g4pi.loc['SNU21', 'myeloid_em']:.2f}, {g4pi.loc['SNU25', 'myeloid_em']:.3f}, {g4pi.loc['SNU33', 'myeloid_em']:.3f}), its L1 distance to the true frequencies is 1.0 to 1.8 against 0.3 to 1.0 for simply using the training mean, and the scores are far below zero ({pc(g4t['G4 pi: transductive'].min())} to {pc(g4t['G4 pi: transductive'].max())}). The fixed point of this iteration is the contact frequency, not the global frequency, and it is not a stable estimator of either. One seed per repeat, five repeats; standard deviation of the labels variant 0.05 to 0.73 (`results_g4_lopo.csv`).

**scRNA**, within matched myeloid subtypes, distance in sd units of the measured Xenium composition (lower is better), same measure as R3, R4b, R4c; scRNA predictions averaged over five fold models trained with the MMD term (lambda = 1):

| patient | R3 aligned DM | R4b scRNA frequencies | R4c Xenium frequencies | G4 pi = Xenium | G4 pi = scRNA | G4 transductive pi |
|---|---|---|---|---|---|---|
{rows4s}

G4 with the Xenium pi is within 0.04 of the uncorrected R3 model in each patient (better in SNU21 by 0.04, worse by 0.02 in SNU18, SNU25 and SNU33) and against R4c (the same tissue-prior idea on the old model) it is better in SNU21, SNU25 and SNU33 (SNU33 0.49 against 0.64) and worse in SNU18; with the scRNA frequencies it is worse than with the Xenium ones in every patient. The transductive pi is worse than R3 in all four patients (0.61 to 0.82 against 0.42 to 0.72) and than R4c in three; the estimated neoplastic share is 0 in three patients and 0.12 in SNU18, with myeloid share 0.65 to 0.97 (Xenium 0.05 to 0.33). So estimating pi transductively on scRNA does not remove the dissociation bias; it replaces it with the collapse seen in LOPO.

**Interpretable output, SNU21** (`g4_snu21_affinity_by_subtype.csv`, `g4_snu21_affinity_cells.npz`, `g4_snu21_affinity.png`): a model trained on SNU21 alone (blocks of repeat 0, 86% of ceiling within patient) gives each myeloid cell 11 centered log affinities (positive = contacts that type more than its availability predicts). The large macrophage state mac_5_1_2 (29,504 cells) attracts myeloid ({g4a.loc['mac_5_1_2', 'myeloid']:.1f}), fibroblast ({g4a.loc['mac_5_1_2', 'fibroblast']:.1f}) and lymphoid ({g4a.loc['mac_5_1_2', 'lymphoid']:.1f}) neighbors and avoids neurons ({g4a.loc['mac_5_1_2', 'neurons']:.1f}) and OPC ({g4a.loc['mac_5_1_2', 'OPC']:.1f}); the microglia states attract microglia (mg_1_3 {g4a.loc['mg_1_3', 'microglia']:.1f}), astrocyte and OPC and avoid fibroblast (mg_1_3 {g4a.loc['mg_1_3', 'fibroblast']:.1f}); dc attracts myeloid, fibroblast and lymphoid. Caveats: one patient, one seed; affinities for very rare types (neurons 2.5%, OPC 0.3% of cells) are weakly determined; since G4 fails across patients, this describes what the model learned in SNU21 and is not a validated result.
"""

md += """
## G2. Graph autoencoder for spatial edges (NOT RUN)

Not run, by decision. Reason: G0c showed that the district-scale composition (annulus and ring) cannot be recovered from expression: a DM head trained on the training patients predicts the rings with negative R2 across patients, and averaging local predictions over expression neighbors in the Harmony space does not help. G1 confirmed this for the coupling route (pseudo-labels from optimal transport carry no cross-patient composition signal). A graph autoencoder for spatial edges (inductive encoder on expression plus the mean of expression-kNN neighbors, decoder scoring pairs of cells) sees the same inputs, expression and the feature graph, so there is no information it could use that G0c and G1 did not already have. The library `g2_lib.py` was written and not run, and no result is reported for it. The planned design followed CellContrast and scHolography for pairing cells from expression and the graph autoencoder of Kipf and Welling (2016) for the encoder and decoder. G3 (coordinate regression) was not run either.
"""

g0dt = pd.read_csv("results_g0d_table.csv").set_index("unseen"); g0dl = pd.read_csv("results_g0d_labelled_counts.csv").groupby("rate")[["labelled_in_annulus", "annulus_empty", "labelled_in_ring", "ring_empty"]].mean()
rowsd = "\n".join("| %s | %s | %s | %s | %s | %s | %s |" % (p, pc(g0dt.loc[p, "R1 LOPO"]), pc(g0dt.loc[p, "G0b (all labels)"]), pc(g0dt.loc[p, "G0d 100% labelled"]), pc(g0dt.loc[p, "G0d 10% labelled"]), pc(g0dt.loc[p, "G0d 3% labelled"]), pc(g0dt.loc[p, "G0d 1% labelled"])) for p in PATS)
md += f"""
## G0d. Rings from sparse labels

Notebook `g0d_sparse_labels.ipynb`, `results_g0d*.csv`. A random subset of the unseen patient's cells (all types) is treated as labelled at 10%, 3% and 1%, five independent draws each (draw d goes with fold repeat d); the 50 to 100 um annulus (excluding the cell's 1-hop and 2-hop Delaunay neighbors) and the 100 to 200 um ring are computed from the labelled cells only (empty ring = zeros) and fed with the 347 genes to the G0b DM head. Training patients get rings from their own random subsets at the same rate, so training and test inputs carry the same noise. 100% labelled is a reference with the same narrower annulus (G0b's annulus is everything within 100 um after the hop exclusion). LOPO fraction of the unseen patient's ceiling:

| unseen patient | R1 | G0b (all labels) | G0d 100% | G0d 10% | G0d 3% | G0d 1% |
|---|---|---|---|---|---|---|
{rowsd}

Labelled cells per myeloid cell, mean over patients: annulus {g0dl.loc[0.10, 'labelled_in_annulus']:.1f}, ring {g0dl.loc[0.10, 'labelled_in_ring']:.0f} at 10%; annulus {g0dl.loc[0.03, 'labelled_in_annulus']:.1f}, ring {g0dl.loc[0.03, 'labelled_in_ring']:.0f} at 3%; annulus {g0dl.loc[0.01, 'labelled_in_annulus']:.1f}, ring {g0dl.loc[0.01, 'labelled_in_ring']:.1f} at 1% (empty annulus for {pc(g0dl.loc[0.01, 'annulus_empty'])} of cells at 1%). The gain falls smoothly with the labelled fraction and does not vanish at 1% (every patient stays above R1). The one-sentence answer is in the closing section below.
"""


m1 = pd.read_csv("results_m1_table.csv", header = 0); m1m = pd.read_csv("results_m1_merged.csv"); m1c = pd.read_csv("results_m1_concentration_table.csv", header = [0, 1], index_col = 0) if False else pd.read_csv("results_m1_concentration.csv"); m1s = pd.read_csv("results_m1_selective.csv"); m1f = pd.read_csv("results_m1_flags.csv")
tt = m1m.groupby(["regime", "n"])[["mlp_fraction", "multinomial_fraction", "dm_fraction", "mlp_spearman", "multinomial_spearman", "dm_spearman", "multinomial_nll", "dm_nll"]].mean(); dp = (m1m.multinomial_fraction - m1m.dm_fraction).groupby([m1m.regime, m1m.n]); conc = m1c.groupby(["regime", "n"])[["A_median", "A_q25", "A_q75", "A_min", "overdispersion_N6_median"]].mean()
rows_m = "\n".join("| %s | %s | %s | %s | %s | %s | %.2f / %.2f | %s |" % (r, n, pc(tt.loc[(r, n), "mlp_fraction"]), pc(tt.loc[(r, n), "multinomial_fraction"]), pc(tt.loc[(r, n), "dm_fraction"]), "%+.1f" % (100 * dp.mean().loc[(r, n)]), tt.loc[(r, n), "multinomial_nll"], tt.loc[(r, n), "dm_nll"], "%d of 5" % (dp.apply(lambda x: (x > 0).sum()).loc[(r, n)])) for (r, n) in tt.index)
rows_c = "\n".join("| %s | %s | %.1f (%.1f to %.1f) | %.1f | %.2f |" % (r, n, conc.loc[(r, n), "A_median"], conc.loc[(r, n), "A_q25"], conc.loc[(r, n), "A_q75"], conc.loc[(r, n), "A_min"], conc.loc[(r, n), "overdispersion_N6_median"]) for (r, n) in conc.index)
sa = m1s.groupby(["n", "retained"]).mean(numeric_only = True); fl1 = m1f.groupby("n").mean(numeric_only = True)
rows_s = "\n".join("| %s | %d%% | %s | %s | %s | %s |" % (n, round(100 * f), pc(sa.loc[(n, f), "same predictor (MSE MLP), score DM"]), pc(sa.loc[(n, f), "same predictor (MSE MLP), score multinomial"]), pc(sa.loc[(n, f), "own predictions, DM"]), pc(sa.loc[(n, f), "own predictions, multinomial"])) for (n, f) in sa.index)
md += f"""
## M1. Multinomial head against MSE and DM (SNU21, rung-2 folds)

Same MLP (347-256-128-11), softmax output, loss = negative multinomial log-likelihood of the observed neighbor counts; same data, folds, paired draws, 1,000-cell validation set and early stopping as STEP9 rungs 2 and 2b; n = 1000 and all, block and random holdout, five repeats. The DM column is retrained with identical code and reproduces the stored STEP9 DM exactly (mean absolute difference 0.000 in fraction of ceiling and in NLL). Notebook `m1_multinomial_head.ipynb`, `results_m1*.csv`.

| holdout | n | MSE | multinomial | DM | multinomial minus DM (points) | NLL multinomial / DM (nats per cell) | folds multinomial higher |
|---|---|---|---|---|---|---|---|
{rows_m}

Fraction of the split-half ceiling; mean over five folds. The multinomial beats the MSE head in every setting (by 8 to 9 points at n = 1000, about 2 at n = all) and loses to the DM in every setting and every fold (0 of 20 folds higher). It does **not** match the DM within one point; the smallest gap is {abs(100 * dp.mean().loc[('random', 'all')]):.1f} points (random holdout, n = all), the largest {abs(100 * dp.mean().loc[('block', '1000')]):.1f} (block, n = 1000). Held-out NLL is lower for the DM in every setting (it is the richer likelihood; 0.02 to 0.13 nats per cell).

**Fitted DM concentration sums** (A = sum of alpha over held-out cells; (N + A)/(1 + A) is the DM variance inflation over a multinomial at N labeled neighbors, shown at N = 6):

| holdout | n | median A (quartiles) | smallest A | overdispersion at N = 6 (median) |
|---|---|---|---|---|
{rows_c}

The sums are small, not large: median 10 at n = 1000 and 25 at n = all, no cell above 100 (at most 0.1% above 50), so the DM is clearly overdispersed relative to a multinomial (variance 1.2 to 1.5 times at N = 6) and is **not collapsing to a multinomial**. Why the DM gives better point predictions was not tested here; the observation is that the extra likelihood flexibility is used.

**Abstention test** (block holdout, 10 paired settings; score = log likelihood at the model's own expected counts at N0 = 6; selective R2 of the retained cells):

| n | retained | MSE predictor, DM score | MSE predictor, multinomial score | DM own predictions, DM score | multinomial own predictions, multinomial score |
|---|---|---|---|---|---|
{rows_s}

With the **same predictor** the two scores are indistinguishable: the paired difference is at most 1.6 points of selective R2 and its sign changes across folds (DM higher in 0 to 4 of 5 folds), the Spearman between score and error is 0.25 for both. With **each model's own predictions** the DM is better at n = 1000 (+3.8 and +3.6 points at 70% and 90% retained, 5 of 5 folds), but that gain reflects the DM's better point predictions, not a better ordering of cells. The scores do differ on out-of-distribution cells: at the threshold that flags 10% of validation cells, the DM flags {pc(fl1.loc['1000', 'flag scRNA, DM'])} (n = 1000) and {pc(fl1.loc['all', 'flag scRNA, DM'])} (n = all) of the SNU21 scRNA cells against {pc(fl1.loc['1000', 'flag scRNA, multinomial'])} and {pc(fl1.loc['all', 'flag scRNA, multinomial'])} for the multinomial, with the same flag rate on held-out Xenium ({pc(fl1.loc['all', 'flag held-out Xenium, DM'])} against {pc(fl1.loc['all', 'flag held-out Xenium, multinomial'])}); the DM score is the more sensitive to platform shift.

**Decision.** The rule was: rename to "count likelihood" and make the multinomial the default only if it matches the DM within a point. It does not (DM higher by 1.7 to 6.9 points in every setting), so **the DM stays the default and nothing is renamed**; the DM is kept on accuracy grounds, not on abstention: with the same predictor its likelihood score is **not** measurably better at ordering cells than the multinomial's (at n = all and 70% retained the multinomial score is even 1.6 points higher, in 5 of 5 folds), so had the multinomial matched the DM the abstention test would not have saved the DM. The one thing the DM score does differently is flag more of the scRNA cells. The multinomial is a reasonable cheaper alternative to the MSE head when a count likelihood is wanted without the extra concentration output.
"""

h1 = pd.read_csv("results_h1_table.csv").set_index("unseen"); h1q = pd.read_csv("results_h1_axis_prediction_table.csv", index_col = [0, 1])
rows_h1 = "\n".join("| %s | %s | %s | %s | %s | %s | %s |" % (p, pc(h1.loc[p, "R1 LOPO: "]), pc(h1.loc[p, "G0b oracle rings: "]), pc(h1.loc[p, "true: hypoxia distance"]), pc(h1.loc[p, "true: vessel distance"]), pc(h1.loc[p, "true: both axes"]), pc(h1.loc[p, "predicted: both axes"])) for p in PATS)
rows_h1q = "\n".join("| %s | %s | %.2f / %.2f | %s | %.2f / %.2f |" % (p, pc(h1q.loc[(p, "hyp"), "fraction"]), h1q.loc[(p, "hyp"), "r2"], h1q.loc[(p, "hyp"), "spearman"], pc(h1q.loc[(p, "ves"), "fraction"]), h1q.loc[(p, "ves"), "r2"], h1q.loc[(p, "ves"), "spearman"]) for p in PATS)
md += f"""
## H1. Environmental axes as context

Notebook `h1_environment_axes.ipynb` (its last cell was re-run from `results_h1.csv` after a pandas merge error; the training cells are unchanged), `results_h1*.csv`. Axes per myeloid cell from its own patient's Xenium section: **hypoxia distance** = log(1 + um to the nearest hypoxic-region cell), where the program score is the mean z-scored log expression of VEGFA, BNIP3, HILPDA and ALDOA (the only four canonical hypoxia genes on the 347-gene panel), smoothed over all cells within 200 um, and the region is the top 10% of cells by smoothed score; **vessel distance** = log(1 + um to the nearest endothelial cell). Both ignore the cell and its 1-hop and 2-hop Delaunay neighbors (no composition leak, as in G0b). **LYNX pseudotime is not included**: it exists only for SNU21, so no leave-one-patient-out is possible, and the per-cell values live on the VM (`results/lynx_snu21_t.parquet`), not in the local copy; it is not computed for the other three patients.

**(a) Predicting each axis from expression, LOPO** (fraction of the axis ceiling; R2 / Spearman; held-out blocks, five repeats):

| unseen patient | hypoxia distance: fraction of ceiling | R2 / Spearman | vessel distance: fraction of ceiling | R2 / Spearman |
|---|---|---|---|---|
{rows_h1q}

The ceilings (split-half of the reference set, Spearman-Brown) are 1.00 for hypoxia distance (the region is large, so halving it barely changes the distance; this ceiling is uninformative) and 0.74 to 0.87 for vessel distance. Expression predicts the hypoxia axis well in SNU18 (R2 0.46, Spearman 0.70) and poorly or not at all elsewhere (R2 below 0.01 in the other three patients); the vessel axis is not predicted across patients in any (R2 below zero everywhere, Spearman 0.19 to 0.32).

**(b), (c) DM head with the axes as context, LOPO** (fraction of the unseen patient's ceiling; same folds, seeds and scoring as R1 and G0b; (c) is nested as in G0c):

| unseen patient | R1 | G0b (oracle rings) | true hypoxia | true vessel | true both | predicted both |
|---|---|---|---|---|---|---|
{rows_h1}

**One sentence per axis.** *Hypoxia distance:* even the true axis gives no gain across patients (SNU18 {pc(h1.loc['SNU18', 'R1 LOPO: '])} to {pc(h1.loc['SNU18', 'true: hypoxia distance'])}, all four patients within 4 points of R1), so a one-number gradient toward hypoxic tissue is not the missing district context, although expression predicts it in SNU18. *Vessel distance:* the true axis adds at most 1 to 2 points (SNU18 {pc(h1.loc['SNU18', 'true: vessel distance'])}, SNU25 {pc(h1.loc['SNU25', 'true: vessel distance'])} against {pc(h1.loc['SNU25', 'R1 LOPO: '])}) and it is not predictable across patients, so it does not transfer either. Predicted axes behave like R1 (within 3 points of it everywhere). Compared with G0b, whose 22 ring fractions lift SNU18 to {pc(h1.loc['SNU18', 'G0b oracle rings: '])}, two scalar axes carry almost none of the district information. Caveats: the hypoxia score uses four genes; the axes are defined at one scale (200 um smoothing); the axes of neighboring cells include this cell's expression in their smoothing, a minor leak that would make axis prediction easier, not harder.
"""

h3 = pd.read_csv("results_h3_table.csv").set_index("unseen"); H3V = ["raw predicted rings (G0c i)", "(a) mapped to pooled training distribution", "(b) mapped to the unseen patient's true distribution (G0e)"]
rows_h3 = "\n".join("| %s | %s | %s | %s | %s | %s |" % (p, pc(h3.loc[p, "R1 LOPO"]), pc(h3.loc[p, "G0b oracle rings"]), *[pc(h3.loc[p, v]) for v in H3V]) for p in PATS)
md += f"""
## H3. Quantile mapping of the predicted rings

Notebook `h3_quantile_mapping.ipynb`, `results_h3*.csv`. G0c (i) predicts the annulus and the 100 to 200 um ring from expression with the right order of cells (Spearman 0.25 to 0.46) and the wrong levels. H3 keeps each type's predicted order and replaces the values by the same within-patient quantile of (a) the pooled true ring distribution of the training patients (no label of the unseen patient) or (b) the unseen patient's own true ring distribution per type (G0e, an oracle at tumor level: the marginal only). The 22 mapped fractions feed the G0b DM head, nested as in G0c; LOPO fraction of the unseen patient's ceiling, five repeats.

| unseen patient | R1 | G0b (oracle rings) | G0c (i) raw predicted | H3 (a) pooled training distribution | H3 (b) unseen patient's true distribution |
|---|---|---|---|---|---|
{rows_h3}

**Result.** Quantile mapping does not recover the oracle gain: (a) is within 4 points of R1 in every patient (SNU25 {pc(h3.loc['SNU25', H3V[1]])} against {pc(h3.loc['SNU25', 'R1 LOPO'])} is the largest change), and even (b), which gives each ring type exactly the right distribution for the unseen patient, leaves SNU18 at {pc(h3.loc['SNU18', H3V[2]])} (R1 {pc(h3.loc['SNU18', 'R1 LOPO'])}; G0b {pc(h3.loc['SNU18', 'G0b oracle rings'])}). The reason is in the ring quality: the mapped fractions still have negative R2 against the true rings (SNU18 annulus {-0.93:.2f} for (a) and {-0.21:.2f} for (b)), because matching the marginal spreads the predictions over the full true variance while their rank correlation with the truth is only 0.25 to 0.46, which costs more squared error than it saves. So the missing ingredient is not the level of the context but the cell-by-cell content of it, which expression does not carry. Caveat: one set of ring heads (one seed); (b) uses the unseen patient's labels in aggregate and is shown only as a bound.
"""

h2t = pd.read_csv("results_h2_table.csv").set_index("unseen"); h2sp = pd.read_csv("results_h2_spearman.csv"); h2m = pd.read_csv("results_h2_matching.csv"); H2V = ["own factorization of the unseen patient (as specified)", "projection onto the training reference programs (control)"]
h2a = h2sp.assign(a = h2sp.spearman.abs()).groupby(["method", "unseen"]).a.agg(["max", "median"])
rows_h2 = "\n".join("| %s | %s | %s | %s | %s | %.2f / %.2f | %.2f / %.2f |" % (p, pc(h2t.loc[p, "R1 LOPO"]), pc(h2t.loc[p, "G0b oracle rings"]), pc(h2t.loc[p, H2V[0]]), pc(h2t.loc[p, H2V[1]]), h2a.loc[("own", p), "max"], h2a.loc[("own", p), "median"], h2a.loc[("proj", p), "max"], h2a.loc[("proj", p), "median"]) for p in PATS)
mm = h2m[h2m.unseen == h2m.patient].set_index("unseen").mean_cosine_matched_top5
md += f"""
## H2. Multicellular-program context (expression only)

Notebook `h2_multicellular_programs.ipynb`, `results_h2*.csv`. A cNMF-style factorization (NMF, 10 programs, all cell types of the patient, 347 genes, usages normalized per cell) is fitted on the **unseen patient's own cells** (expression only, no labels or positions), its programs are matched to 10 reference programs fitted on cells sampled from the three training patients (Hungarian matching on gene-weight cosine; the matched cosine of the top 5 is {mm.min():.2f} to {mm.max():.2f} for the unseen patients, lowest for SNU18 and SNU33), and the 5 reference programs with the largest usage variance are kept; training patients are processed the same way. Control: every patient projected onto the reference programs. DM head with the 5 usages as extra inputs, LOPO, same folds, seeds, scaling, scoring.

| unseen patient | R1 | G0b (oracle rings) | H2 own factorization | H2 projection (control) | Spearman with the true rings, own: max / median abs | projection: max / median abs |
|---|---|---|---|---|---|---|
{rows_h2}

Spearman is between each of the 5 program usages of the unseen patient's myeloid cells and the 22 true ring fractions (annulus and ring, 11 types; 110 pairs); the maximum is a post-hoc selection among 110 pairs and is shown only to say what the programs can contain, the median is the typical pair.

**Result.** The programs do carry district information inside the patient: the strongest pairs reach |rho| 0.57 to 0.79 (for example a program with the 100 to 200 um oligodendrocyte fraction at 0.67 in SNU18, with the annulus astrocyte fraction at 0.79 in SNU33), and they are largely cell-type and tissue-region programs (oligodendrocyte, neuron, pericyte, astrocyte signals), but the typical pair is weak (median |rho| 0.09 to 0.27). They do **not** give a cross-patient context: the DM head with the loadings is at or below R1 in all four patients (SNU18 {pc(h2t.loc['SNU18', H2V[0]])} against {pc(h2t.loc['SNU18', 'R1 LOPO'])}, SNU21 {pc(h2t.loc['SNU21', H2V[0]])} against {pc(h2t.loc['SNU21', 'R1 LOPO'])}), as does the projection control. The relation between a program and the surrounding composition is patient-specific, and the matching of programs across patients is imperfect (mean cosine as low as {h2m.mean_cosine_matched_top5.min():.2f}), so what the programs encode in one tumor cannot be transferred as a learned mapping from the other three. Caveats: one choice of k (10) and of 5 programs; one seed.
"""
h4t = pd.read_csv("results_h4_table.csv", header = [0, 1], index_col = 0); h4tau = pd.read_csv("results_h4_tau.csv"); HM = "hierarchical DM (prior on z)"; PM = "plain DM (R1)"
rows_h4 = "\n".join("| %s | %s / %s | %.3f / %.3f | %s / %s | %s / %s | %.2f / %.2f |" % (p, pc(h4t.loc[p, ("fraction", PM)]), pc(h4t.loc[p, ("fraction", HM)]), h4t.loc[p, ("width", PM)], h4t.loc[p, ("width", HM)], pc(h4t.loc[p, ("coverage", PM)]), pc(h4t.loc[p, ("coverage", HM)]), pc(h4t.loc[p, ("flag", PM)]), pc(h4t.loc[p, ("flag", HM)]), h4t.loc[p, ("nll", PM)], h4t.loc[p, ("nll", HM)]) for p in PATS)
md += f"""
## H4. Hierarchical DM: does the model know that it does not know?

Notebook `h4_hierarchical_dm.ipynb`, `results_h4*.csv`. DM head whose concentration has a patient-level random effect, A_i = exp(log A0(x_i) + z_p), z_p ~ N(0, tau^2), the mean composition independent of z; for the unseen patient z is marginalized over the population prior (64 draws). Plain DM head retrained alongside (same folds, seeds, scaling). LOPO, five repeats, held-out blocks; plain / hierarchical:

| unseen patient | fraction of ceiling | 80% interval width | coverage (nominal 80%) | flag rate (10% on validation) | predictive NLL |
|---|---|---|---|---|---|
{rows_h4}

**Result.** Accuracy stays at R1 within noise (SNU18 {pc(h4t.loc['SNU18', ('fraction', HM)])} against {pc(h4t.loc['SNU18', ('fraction', PM)])}; SNU25 {pc(h4t.loc['SNU25', ('fraction', HM)])} against {pc(h4t.loc['SNU25', ('fraction', PM)])}, standard deviation over repeats 0.09 to 0.20). **The model does not come to know that it does not know**: the intervals are no wider (SNU18 {h4t.loc['SNU18', ('width', HM)]:.3f} against {h4t.loc['SNU18', ('width', PM)]:.3f}), the coverage is unchanged, and the flag rate on SNU18 rises only from {pc(h4t.loc['SNU18', ('flag', PM)])} to {pc(h4t.loc['SNU18', ('flag', HM)])} (SNU33 falls from {pc(h4t.loc['SNU33', ('flag', PM)])} to {pc(h4t.loc['SNU33', ('flag', HM)])}). Predictive NLL is better in SNU18 ({h4t.loc['SNU18', ('nll', HM)]:.2f} against {h4t.loc['SNU18', ('nll', PM)]:.2f}) and worse in SNU25 and SNU33. Reasons visible in the fit: the estimated patient effects of the training patients are tiny (|z| at most 0.11, `results_h4_tau.csv`), so the data show no patient-to-patient variation in concentration to carry over to a new patient; tau stays near its starting value (about 0.7) because three patients cannot identify it; and SNU18's failure is a bias in the mean composition, which a concentration effect cannot express. Both models over-cover the nominal 80% (92 to 95%) because the observed fractions are discrete at small N. A patient effect on the mean (not tested) would be the natural next model. Caveat: one seed per repeat, three training patients.
"""


h4b = pd.read_csv("results_h4b_table.csv", header = [0, 1], index_col = 0); h4bs = pd.read_csv("results_h4b_tau.csv"); HB = "hierarchical DM, patient shift on the mean"
rows_h4b = "\n".join("| %s | %s / %s | %.3f / %.3f | %s / %s | %s / %s | %.2f / %.2f |" % (p, pc(h4b.loc[p, ("fraction", PM)]), pc(h4b.loc[p, ("fraction", HB)]), h4b.loc[p, ("width", PM)], h4b.loc[p, ("width", HB)], pc(h4b.loc[p, ("coverage", PM)]), pc(h4b.loc[p, ("coverage", HB)]), pc(h4b.loc[p, ("flag", PM)]), pc(h4b.loc[p, ("flag", HB)]), h4b.loc[p, ("nll", PM)], h4b.loc[p, ("nll", HB)]) for p in PATS)
zn = h4bs[[c for c in h4bs.columns if c.startswith("znorm_")]].stack().mean()
md += f"""
## H4b. Hierarchical DM with a patient effect on the mean (final run)

Notebook `h4b_hierarchical_mean.ipynb`, `results_h4b*.csv`. Same as H4 but the patient effect is a per-type additive shift b_p in logit space on the mean composition, m = softmax(f(x) + b_p), b_p ~ N(0, sigma^2 I) with sigma learned; the concentration has no patient effect; the unseen patient gets the population prior (64 draws of b), the point prediction is the mean over the draws. LOPO, five repeats, held-out blocks; plain DM (R1) / hierarchical:

| unseen patient | fraction of ceiling | 80% interval width | coverage (nominal 80%) | flag rate (10% on validation) | predictive NLL |
|---|---|---|---|---|---|
{rows_h4b}

**SNU18.** Accuracy {pc(h4b.loc['SNU18', ('fraction', HB)])} against {pc(h4b.loc['SNU18', ('fraction', PM)])} (standard deviation over repeats 0.09, so not a reliable gain); the 80% interval is {h4b.loc['SNU18', ('width', HB)]:.3f} wide against {h4b.loc['SNU18', ('width', PM)]:.3f} (+{100 * (h4b.loc['SNU18', ('width', HB)] / h4b.loc['SNU18', ('width', PM)] - 1):.0f}%) with the same coverage ({pc(h4b.loc['SNU18', ('coverage', HB)])} against {pc(h4b.loc['SNU18', ('coverage', PM)])}); the flag rate rises from {pc(h4b.loc['SNU18', ('flag', PM)])} to {pc(h4b.loc['SNU18', ('flag', HB)])}. In the other patients accuracy is at or below R1 ({pc(h4b.loc['SNU21', ('fraction', HB)])} against {pc(h4b.loc['SNU21', ('fraction', PM)])}, {pc(h4b.loc['SNU25', ('fraction', HB)])} against {pc(h4b.loc['SNU25', ('fraction', PM)])}, {pc(h4b.loc['SNU33', ('fraction', HB)])} against {pc(h4b.loc['SNU33', ('fraction', PM)])}). The learned sigma is about {h4bs.sigma.mean():.2f} and the fitted shifts of the training patients have norm {zn:.2f} over 11 types (small). **Verdict:** a patient effect on the mean behaves like the concentration effect of H4: the model is somewhat more cautious on SNU18 (flag rate +{100 * (h4b.loc['SNU18', ('flag', HB)] - h4b.loc['SNU18', ('flag', PM)]):.0f} points) but the intervals do not widen in a way that reflects a 60-point loss, and the coverage is unchanged, so it still does not know that it does not know. Three training patients cannot teach a population prior over patient shifts.
"""
g0e = pd.read_csv("results_g0e_table.csv").set_index("unseen"); GE = ["(i) own true rings (G0b)", "(ii) G0e: K = 50 draws from the unseen patient's distribution", "(iii) control: K = 50 draws from the training patients' distribution"]
rows_g0e = "\n".join("| %s | %s | %s | %s | %s |" % (p, pc(g0e.loc[p, "R1 LOPO"]), pc(g0e.loc[p, GE[0]]), pc(g0e.loc[p, GE[1]]), pc(g0e.loc[p, GE[2]])) for p in PATS)
md += f"""
## G0e. Tumor-level context distribution (oracle)

Notebook `g0e_tumor_level_context.ipynb`, `results_g0e*.csv`. The G0b model (each cell's true annulus and ring as inputs, trained on the three training patients) is evaluated on the unseen patient with the cell's own context replaced by **K = 50 independent draws** of a 22-vector from the unseen patient's own empirical distribution of true ring vectors (random myeloid cells of that patient, unrelated to the test cell); the 50 predicted compositions are averaged. It is an oracle at tumor level (the unseen patient's labels in aggregate, not cell by cell). Control: the same with draws from the pooled training patients. LOPO fraction of the unseen patient's ceiling, five repeats:

| unseen patient | R1 | own true rings (G0b) | G0e, unseen patient's distribution | control, training patients' distribution |
|---|---|---|---|---|
{rows_g0e}

**Result.** Knowing only the tumor-level distribution of the context is worth something in two patients and not in the others: against R1 it gives {pc(g0e.loc['SNU18', GE[1]])} against {pc(g0e.loc['SNU18', 'R1 LOPO'])} in SNU18 and {pc(g0e.loc['SNU25', GE[1]])} against {pc(g0e.loc['SNU25', 'R1 LOPO'])} in SNU25, the same in SNU21 ({pc(g0e.loc['SNU21', GE[1]])}) and less in SNU33 ({pc(g0e.loc['SNU33', GE[1]])} against {pc(g0e.loc['SNU33', 'R1 LOPO'])}). It beats the control with the wrong distribution by {round(100 * (g0e.loc['SNU18', GE[1]] - g0e.loc['SNU18', GE[2]]))}, {round(100 * (g0e.loc['SNU21', GE[1]] - g0e.loc['SNU21', GE[2]]))}, {round(100 * (g0e.loc['SNU25', GE[1]] - g0e.loc['SNU25', GE[2]]))} and {round(100 * (g0e.loc['SNU33', GE[1]] - g0e.loc['SNU33', GE[2]]))} points (SNU18, SNU21, SNU25, SNU33), so the tumor's own distribution carries information that another tumor's does not, but both are far below the cell-level context (G0b: {pc(g0e.loc['SNU18', GE[0]])}, {pc(g0e.loc['SNU21', GE[0]])}, {pc(g0e.loc['SNU25', GE[0]])}, {pc(g0e.loc['SNU33', GE[0]])}). Averaging predictions over random contexts also asks a model trained on true per-cell contexts to work on inputs it never saw paired with that cell, which is why SNU33 falls below R1. Caveat: oracle, one trained model per fold.
"""
tg = pd.read_csv("results_tangram_heldout.csv"); tgs = pd.read_csv("results_tangram_scrna.csv").iloc[0]; r4 = pd.read_csv("../09_transfer_lopo/results_r4c_scrna_labelshift.csv"); r4 = r4[r4.patient == "SNU21"].set_index("model")
md += f"""
## Tangram baseline on SNU21

Notebook `tangram_baseline.ipynb`, `results_tangram_*.csv`. A Tangram-style mapping (re-implemented objective: gene-wise and cell-wise cosine similarity plus a uniform-density KL term, Adam, learning rate 0.1, 300 steps; `tangram-sc` itself was not installed, so this is not the package) of query cells onto Xenium reference cells at cell resolution; each query cell inherits the M-weighted composition of the reference cells it maps to. SNU21, rung-2 block folds, 3,000 held-out query cells and 8,000 reference cells per fold (the same 3,000 cells are used for all rows of the first table).

| model | fraction of the SNU21 block ceiling (mean of five folds) | Spearman |
|---|---|---|
| subtype-mean floor | {pc(tg.floor_fraction.mean())} | |
| Tangram-style mapping | {pc(tg.tangram_fraction.mean())} (sd {tg.tangram_fraction.std():.2f}) | {tg.tangram_spearman.mean():.2f} |
| DM head (STEP9 rung 2b, n = all) | {pc(tg.dm_fraction.mean())} (sd {tg.dm_fraction.std():.2f}) | {tg.dm_spearman.mean():.2f} |

With the 1,287 SNU21 scRNA cells as the query, mapped to the same reference and averaged over the five folds, the distance to the measured Xenium composition (STEP6 measure, sd units, lower is better) is {tgs.w1_within_matched_subtypes:.3f} within matched subtypes and {tgs.w1_all_cells:.3f} over all cells, against {r4.loc['uncorrected', 'w1_within_matched_subtypes']:.3f} and {r4.loc['uncorrected', 'w1_all_cells']:.3f} for the aligned DM head (R3), {r4.loc['R4c: Xenium frequencies (tissue prior)', 'w1_within_matched_subtypes']:.3f} and {r4.loc['R4c: Xenium frequencies (tissue prior)', 'w1_all_cells']:.3f} for R4c, and {r4.loc['R4b: scRNA frequencies', 'w1_within_matched_subtypes']:.3f} and {r4.loc['R4b: scRNA frequencies', 'w1_all_cells']:.3f} for R4b. **Verdict:** mapping by expression similarity inherits some composition signal (above the floor, {pc(tg.tangram_fraction.mean())} of the ceiling) but is far below the DM head ({pc(tg.dm_fraction.mean())}) on held-out Xenium, and on scRNA it is worse than the aligned DM head and than R4c within matched subtypes. Caveats: re-implementation, 300 steps and a 3,000 by 8,000 subsample chosen for cost, one seed per fold, no tuning.

## Not run

* **Nicheformer embeddings:** not run; no GPU time was available (the VM was not started).
* **LYNX pseudotime across patients:** not run; only SNU21 has LYNX output and the per-cell values are on the VM.
* **G2 and G3:** not run, reasons in the G2 section.

**Freeze.** With these runs the experiments of STEP10 are closed; the numbers in this report are traced to files by `verify_numbers.py` (`results/FINAL_TABLE.csv`, untraced numbers in `results/untraced_step8_10.txt`).
"""

md += open("closing_text.md").read()

inv = pd.read_csv("results_inverted_table.csv"); iv = lambda st, m, p: inv[(inv.setting == st) & (inv.model == m) & (inv.patient == p)].fraction.iloc[0]; ir = pd.read_csv("results_inverted.csv")
rows_inv = "\n".join("| %s | %s | %s | %s | %s | %s |" % (p, pc(iv("within patient (block)", "DM head (R1)", p)), pc(iv("within patient (block)", "ridge x to c (direct)", p)), pc(iv("within patient (block)", "inversion, MAP", p)), pc(iv("within patient (block)", "inversion, posterior mean (Laplace)", p)), pc(iv("within patient (block)", "training mean composition", p))) for p in PATS)
rows_invl = "\n".join("| %s | %s | %s | %s | %s | %s |" % (p, pc(iv("leave one patient out", "DM head (R1)", p)), pc(iv("leave one patient out", "ridge x to c (direct)", p)), pc(iv("leave one patient out", "inversion, MAP", p)), pc(iv("leave one patient out", "inversion, posterior mean (Laplace)", p)), pc(iv("leave one patient out", "training mean composition", p))) for p in PATS)
fw = ir.groupby("setting").forward_r2_heldout.mean()
md += f"""
## Addendum A. Inverted forward model (added after the freeze)

Notebook `inverted_forward_model.ipynb`, `results_inverted*.csv`, figure `inverted_forward_model.png`. The additive ridge of the 4762 project is the forward model x = b0 + sum_k b_k c_k (standardized 347-gene expression of a myeloid cell on its 11 neighbor-type fractions; penalty chosen on 1,000 training cells; residual variance per gene from the training fit). It is inverted with a Dirichlet prior on c (mean = training mean composition, total concentration {ir.prior_concentration.mean():.1f} from the method of moments), a Gaussian likelihood, a MAP found by gradient descent in softmax coordinates and the posterior mean from a Laplace approximation (exact Hessian, 400 draws). Fraction of the patient's ceiling, five repeats, same folds and cells as the DM head (R1) and a direct ridge x to c:

Within patient, block holdout.

| patient | DM head | direct ridge | inversion, MAP | inversion, posterior mean | training mean |
|---|---|---|---|---|---|
{rows_inv}

Leave one patient out.

| unseen patient | DM head | direct ridge | inversion, MAP | inversion, posterior mean | training mean |
|---|---|---|---|---|---|
{rows_invl}

**Result.** The inversion does not work: the posterior mean is below even the training-mean composition in 7 of 8 cases (SNU33 within patient ties with it, {pc(iv('within patient (block)', 'inversion, posterior mean (Laplace)', 'SNU33'))} against {pc(iv('within patient (block)', 'training mean composition', 'SNU33'))}), and the MAP is negative in 7 of 8 cases (SNU33 within patient the exception, {pc(iv('within patient (block)', 'inversion, MAP', 'SNU33'))}). Spearman is lower than the DM head's as well (posterior mean {ir[ir.model.str.contains('posterior')].spearman.mean():.2f} against about 0.40). The forward model explains only {100 * fw['within patient (block)']:.0f}% of held-out expression variance from the true composition within patient and {100 * fw['leave one patient out']:.0f}% leave one patient out (negative), so expression carries almost no additive signal about composition; the Gaussian likelihood treats the 347 genes as independent given c while their residuals are strongly correlated (cell identity), so it is overconfident and the posterior mean chases noise. Discriminative heads (direct ridge {pc(inv[(inv.setting == 'within patient (block)') & (inv.model == 'ridge x to c (direct)')].fraction.mean())} within patient, DM head {pc(inv[(inv.setting == 'within patient (block)') & (inv.model == 'DM head (R1)')].fraction.mean())}) are far better. Caveats: one forward model (no subtype term, as specified), one prior, no tempering of the likelihood.
"""

open("../../docs/notes/10_context.md", "w").write(md); print("docs/notes/10_context.md", len(md.split()), "words")
