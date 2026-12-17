"""Writes docs/notes/08_supervision.md from the result CSVs in this folder and notebook_data/snu21/baselines.json, results/placebo_snu21.csv, results/step10_scrna_shift_e100_all.csv."""
import json, pandas as pd
B = json.load(open("../../notebook_data/snu21/baselines.json"))["regimes"]; C = json.load(open("../../notebook_data/snu21/ceiling.json"))["composition"]
f81 = pd.read_csv("results_8_1_floor.csv").groupby("regime").fraction.mean()
h = pd.read_csv("results_8_2_hidden_pairs.csv"); r3 = pd.read_csv("results_8_3_scrna_first.csv"); pl = pd.read_csv("../../results/placebo_snu21.csv"); pl = pl[pl.target == "composition"].groupby("regime").fraction_true.mean()
la = pd.read_csv("results_8_5a_layout.csv").set_index("layout"); gb = pd.read_csv("results_8_5b_generated.csv").set_index("generator")
old = pd.read_csv("../../results/step10_scrna_shift_e100_all.csv"); old = old[(old.patient == "SNU21") & (old.target == "composition")].groupby("variant")[["w1norm_sub_mean", "w1_subnorm_sub_mean"]].mean()
g = lambda v, rg, col: h[(h.version == v) & (h.regime == rg)][col].mean(); p = lambda x: f"{100 * x:.0f}%"; p1 = lambda x: f"{100 * x:.1f}%"
pe = {r: B[r]["encoder"]["summary_composition"]["fraction_mean"] for r in B}; pk = {r: B[r]["knn"]["summary_composition"]["fraction_mean"] for r in B}
A_, B_ = r3.fraction_A_scRNA_stats.mean(), r3.fraction_B_xenium_stats.mean()
gate = g("stratified", "block", "fraction") - f81["block"]
md = f"""# STEP8: scRNA-first niche prediction

Series run on SNU21 only, plain PyTorch, small MLPs, composition (11 neighbor types) as the target, shared 347 genes. All notebooks are executed with outputs in this folder. Everything was run on a laptop (CPU) because the arrays in `notebook_data/snu21/` were already local. Numbers below are copied from the result CSVs by `make_report.py`.

## Result in one paragraph

A model that never sees a cell matched to its own composition, only the distribution of compositions inside each subtype, does not learn a usable per-cell predictor. With Xenium cells as inputs (8.2) the stratified model scores {p(g('stratified','block','fraction'))} of the composition ceiling on block holdout against a floor of {p1(f81['block'])} and a paired encoder at {p(pe['block'])}. With scRNA cells as inputs (8.3) it scores {p(A_)} (scRNA statistics only) or {p(B_)} (Xenium scaling statistics). Gate A failed, so the flow (8.4) and the other patients (8.6) were not run. The layout experiments (8.5) are independent of the gate and are reported below.

## Table of numbers (fraction of the split-half composition ceiling; ceiling R2 = {C['block']['mean']:.3f} block, {C['random']['mean']:.3f} random)

| model | block | random | mean per-cell correlation (block, random) |
|---|---|---|---|
| noise ceiling | 100% | 100% | |
| paired encoder, Xenium inputs and per-cell targets (upper bound) | {p(pe['block'])} | {p(pe['random'])} | |
| paired kNN | {p(pk['block'])} | {p(pk['random'])} | |
| paired encoder with targets permuted across cells (placebo) | {p(pl['block'])} | {p(pl['random'])} | |
| 8.1 floor: subtype-mean composition | {p1(f81['block'])} | {p1(f81['random'])} | |
| 8.2 hidden pairs, stratified MMD, Xenium inputs | {p(g('stratified','block','fraction'))} | {p(g('stratified','random','fraction'))} | {g('stratified','block','mean_corr'):.2f}, {g('stratified','random','mean_corr'):.2f} |
| 8.2 same, oracle rescaling of each dimension with the held-out truth (upper bound, not a score) | {p(g('stratified','block','fraction_rescaled_upper_bound'))} | {p(g('stratified','random','fraction_rescaled_upper_bound'))} | |
| 8.2 hidden pairs, unstratified MMD, Xenium inputs | {p(g('unstratified','block','fraction'))} | {p(g('unstratified','random','fraction'))} | {g('unstratified','block','mean_corr'):.2f}, {g('unstratified','random','mean_corr'):.2f} |
| 8.3 scRNA inputs, scaling with scRNA statistics only (block folds) | {p(A_)} | not run | {r3.corr_A_scRNA_stats.mean():.2f} |
| 8.3 scRNA inputs, Xenium scaling statistics (block folds) | {p(B_)} | not run | {r3.corr_B_xenium_stats.mean():.2f} |

Five repeats (folds) per cell; the standard deviations are in the result CSVs. R2 is pooled over the 11 columns against each cell's own measured composition, so a predictor with the right spread but no per-cell information scores near -100% of the ceiling.

Cost of platform shift, 8.2 to 8.3: {100 * (A_ - g('stratified','block','fraction')):+.0f} points of the ceiling (scRNA statistics only) and {100 * (B_ - g('stratified','block','fraction')):+.0f} points (Xenium scaling statistics).

Distribution distance (STEP6 definition, sd units, composition, SNU21): predicted scRNA compositions against the held-out Xenium compositions, all cells and within matched subtypes. 8.3: {r3.w1_all_cells.mean():.2f} and {r3.w1_within_matched_subtypes.mean():.2f}. The paired encoder in STEP6 had {old.loc['mmd','w1norm_sub_mean']:.2f} and {old.loc['mmd','w1_subnorm_sub_mean']:.2f} with the MMD term and {old.loc['none','w1norm_sub_mean']:.2f} and {old.loc['none','w1_subnorm_sub_mean']:.2f} without it. So the distribution-level match within subtype is about as good as in the paired model, while per-cell prediction is at or below the floor. That is the point of the test: a good distribution match does not carry the per-cell link.

## What each gate decided

- Gate A (stratified model at least 10 points of ceiling above the floor on block holdout): the gain is {100 * gate:+.0f} points, so it failed. Stratification did add something over no stratification (R2 and correlation both higher, 8.2 table), but nowhere near enough.
- 8.4 (conditional flow) was not built, as specified. 8.6 (other patients) was not run, since it needs Gate A and an 8.3 result above the floor.
- 8.5 ran regardless.

## 8.5 Graph and layout (2,000-cell window)

8.5a. Layouts of the true Delaunay-50 graph with the coordinates removed, aligned to the true coordinates (`fig_8_5a_layout.png`):

| layout | mean position error (um) | neighbor hit rate |
|---|---|---|
| true coordinates (reference) | {la.loc['true coordinates','position_error_um']:.0f} | {la.loc['true coordinates','neighbor_hit_rate']:.2f} |
| random layout | {la.loc['random layout','position_error_um']:.0f} | {la.loc['random layout','neighbor_hit_rate']:.2f} |
| Fruchterman-Reingold, true graph (100 iterations) | {la.loc['FR, true Delaunay graph','position_error_um']:.0f} | {la.loc['FR, true Delaunay graph','neighbor_hit_rate']:.2f} |
| Kamada-Kawai (stress on shortest-path distances), true graph | {la.loc['Kamada-Kawai, true Delaunay graph','position_error_um']:.0f} | {la.loc['Kamada-Kawai, true Delaunay graph','neighbor_hit_rate']:.2f} |
| Fruchterman-Reingold, expression kNN graph (k = 6) | {la.loc['FR, expression kNN graph (k=6)','position_error_um']:.0f} | {la.loc['FR, expression kNN graph (k=6)','neighbor_hit_rate']:.2f} |

The window is about 1,190 um on a side. A graph that contains the true adjacency fixes the geometry well under a stress layout (error {la.loc['Kamada-Kawai, true Delaunay graph','position_error_um']:.0f} um), much less so under 100 iterations of Fruchterman-Reingold, and a graph built from expression alone is at the level of a random layout. networkx has Kamada-Kawai but not SMACOF stress majorization, so Kamada-Kawai stands in for it. The neighbor hit rate of the true coordinates is below 1 because a cell's Delaunay neighbors are not always its nearest cells.

8.5b. Generated tissue (`fig_8_5b_generated.png`). Predicted compositions of the window's 458 myeloid cells come from an 8.3 model trained with the window held out of the composition pool; their per-cell R2 is strongly negative, as in 8.3. Affinities combine the Xenium subtype contact probability with the inner product of predicted compositions. Two edge rules and a version without composition are compared against the real window (real mean degree {gb.loc['real window (reference)','mean_degree']:.2f}). Per-cell adjacency is not identifiable from aggregate supervision and is not scored; only statistics are compared.

| generator | mean degree after Delaunay-50 | degree W1 vs real | contact matrix distance to real window | shuffled-label null (mean) | share of null below observed |
|---|---|---|---|---|---|
""" + "\n".join(f"| {n} | {r.mean_degree:.2f} | {r.degree_w1_vs_real:.2f} | {r.contact_frobenius_vs_window:.3f} | {r.shuffled_label_null_mean:.3f} | {r.frac_null_below_observed:.2f} |" for n, r in gb.iterrows() if not n.startswith("real")) + f"""

None of the four generators is closer to the real contact matrix than a random relabeling of its own graph (the share of null values below the observed distance is {gb.drop('real window (reference)').frac_null_below_observed.min():.2f} or higher), the degree distributions are too high ({gb.drop('real window (reference)').mean_degree.min():.1f} to {gb.drop('real window (reference)').mean_degree.max():.1f} against {gb.loc['real window (reference)','mean_degree']:.1f}), and the layouts are degenerate: a global top-pairs rule leaves most cells isolated, which Fruchterman-Reingold spreads on a ring around one dense clump, and a per-cell rule gives a few separated same-subtype clumps. The composition distribution is also off (normalized W1 about 1 sd). This test does not say that tissue cannot be generated from niches; it says this affinity rule, built from subtype contacts and predicted compositions that carry almost no per-cell signal, does not.

## Literature (8.0)

The table is filled from abstracts and search summaries of each paper's own page, with unconfirmed cells marked. Corrections to the list: CSOmap is in Cell Research, scSpace is 2023, scHolography is Fu et al. (Genome Biology 2024), GEARS (May 2026) is arXiv 2605.28200, G2T's authors are not confirmed, SPCC was not found.
Methods that predict a per-cell spatial quantity from expression (CeLEry, scSpace, STALocator, CellContrast, scHolography, ENVI, Nicheformer, LUNA, G2T) train on spatial cells with known positions or neighborhoods, so their supervision is paired.
Methods without spatial training data (CSOmap, D-CE, and in part novoSpaRc, Tangram, CytoSPACE) give a layout or mapping, not a per-cell niche composition that can be scored against a measured one.
The empty cell is the combination: a per-cell niche output, trained with scRNA cells as the only inputs, with spatial data entering only as a distribution of niche compositions.
No noise ceiling is reported in any row that was read, and abstention or uncertainty appears only in CeLEry and CellContrast.
Tumor evaluation appears in several rows (CSOmap, CeLEry, scSpace, STALocator, scHolography), so it is not new.
Most rows were read at abstract level, so "empty" means not seen in what was read.
STEP8 tests that one empty cell and finds it empty for a reason in this data: the distribution-level signal does not identify a per-cell mapping.
It does not show that unpaired supervision cannot work in general.
The paired encoder stays as the upper bound at {p(pe['block'])} and {p(pe['random'])} of the ceiling.

## What is new relative to the table in 8.0

The new element is a direct, per-cell test of unpaired distribution-level supervision for niche composition, scored against a split-half noise ceiling on held-out Xenium, including the cost of moving from Xenium inputs to scRNA inputs. The result is negative: per-cell correlation about 0.1 with Xenium inputs and about 0.01 with scRNA inputs, while distribution distances within subtype match the paired model. The other new items are measured: how well a stress layout recovers geometry from the true graph, and that an expression-only graph does not.

## Open question

Distribution-level supervision alone carries almost no per-cell information here, so should the next experiment be a learning curve over a small paired set (how many Xenium cells with their measured compositions, added to the scRNA-trained model, are needed before it beats the floor and how close it gets to the 83 percent of the paired encoder), or is the per-cell claim dropped and the contribution kept at the distribution level?

## Choices and deviations

- Run locally, not on the VM.
- 8.2 and 8.3 use one MLP (347, 256, 128, 11, softmax), MMD with four RBF bandwidths on the composition vectors, subtypes sampled in proportion to the square root of their size, inputs and target cells disjoint within every step, early stopping on the same loss on held-out cells. Hyperparameters were set on one fold (learning rate 3e-4, up to 4,000 steps) before the five-repeat run and not tuned afterwards.
- 8.3 has two ways to scale the held-out Xenium expression; neither changes the conclusion. Only block folds were run for 8.3, as specified. The scRNA data have no cells for the subtypes Mg_1_2, Mg_4_1 and Mac_prolif in Xenium, and only 34 cells of Mac_5_1_2, which is 86 percent of the Xenium cells.
- 8.5 uses 100 Fruchterman-Reingold iterations on the 2,000-cell graph because the networkx sparse implementation takes about 4 seconds per iteration.
"""
open("../../docs/notes/08_supervision.md", "w").write(md); print(len(md.split()), "words")
