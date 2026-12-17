import json, numpy as np, pandas as pd
B = json.load(open("../../notebook_data/snu21/baselines.json"))["regimes"]; C = json.load(open("../../notebook_data/snu21/ceiling.json"))["composition"]
f81 = pd.read_csv("../08_supervision/results_8_1_floor.csv").groupby("regime").fraction.mean()
h82 = pd.read_csv("../08_supervision/results_8_2_hidden_pairs.csv"); h82 = h82[h82.version == "stratified"].groupby("regime")[["fraction", "mean_corr"]].mean()
j = pd.read_csv("results_9_1_joint.csv"); lc = pd.read_csv("results_9_2_learning_curve.csv"); lc["n_label"] = lc.n.map(lambda v: "all" if v > 20500 else int(v))
p = lambda x: f"{100 * x:.0f}%"; p1 = lambda x: f"{100 * x:.1f}%"
J = lambda v, rg, col: j[(j.variant == v) & (j.regime == rg)][col].mean()
pe = {r: B[r]["encoder"]["summary_composition"]["fraction_mean"] for r in B}
cur = lc[lc.method.isin(["paired", "semi"])]; pc = cur[cur.method == "paired"].groupby("n_label").fraction.mean(); sc = cur[cur.method == "semi"].groupby("n_label").fraction.mean()
ps = cur[cur.method == "paired"].groupby("n_label").fraction.std(); ss = cur[cur.method == "semi"].groupby("n_label").fraction.std()
full = pc["all"]; reach = [n for n in [50, 200, 1000, 5000, 20000, "all"] if pc[n] >= 0.9 * full][0]
sp = cur[cur.method == "semi"].set_index(["n_label", "fold"]).fraction; pp = cur[cur.method == "paired"].set_index(["n_label", "fold"]).fraction
diff = {n: ((sp.loc[n] - pp.loc[n]).mean(), int(((sp.loc[n] - pp.loc[n]) > 0).sum())) for n in [50, 200, 1000, 5000, 20000]}
gate = J("pca", "block", "fraction") - f81["block"]
curve_rows = "\n".join(f"| {n} | {p(pc[n])} (sd {p(ps[n])}) | {(p(sc[n]) + ' (sd ' + p(ss[n]) + ')') if n in sc.index else 'same as paired'} |" for n in [50, 200, 1000, 5000, 20000, "all"])
md = f"""# STEP9: following up Gate A

One loss change per step, SNU21, composition target (11 types), the same block and random folds, the same ceilings (R2 {C['block']['mean']:.3f} block, {C['random']['mean']:.3f} random) and the same baselines as STEP8. Executed notebooks and CSVs are in this folder; the numbers below are copied from the CSVs by `make_report9.py`. Run locally. The notes on why 8.2 failed, with references, are in `NOTES.md`.

## Result in one paragraph

Putting the expression into the matching loss helps a lot: joint matching of (x, c) with hidden pairs raises the per-cell correlation from {h82.loc['block','mean_corr']:.2f} (8.2) to {J('pca','block','mean_corr'):.2f} on block holdout, and the version with x replaced by the subtype one-hot reproduces 8.2 as it should. But the predictions are badly scaled, so the raw R2 is still below the floor ({p(J('pca','block','fraction'))} of the ceiling against a floor of {p1(f81['block'])}), and Gate B failed. The learning curve shows where the signal actually comes from: paired Xenium cells. With n = 5,000 paired cells the paired model reaches {p(pc[5000])} of the ceiling, with all training cells {p(pc['all'])}, and adding the unpaired joint loss on the remaining cells never helps.

## Table (fraction of the split-half composition ceiling)

| model | block | random | mean per-cell correlation (block, random) |
|---|---|---|---|
| noise ceiling | 100% | 100% | |
| paired encoder from STEP7 (upper bound, all training cells) | {p(pe['block'])} | {p(pe['random'])} | |
| 8.1 floor: subtype-mean composition | {p1(f81['block'])} | {p1(f81['random'])} | |
| 8.2 hidden pairs, stratified MMD | {p(h82.loc['block','fraction'])} | {p(h82.loc['random','fraction'])} | {h82.loc['block','mean_corr']:.2f}, {h82.loc['random','mean_corr']:.2f} |
| 9.1 joint matching, x = 50 PCs | {p(J('pca','block','fraction'))} | {p(J('pca','random','fraction'))} | {J('pca','block','mean_corr'):.2f}, {J('pca','random','mean_corr'):.2f} |
| 9.1 same, oracle rescaling of each dimension with the held-out truth (bound, not a score) | {p(J('pca','block','fraction_rescaled_upper_bound'))} | {p(J('pca','random','fraction_rescaled_upper_bound'))} | |
| 9.1 joint matching, x replaced by subtype one-hot (sanity check for 8.2) | {p(J('subtype','block','fraction'))} | {p(J('subtype','random','fraction'))} | {J('subtype','block','mean_corr'):.2f}, {J('subtype','random','mean_corr'):.2f} |
| 9.3 scRNA inputs with feature alignment | not run (Gate B failed) | not run | |

9.2 learning curve (block holdout, mean and s.d. over the five block folds; "all" means all training cells of the fold, about 26,000):

| n paired cells | paired only | paired + joint MMD on the unpaired rest |
|---|---|---|
{curve_rows}
 9.1 scaling: the x block (50 PCs) has a mean squared pairwise distance of {j[(j.variant=='pca')&(j.regime=='block')&(j.repeat==0)].mean_sq_dist_x.iloc[0]:.1f} among training cells and is multiplied by {j[(j.variant=='pca')&(j.regime=='block')&(j.repeat==0)].scale_x.iloc[0]:.3f}; the c block has {j[(j.variant=='pca')&(j.regime=='block')&(j.repeat==0)].mean_sq_dist_c.iloc[0]:.3f} and is multiplied by {j[(j.variant=='pca')&(j.regime=='block')&(j.repeat==0)].scale_c.iloc[0]:.2f}, so each block contributes about 1 to the squared distance; RBF bandwidths are sqrt(2) times 0.25, 0.5, 1 and 2.

## The two gates

- Gate B (joint variant at least 10 points of the ceiling above the floor on block holdout): the gain is {100 * gate:+.0f} points, so it failed. 9.3 was not run, as specified. The oracle bound ({p(J('pca','block','fraction_rescaled_upper_bound'))} on block) says the per-cell signal is there and the scale is what is wrong: a deterministic model cannot reproduce the noise in c given x, so it spreads its predictions and pays for it in squared error.
- 9.2 (run regardless): the paired curve first reaches 90 percent of its full-data value ({p(full)}, so {p(0.9 * full)}) at n = {reach} (of the tested n). The semi-supervised curve is not above the paired one anywhere on average: differences (semi minus paired, mean over folds, folds of five where semi is higher) are {"; ".join(f"n = {n}: {100 * d:+.1f} points ({k} of 5)" for n, (d, k) in diff.items())}. The chosen weight was the lowest value of the grid (1) in every fold and at every n, so a smaller weight would probably be chosen too; the limit of zero weight is the paired model.
- Gate A (STEP8) and Gate B (STEP9) both failed, so no flow (9.4) and no other patients were built.

## What this says about the "no Xenium cells as input" direction

Moving the expression into the loss does carry per-cell information (correlation {J('pca','block','mean_corr'):.2f} against {h82.loc['block','mean_corr']:.2f}), so unpaired joint matching is not ruled out in principle, but with Xenium inputs it still does not beat the floor in squared error, and the scale of the predictions would need a small amount of paired data to fix. With scRNA inputs the matching loss would have to work across a platform shift that already removed all per-cell signal in 8.3 (a cost of about 188 points of the ceiling), and that case (9.3) was not tested because Gate B failed. In these experiments a few thousand paired Xenium cells buy much more ({p(pc[5000])} of the ceiling at n = 5,000, {p(pc[1000])} at n = 1,000) than any unpaired loss tried, and the unpaired joint loss adds nothing on top of them.

## Open question for the TA

Would a small paired calibration set (for example a few hundred Xenium cells used only to fit a scale and offset for each composition type of an otherwise unpaired model) still count as "no Xenium cells as input", given that {p(pc[200])} of the ceiling is already reached by n = 200 paired cells alone?

## Choices and caveats

- A fixed validation set of 1,000 labeled training cells is used for early stopping and the weight choice in both curves (not counted in n), so small-n values are optimistic and the comparison between the two curves is fair.
- Hyperparameters of 9.1 were set once (learning rate 3e-4, batch 512 per side, up to 4,000 steps, early stopping on the same loss on held-out training cells) and not tuned. The weight grid for 9.2 was 1, 10 and 100.
- The paired model here is trained with per-cell MSE on composition only (softmax output); it reaches {p(pc['all'])} with all cells, a little below the STEP7 encoder trained jointly on shift and composition ({p(pe['block'])}).
"""

# ---- additions: 9.1b, 9.1c and the summary section
sb = pd.read_csv("results_9_1b_stochastic.csv"); cc = pd.read_csv("results_9_1c_calibration.csv")
B_ = lambda rg, col: sb[sb.regime == rg][col].mean()
Cc = lambda rg, kind, col: cc[(cc.regime == rg) & (cc.kind == kind)][col].mean()
cal_sd = cc[(cc.regime == "block") & (cc.kind == "calibrated_200_paired")].groupby("repeat").fraction.mean().std()
gain_rec = {rg: (Cc(rg, "calibrated_200_paired", "fraction") - Cc(rg, "uncalibrated", "fraction")) / (Cc(rg, "oracle", "fraction") - Cc(rg, "uncalibrated", "fraction")) for rg in ["block", "random"]}
p200 = pc[200]
section = f"""

## What the unpaired direction can and cannot do

Added after 9.1b and 9.1c (no further experiments). Spearman is the correlation between predicted and measured composition per composition type across held-out cells, averaged over the 11 types; it was computed from 9.1 onward and not for 8.2 or the 9.2 curve (Pearson only there). One figure with the 9.2 curve and the unpaired variants: `fig_9_summary.png`.

![fraction of the composition ceiling against the number of paired cells, with the unpaired variants](../../experiments/09_transfer_lopo/fig_9_summary.png)

| model | uses paired cells? | block | random | Spearman (block, random) | Pearson (block, random) |
|---|---|---|---|---|---|
| 8.2 hidden pairs, stratified MMD | no | {p(h82.loc['block','fraction'])} | {p(h82.loc['random','fraction'])} | not computed | {h82.loc['block','mean_corr']:.2f}, {h82.loc['random','mean_corr']:.2f} |
| 9.1 joint matching, deterministic | no | {p(J('pca','block','fraction'))} | {p(J('pca','random','fraction'))} | {Cc('block','uncalibrated','spearman'):.2f}, {Cc('random','uncalibrated','spearman'):.2f} | {J('pca','block','mean_corr'):.2f}, {J('pca','random','mean_corr'):.2f} |
| 9.1b joint matching, stochastic head (mean of 32 samples) | no | {p(B_('block','fraction'))} | {p(B_('random','fraction'))} | {B_('block','spearman'):.2f}, {B_('random','spearman'):.2f} | {B_('block','pearson'):.2f}, {B_('random','pearson'):.2f} |
| 9.1c 9.1 calibrated with an affine scale per type fitted on **200 paired cells** | 200 cells | {p(Cc('block','calibrated_200_paired','fraction'))} (sd over models {p(cal_sd)}) | {p(Cc('random','calibrated_200_paired','fraction'))} | {Cc('block','calibrated_200_paired','spearman'):.2f}, {Cc('random','calibrated_200_paired','spearman'):.2f} | {Cc('block','calibrated_200_paired','pearson'):.2f}, {Cc('random','calibrated_200_paired','pearson'):.2f} |
| oracle rescaling of 9.1 (fitted on the held-out truth, a bound) | held-out truth | {p(Cc('block','oracle','fraction'))} | {p(Cc('random','oracle','fraction'))} | | |
| 9.1b oracle rescaling of the stochastic mean (a bound) | held-out truth | {p(B_('block','fraction_rescaled_upper_bound'))} | {p(B_('random','fraction_rescaled_upper_bound'))} | | |
| 9.2 paired model with n = 200 paired cells | 200 cells | {p(p200)} | not run | | |
| 9.2 paired model, all training cells | all | {p(pc['all'])} | not run | | |

**Gate C** (9.1b within 10 points of the 44 percent oracle bound on block): the block fraction is {p(B_('block','fraction'))}, so it is {100 * (Cc('block','oracle','fraction') - B_('block','fraction')):.0f} points below the bound and the gate failed. The stochastic head improved the raw fraction over the deterministic model (from {p(J('pca','block','fraction'))} to {p(B_('block','fraction'))} on block, {p(J('pca','random','fraction'))} to {p(B_('random','fraction'))} on random) and its oracle bound is slightly higher ({p(B_('block','fraction_rescaled_upper_bound'))}), but the mean of its samples is still badly scaled. A single sample is worse than the mean ({p(B_('block','single_sample_fraction'))} on block). The sample spread is not a usable uncertainty estimate: the Spearman correlation between a cell's sample standard deviation and its squared error is {B_('block','sd_error_spearman'):.2f} on block and {B_('random','sd_error_spearman'):.2f} on random, so cells with a larger spread are, if anything, predicted better.

**What it can do.** With no paired cell in the loss, joint matching recovers the rank order of compositions across held-out Xenium cells to a Spearman correlation of about {Cc('block','uncalibrated','spearman'):.2f} (block) and {Cc('random','uncalibrated','spearman'):.2f} (random), which 8.2 could not do (Pearson {h82.loc['block','mean_corr']:.2f}). The information is identifiable once x is in the loss; the stochastic head changes it little ({B_('block','spearman'):.2f} and {B_('random','spearman'):.2f}).

**What it cannot do.** It cannot set the scale: all of the unpaired variants stay below the floor in R2, and the gap to the oracle bound is a calibration problem. A calibration with 200 paired cells fixes most of it ({p(Cc('block','calibrated_200_paired','fraction'))} on block and {p(Cc('random','calibrated_200_paired','fraction'))} on random, recovering {100 * gain_rec['block']:.0f} and {100 * gain_rec['random']:.0f} percent of the gap to the oracle bound), but then it is no longer unpaired, and on block holdout it lands at the same level as a paired model trained on 200 cells alone ({p(p200)} in 9.2). The 9.2 number is optimistic because that curve also used 1,000 validation labels, so this comparison does not show that the unpaired stage helps or hurts label efficiency; it shows that it does not obviously help. No paired comparison at 200 cells was run for random holdout.

For the TA question: a 200-cell calibration set is enough to bring an unpaired joint-matching model to about {p(Cc('block','calibrated_200_paired','fraction'))} of the ceiling on block holdout, and the same 200 cells used directly give about as much. Whether that counts as "no Xenium cells as input" is a framing choice; the numbers do not show a benefit of the unpaired stage over using the paired cells directly.
"""

# ---- D1, D2 and the closing paragraph of rung 1
d1 = pd.read_csv("results_d1_sample_spread.csv").groupby("regime")[["sample_sd", "true_sd", "ratio"]].mean()
d2 = pd.read_csv("results_d2_table.csv").set_index("model")
fr = {n: pc[n] for n in [200, 1000]}
n_at_bound = 10 ** (np.log10(200) + (Cc("block", "oracle", "fraction") - fr[200]) / (fr[1000] - fr[200]) * (np.log10(1000) - np.log10(200)))
r2_full = d2.loc["paired, all training cells", "R2"]; r2_un = d2.loc["9.1 joint matching, unpaired", "R2"]; r2_orc = d2.loc["oracle rescaling of 9.1 (bound)", "R2"]
scale_share = (r2_orc - r2_un) / (r2_full - r2_un)
sd_ = {n: diff[n] for n in diff}
closing = f"""

## Diagnostics D1 and D2 (no new model design)

**D1, did the noise input in 9.1b do anything?** The 16-dimensional noise vector was supplied in training and at test time. The per-cell standard deviation across the 32 samples, averaged over held-out cells and the 11 types, is {d1.loc['block','sample_sd']:.3f} on block and {d1.loc['random','sample_sd']:.3f} on random, against a standard deviation of the true compositions across held-out cells of {d1.loc['block','true_sd']:.3f} and {d1.loc['random','true_sd']:.3f}. The ratio is {d1.loc['block','ratio']:.2f} on block and {d1.loc['random','ratio']:.2f} on random, below 0.2, so the stochastic test did not happen: the network almost ignores the noise and behaves like the deterministic model, which is why its numbers are close to 9.1 and its spread is not an uncertainty estimate. (`results_d1_sample_spread.csv`; the sample spread comes from the 9.1b run, the true spread is computed from the data.)

**D2, Spearman for the paired models** (block holdout, mean over five folds; the 9.2 paired runs were re-executed with identical code and seeds because Spearman had not been stored, and all 15 reproduce the 9.2 fractions exactly; `results_d2_table.csv`):

| model | R2 | fraction of ceiling | Spearman | paired cells used |
|---|---|---|---|---|
""" + "\n".join(f"| {m} | {r.R2:.3f} | {p(r['fraction of ceiling'])} | {r.Spearman:.3f} | {r['paired cells used']} |" for m, r in d2.iterrows()) + f"""

Is the unpaired gap mostly scale or mostly ranking? Mostly scale: rescaling alone takes the unpaired model from R2 {r2_un:.3f} to {r2_orc:.3f}, which is {100 * scale_share:.0f} percent of its R2 gap to the paired model trained on all cells ({r2_full:.3f}), and the rest is ranking (Spearman {d2.loc['9.1 joint matching, unpaired','Spearman']:.2f} against {d2.loc['paired, all training cells','Spearman']:.2f}).

## Closing paragraph for rung 1

On this data, unpaired distribution-level supervision is worth roughly {n_at_bound:.0f} paired cells in R2 terms: the paired curve reaches the oracle-rescaled bound of the unpaired model ({p(Cc('block','oracle','fraction'))} of the ceiling) at about n = {n_at_bound:.0f} (log-linear interpolation between n = 200, {p(fr[200])}, and n = 1,000, {p(fr[1000])}), but that bound uses the held-out truth to set the scale; on ranking alone it is worth about 200 cells (Spearman {d2.loc['9.1 joint matching, unpaired','Spearman']:.3f} against {d2.loc['paired n = 200','Spearman']:.3f} for the paired model at n = 200). With 200 paired cells to set the scale, the unpaired model reaches {p(Cc('block','calibrated_200_paired','fraction'))}, the same as 200 paired cells alone ({p(fr[200])}), and adding the unpaired joint loss on all remaining cells to 200 paired cells gives {p(sc[200])} against {p(pc[200])}, a difference of {100 * sd_[200][0]:+.1f} points (semi higher in {sd_[200][1]} of 5 folds). The remaining gap to the full paired model ({p(pc['all'])}) is closed only by adding paired cells: the curve rises to {p(pc[1000])} at 1,000, {p(pc[5000])} at 5,000 and {p(pc['all'])} with all cells, and the unpaired loss did not close any part of it at any n (semi minus paired, in points: {', '.join(f'{100 * sd_[n][0]:+.1f} at {n}' for n in sd_)}).
"""

# ---- rung 2, 2b, 2c
fm = pd.read_csv("results_r2b_vs_mlp_flow.csv"); fm["n"] = fm.n.astype(str); gm = fm.groupby(["regime", "n"]).mean(numeric_only=True)
cm = np.load("../../notebook_data/snu21/xenium_composition.npy"); zs = (cm == 0).mean(0)
ab1 = pd.read_csv("results_r2_abstention.csv"); fl1 = pd.read_csv("results_r2_flags.csv").groupby(["n", "score"]).mean(numeric_only=True)
cv = pd.read_csv("results_r2c_selective.csv"); fl3 = pd.read_csv("results_r2c_flags.csv").groupby(["n", "score"]).mean(numeric_only=True); g3 = pd.read_csv("results_r2c_gate.csv").set_index("n")
S1 = ab1.groupby(["n", "score", "retained"]).selective_r2.mean(); S3 = cv.groupby(["n", "score", "retained"]).selective_r2.mean(); S3sd = cv.groupby(["n", "score", "retained"]).selective_r2.std()
D_, F_, L_ = "density (STEP7 hidden space)", "flow log-likelihood", "DM log-likelihood"
pt = lambda x: f"{100 * x:.0f}%"
cmp_rows = "\n".join(f"| {rg} | {n} | {pt(gm.loc[(rg, n), 'mlp_fraction'])} | {pt(gm.loc[(rg, n), 'flow_fraction'])} | {pt(gm.loc[(rg, n), 'dm_fraction'])} | {gm.loc[(rg, n), 'mlp_spearman']:.3f} | {gm.loc[(rg, n), 'flow_spearman']:.3f} | {gm.loc[(rg, n), 'dm_spearman']:.3f} | {gm.loc[(rg, n), 'mlp_r2']:.3f} | {gm.loc[(rg, n), 'flow_r2']:.3f} | {gm.loc[(rg, n), 'dm_r2']:.3f} |" for rg in ["block", "random"] for n in ["1000", "all"])
nll_rows = "\n".join(f"| {rg} | {n} | {gm.loc[(rg, n), 'flow_nll']:.2f} | {gm.loc[(rg, n), 'gaussian_nll']:.2f} | {gm.loc[(rg, n), 'dm_nll']:.2f} | {gm.loc[(rg, n), 'constant_dm_nll']:.2f} |" for rg in ["block", "random"] for n in ["1000", "all"])
sel_rows = "\n".join(f"| {n} | {sc} | {S3[(n, sc, 0.7)]:.3f} (sd {S3sd[(n, sc, 0.7)]:.3f}) | {S3[(n, sc, 0.9)]:.3f} (sd {S3sd[(n, sc, 0.9)]:.3f}) | {S3[(n, sc, 0.1)]:.3f} | {fl3.loc[(n, sc), 'flag_heldout_xenium']:.3f} | {fl3.loc[(n, sc), 'flag_scrna']:.3f} |" for n in ["all", "1000"] for sc in [D_, F_, L_])
ref_rows = "\n".join(f"| {n} | {S3[(n, 'random', 0.7)]:.3f} | {S3[(n, 'oracle (by true error)', 0.7)]:.3f} | {S3[(n, F_, 1.0)]:.3f} |" for n in ["all", "1000"])
rung2 = f"""

## Rung 2: paired conditional flow, 2b Dirichlet-multinomial head, 2c abstention

Running log; notebooks `step9_r2_flow.ipynb`, `step9_r2b_dm.ipynb`, `step9_r2c_abstention.ipynb`. All three models are trained on paired cells at n = 1000 and n = all, five repeats, block and random holdout, with the same folds, paired draws and the same 1,000-cell labeled validation set as 9.2 (so the n = 1000 numbers share the validation caveat of 9.2). The flow run first crashed after its first fold because of a bug in the density-score code (a missing detach before numpy); it was fixed and rerun from the start, and the numbers below are from the rerun. The neighbor type counts for the DM head were recovered from the stored composition and the myeloid-myeloid edge list (exact for 93 percent of cells, smallest consistent total for the rest; `notebook_data/snu21/README.md`).

**Point prediction** (fraction of the composition ceiling, Spearman, R2; mean over five folds):

| holdout | n | MLP fraction | flow fraction | DM fraction | MLP Spearman | flow Spearman | DM Spearman | MLP R2 | flow R2 | DM R2 |
|---|---|---|---|---|---|---|---|---|---|---|
{cmp_rows}

Held-out NLL (nats per cell, lower is better; the DM NLL is the count likelihood, the flow NLL is a density in ALR space, so compare within a family only):

| holdout | n | flow NLL (ALR) | Gaussian reference (ALR) | DM NLL (counts) | constant-alpha DM reference |
|---|---|---|---|---|---|
{nll_rows}

**Decision: the flow is dropped; this section stays as a negative result.** The flow is worse than the MLP at point prediction at every n and holdout (for example {pt(gm.loc[('block','all'),'flow_fraction'])} against {pt(gm.loc[('block','all'),'mlp_fraction'])} on block with all cells). Note on the flow: ALR with a pseudocount is a poor fit for sparse count compositions. Several composition types are exactly zero in most cells ({', '.join(f'{n_} {100 * z:.0f}%' for n_, z in zip(['OPC', 'astrocyte', 'endothelial', 'fibroblast', 'lymphoid', 'microglia', 'myeloid', 'neoplastic', 'neurons', 'oligodendrocyte', 'pericytes'], zs) if z > 0.9)} of cells have a zero), so their ALR values sit on a near-discrete spike; the flow's NLL is dominated by those dimensions (it moves from about {gm.loc[('block','1000'),'flow_nll']:.0f} at n = 1000 to about {gm.loc[('block','all'),'flow_nll']:.0f} at n = all, a change that reflects spike modeling and not predictive quality), and the posterior mean is a noisy average of samples. The DM head is the matched likelihood for counts.

**2b, DM head.** It is the best point predictor in this table: {pt(gm.loc[('block','1000'),'dm_fraction'])} of the ceiling at n = 1000 on block against {pt(gm.loc[('block','1000'),'mlp_fraction'])} for the MLP and {pt(gm.loc[('block','1000'),'flow_fraction'])} for the flow, and {pt(gm.loc[('block','all'),'dm_fraction'])} with all cells against {pt(gm.loc[('block','all'),'mlp_fraction'])} and {pt(gm.loc[('block','all'),'flow_fraction'])} (random holdout: {pt(gm.loc[('random','1000'),'dm_fraction'])} and {pt(gm.loc[('random','all'),'dm_fraction'])}); its Spearman is also the highest. Its held-out NLL ({gm.loc[('block','all'),'dm_nll']:.2f} on block with all cells) is below the constant-alpha reference ({gm.loc[('block','all'),'constant_dm_nll']:.2f}). At n = 1000 the DM head is worth about {pt(gm.loc[('block','1000'),'dm_fraction'] - gm.loc[('block','1000'),'mlp_fraction'])} of the ceiling more than the MLP, which on the 9.2 curve is roughly the difference between 1,000 and 5,000 MLP cells; the gain comes from using the counts and their totals, not from more pairs. The unpaired standard deviations over block folds are large (fraction sd about 0.16 to 0.19) because the folds differ in difficulty, but the paired-by-fold differences are consistent (2d below).

**2c, abstention three ways** (block holdout; predictor = the paired MLP at the same n for all three scores, so that only the choice of cells differs; selective R2 of the retained cells relative to the global held-out mean; scRNA cells standardized with the Xenium training statistics; the threshold flags 10 percent of the in-distribution validation cells):

| n | score | selective R2 at 70% retained | at 90% retained | at 10% retained | false-alarm rate on held-out Xenium blocks (nominal 0.10) | detection rate on scRNA |
|---|---|---|---|---|---|---|
{sel_rows}

Reference at 70 percent retained (random order, oracle order, all cells):

| n | random | oracle | all cells |
|---|---|---|---|
{ref_rows}

![selective accuracy, three scores](../../experiments/09_transfer_lopo/fig_r2c_selective.png)

**Gate 2 (new wording).** The most selective score at 70 and 90 percent retained is the flow log-likelihood at both n. At n = all it beats the density score at both fractions ({S3[('all', F_, 0.7)]:.3f} against {S3[('all', D_, 0.7)]:.3f} and {S3[('all', F_, 0.9)]:.3f} against {S3[('all', D_, 0.9)]:.3f}), so by the rule it replaces the density score; at n = 1000 it does not beat it at both fractions ({S3[('1000', F_, 0.7)]:.3f} against {S3[('1000', D_, 0.7)]:.3f} and {S3[('1000', F_, 0.9)]:.3f} against {S3[('1000', D_, 0.9)]:.3f}), so the density score stays. The margin at n = all is small, and it needs to be read against the references: the density score is below the all-cell value at 70 percent retained ({S3[('all', D_, 0.7)]:.3f} against {S3[('all', F_, 1.0)]:.3f}), so keeping the most in-distribution cells in hidden space keeps cells that are, on average, predicted worse than the rest, while the flow log-likelihood is only {100 * (S3[('all', F_, 0.7)] - S3[('all', F_, 1.0)]):.1f} points above the all-cell value and about as selective as a random ordering ({S3[('all', 'random', 0.7)]:.3f}). None of the three scores is close to the oracle ordering ({S3[('all', 'oracle (by true error)', 0.7)]:.3f} at 70 percent). The scores differ more at the tail: with 10 percent retained the DM log-likelihood reaches {S3[('all', L_, 0.1)]:.3f}, the flow {S3[('all', F_, 0.1)]:.3f} and the density {S3[('all', D_, 0.1)]:.3f} (n = all).

**What the flag rates say.** On held-out Xenium blocks the density score flags {100 * fl3.loc[('all', D_), 'flag_heldout_xenium']:.0f} percent of cells (n = all) at a threshold set for 10 percent, so it raises false alarms on new tissue blocks; the flow and DM log-likelihoods flag {100 * fl3.loc[('all', F_), 'flag_heldout_xenium']:.0f} and {100 * fl3.loc[('all', L_), 'flag_heldout_xenium']:.0f} percent, close to the nominal 10. On scRNA the density score flags {100 * fl3.loc[('all', D_), 'flag_scrna']:.0f} percent and the DM log-likelihood {100 * fl3.loc[('all', L_), 'flag_scrna']:.0f} percent, so both see the platform shift, while the flow log-likelihood flags only {100 * fl3.loc[('all', F_), 'flag_scrna']:.0f} percent. The DM log-likelihood therefore combines a near-nominal flag rate on held-out Xenium blocks with a high flag rate on scRNA, which neither the density score (too many false alarms on blocks) nor the flow (misses the platform shift) does; it is not the most selective for per-cell error at 70 to 90 percent retained.

**First version of the abstention comparison** (rung 2 as first specified: the flow's posterior mean as the predictor for both the flow log-likelihood and the density score, `fig_r2_selective.png`): at n = all the likelihood is above the density score at 70 and 90 percent retained ({S1[('all', 'likelihood', 0.7)]:.3f} against {S1[('all', 'density', 0.7)]:.3f} and {S1[('all', 'likelihood', 0.9)]:.3f} against {S1[('all', 'density', 0.9)]:.3f}) and the gate passed; at n = 1000 it did not ({S1[('1000', 'likelihood', 0.9)]:.3f} against {S1[('1000', 'density', 0.9)]:.3f} at 90 percent). The pattern is the same as with the MLP predictor.

Not done: rung 3 and rung 4. No unpaired flow was trained (the rung-2 design changed to the paired form).
"""

# ---- 2d, 2e, rung 3
norm_ = lambda t: str(t).strip().lower().replace('granulocytes', 'granulocyte')
sub_x_norm = [norm_(t) for t in pd.read_csv('../../notebook_data/snu21/xenium_meta.csv').subtype]
sg = pd.read_csv("results_r2d_significance.csv"); sgf = sg[sg.metric == "fraction"].set_index(["regime", "n"])
sig_rows = "\n".join(f"| {rg} | {n} | {sgf.loc[(rg, n), 'diffs']} | {100 * sgf.loc[(rg, n), 'mean_diff']:+.1f} | {int(sgf.loc[(rg, n), 'dm_higher_in'])} of 5 | {sgf.loc[(rg, n), 't_stat']:.2f} | {sgf.loc[(rg, n), 't_p']:.3f} | {sgf.loc[(rg, n), 'wilcoxon_p']:.4f} |" for rg in ["block", "random"] for n in ["1000", "all"])
ind = pd.read_csv("results_r3_indist.csv"); ind["n"] = ind.n.astype(str); I3 = ind.groupby(["regime", "n", "lam"]).mean(numeric_only=True)
dd = pd.read_csv("results_r3_distance.csv"); dd["n"] = dd.n.astype(str); Dd = dd.groupby(["n", "lam"]).mean(numeric_only=True)
f3 = pd.read_csv("results_r3_flags.csv"); f3["n"] = f3.n.astype(str); Ff = f3.groupby(["n", "lam"]).mean(numeric_only=True)
sb3 = pd.read_csv("results_r3_subtypes.csv"); sb3["n"] = sb3.n.astype(str); ag3 = sb3.groupby(["n", "lam", "subtype"])[["flagged", "n_cells"]].sum(); ag3["rate"] = ag3.flagged / ag3.n_cells
cf3 = pd.read_csv("results_r3_conformal.csv"); cf3["n"] = cf3.n.astype(str); Cf = cf3.groupby(["n", "lam"]).mean(numeric_only=True)
st6 = pd.read_csv("../../results/step10_scrna_shift_e100_all.csv"); st6 = st6[(st6.patient == "SNU21") & (st6.target == "composition")].groupby("variant")[["w1norm_sub_mean", "w1_subnorm_sub_mean"]].mean()
a_rows = "\n".join(f"| {rg} | {n} | {lam:g} | {pt(I3.loc[(rg, n, lam), 'fraction'])} | {I3.loc[(rg, n, lam), 'spearman']:.3f} | {I3.loc[(rg, n, lam), 'r2']:.3f} | {I3.loc[(rg, n, lam), 'domain_auc']:.2f} |" for rg in ["block", "random"] for n in ["1000", "all"] for lam in [0.0, 1.0, 10.0])
b_rows = "\n".join(f"| {n} | {lam:g} | {Dd.loc[(n, lam), 'w1_all_cells']:.3f} | {Dd.loc[(n, lam), 'w1_within_matched_subtypes']:.3f} |" for n in ["1000", "all"] for lam in [0.0, 1.0, 10.0])
c_rows = "\n".join(f"| {n} | {lam:g} | {Ff.loc[(n, lam), 'flag_heldout_xenium']:.3f} | {Ff.loc[(n, lam), 'flag_scrna']:.3f} |" for n in ["1000", "all"] for lam in [0.0, 1.0, 10.0])
subs = sorted(set(sb3.subtype)); sub_rows3 = "\n".join(f"| {t} | {int(ag3.loc[('all', 0.0, t), 'n_cells'] / 5)} | {'yes' if t in set(sub_x_norm) else 'no'} | {ag3.loc[('all', 0.0, t), 'rate']:.2f} | {ag3.loc[('all', 1.0, t), 'rate']:.2f} | {ag3.loc[('all', 10.0, t), 'rate']:.2f} |" for t in sorted(subs, key=lambda t: -ag3.loc[('all', 1.0, t), 'rate']))
d_rows = "\n".join(f"| {n} | {lam:g} | {Cf.loc[(n, lam), 'coverage_mean_over_types']:.3f} | {Cf.loc[(n, lam), 'coverage_all_types_in_interval']:.3f} | {Cf.loc[(n, lam), 'mean_width']:.3f} |" for n in ["1000", "all"] for lam in [0.0, 1.0, 10.0])
cov_types = cf3[(cf3.n == "all") & (cf3.lam == 1.0)][[f"coverage_{j}" for j in range(11)]].mean().values

TYPES_ = ['OPC', 'astrocyte', 'endothelial', 'fibroblast', 'lymphoid', 'microglia', 'myeloid', 'neoplastic', 'neurons', 'oligodendrocyte', 'pericytes']
cov_t = {t: cov_types[j] for j, t in enumerate(TYPES_)}
trivial_txt = ", ".join(f"{t} (zero in {100 * zs[j]:.0f}%, coverage {cov_t[t]:.2f})" for j, t in enumerate(TYPES_) if zs[j] >= 0.90)
semi_txt = ", ".join(f"{t} {100 * zs[j]:.0f}%" for j, t in enumerate(TYPES_) if 0.85 <= zs[j] < 0.90)
rest_idx = [j for j in range(11) if zs[j] < 0.85]; rest_txt = ", ".join(TYPES_[j] for j in rest_idx); rest_pairs = [(TYPES_[j], cov_t[TYPES_[j]]) for j in rest_idx]
later = f"""

## Decisions

The Dirichlet-multinomial head replaces the MLP as the model; the flow is dropped (its section above stays as a negative result with the pseudocount explanation); abstention is scored as the false-alarm rate on held-out Xenium blocks (target 0.10) and the detection rate on SNU21 scRNA, with the selective R2 shown once (the 2c figure and table above) and explained below by the noise ceiling.

**Why selective R2 is flat.** The composition ceiling is {C['block']['mean']:.2f} on block holdout: more than half of the variance of a cell's composition is neighbor sampling noise that its expression cannot predict. Which cells end up with a large error is therefore mostly the noise draw and not a property of the expression, and a label-free score can pick up only the small predictable part of the error. The oracle ordering, which uses the true error, reaches {S3[('all', 'oracle (by true error)', 0.7)]:.2f} at 70 percent retained against {S3[('all', F_, 1.0)]:.2f} for all cells at n = all; the three scores stay close to the random ordering ({S3[('all', 'random', 0.7)]:.2f}) at 70 and 90 percent retained, and their gains appear only in the tail.

## 2d: significance of the DM gain over the MLP

`step9_r2d_significance.ipynb`, `results_r2d_significance.csv`. Paired-by-fold differences in the fraction of the ceiling (DM minus MLP, same folds and paired draws):

| holdout | n | per-fold differences | mean (points) | DM higher in | paired t | t p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
{sig_rows}

DM is higher in all five folds in every setting, for the fraction (above), R2 and Spearman (CSV). With five folds the exact Wilcoxon test cannot go below p = 0.0625, so it cannot reach 0.05 even when all signs agree; the paired t test is below 0.05 in all four settings. The n = all block gain survives: DM is higher in {int(sgf.loc[('block','all'),'dm_higher_in'])} of 5 folds by {100 * sgf.loc[('block','all'),'mean_diff']:.1f} points on average (paired t p = {sgf.loc[('block','all'),'t_p']:.3f}), a small gain compared with the {100 * sgf.loc[('block','1000'),'mean_diff']:.0f} points at n = 1000. The folds share training cells, so these p-values are optimistic.

## 2e: literature check on count likelihoods for neighbor composition

Details and sources in `experiments/09_transfer_lopo/NOTES.md`. From the papers' own pages, abstracts and secondary summaries (no methods sections read): none of NCEM, Nicheformer, CellCharter, BANKSY or ENVI was seen to model neighbor composition with a multinomial or Dirichlet-multinomial likelihood as a prediction target; NCEM conditions expression on composition (the reverse direction), CellCharter and BANKSY use neighborhood information as clustering features, ENVI uses a covariance representation, and Nicheformer predicts composition but its loss could not be confirmed. The nearest statistics are FICT (a multinomial on neighbor counts given a latent class, in an unsupervised cell-typing model) and TopSpace (Dirichlet priors in a topic model). Reading the Nicheformer methods and the NCEM and ENVI code is needed before claiming the head is new.

## Rung 3: the production model, DM head plus MMD alignment to scRNA

`step9_r3_production.ipynb`. Loss = DM negative log-likelihood + lambda x MMD between hidden features of Xenium and scRNA batches (the STEP6 term; lambda = 0 is the DM head without alignment and reproduces 2b exactly, lambda = 1 is the STEP6 setting, lambda = 10 a sensitivity check). Paired Xenium cells at n = 1000 and n = all, five folds, same splits as 2b. (b) to (d) use block holdout.

**(a) In-distribution cost of alignment** (held-out Xenium, mean over five folds; domain AUC is how well a logistic regression separates held-out Xenium from scRNA in hidden space, 1.0 = fully separable, 0.5 = aligned):

| holdout | n | lambda | fraction of ceiling | Spearman | R2 | domain AUC |
|---|---|---|---|---|---|---|
{a_rows}

Alignment at the STEP6 setting costs {100 * (I3.loc[('block','all',0.0),'fraction'] - I3.loc[('block','all',1.0),'fraction']):.1f} points of the ceiling on block at n = all ({pt(I3.loc[('block','all',0.0),'fraction'])} to {pt(I3.loc[('block','all',1.0),'fraction'])}), and {100 * (I3.loc[('block','1000',0.0),'fraction'] - I3.loc[('block','1000',1.0),'fraction']):+.1f} points at n = 1000 (within noise); lambda = 10 costs {100 * (I3.loc[('block','all',0.0),'fraction'] - I3.loc[('block','all',10.0),'fraction']):.0f} points at n = all. The hidden-space domain AUC falls from about 1.0 to {I3.loc[('block','all',1.0),'domain_auc']:.2f} (block) and {I3.loc[('random','all',1.0),'domain_auc']:.2f} (random), so the alignment is partial.

**(b) Distance of predicted scRNA compositions from the held-out Xenium compositions** (STEP6 definition, sd units, block holdout):

| n | lambda | all cells | within matched subtypes |
|---|---|---|---|
{b_rows}

For reference, the STEP6 paired encoder had {st6.loc['none','w1norm_sub_mean']:.3f} and {st6.loc['none','w1_subnorm_sub_mean']:.3f} without a domain term and {st6.loc['mmd','w1norm_sub_mean']:.3f} and {st6.loc['mmd','w1_subnorm_sub_mean']:.3f} with MMD, and the scRNA-first model of 8.3 had 0.727 and 0.745. With alignment the DM head moves the all-cell distance from {Dd.loc[('all', 0.0), 'w1_all_cells']:.2f} to {Dd.loc[('all', 1.0), 'w1_all_cells']:.2f} and the within-subtype distance from {Dd.loc[('all', 0.0), 'w1_within_matched_subtypes']:.2f} to {Dd.loc[('all', 1.0), 'w1_within_matched_subtypes']:.2f} (n = all), a gap that is still far from zero; no per-cell transfer to scRNA is claimed.

**(c) Abstention with the DM log-likelihood** (threshold flags 10 percent of the 1,000 validation cells; block folds):

| n | lambda | false-alarm rate on held-out Xenium blocks (nominal 0.10) | detection rate on scRNA |
|---|---|---|---|
{c_rows}

The false-alarm rate on held-out blocks is {Ff['flag_heldout_xenium'].min():.3f} to {Ff['flag_heldout_xenium'].max():.3f} in every variant, so the score is calibrated across blocks with or without alignment. The detection rate on scRNA changes completely with alignment: without it the score flags {100 * Ff.loc[('all', 0.0), 'flag_scrna']:.0f} percent of scRNA cells at n = all (the platform shift is visible), with the STEP6 term {100 * Ff.loc[('all', 1.0), 'flag_scrna']:.0f} percent. The alignment hides the platform shift from the abstention score, and the remaining flags concentrate on subtypes without a Xenium counterpart (n = all, summed over folds; fraction of the subtype flagged):

| scRNA subtype | cells | present in Xenium labels | no alignment | lambda = 1 | lambda = 10 |
|---|---|---|---|---|---|
{sub_rows3}

![flag rates by alignment and by scRNA subtype](../../experiments/09_transfer_lopo/fig_r3_flags.png)

Two separate questions, not a trade-off. First, is there a platform shift between Xenium and scRNA? Yes, always: before alignment the hidden-space domain AUC is {I3.loc[('block','all',0.0),'domain_auc']:.2f}, so a score that flags {100 * Ff.loc[('all', 0.0), 'flag_scrna']:.0f} percent of scRNA cells only repeats that fact and is not something the flag needs to answer. The alignment is the response to it. Second, after alignment, which scRNA cells remain untrustworthy? The flag answers that: it detects unseen or rare subtypes (mg_4_1 {100 * ag3.loc[('all', 1.0, 'mg_4_1'), 'rate']:.0f} percent flagged, granulocyte {100 * ag3.loc[('all', 1.0, 'granulocyte'), 'rate']:.0f} percent, mg_1_2 {100 * ag3.loc[('all', 1.0, 'mg_1_2'), 'rate']:.0f} percent; the first and last have no Xenium counterpart, granulocyte has only 80 Xenium cells) and flags 0 to 4 percent of the well-represented shared subtypes (mg_1_1, mg_1_3, mac_5_1_2, mac_5_1_3, mg_prolif, dc, monocyte). What it does not detect is residual distortion within the shared subtypes: those cells are not flagged, yet the within-subtype distance to Xenium is still {Dd.loc[('all', 1.0), 'w1_within_matched_subtypes']:.2f} sd (n = all), and that is what the distance in (b) reports. The flag therefore says which subtypes to leave out, the within-subtype distance says how far the rest are from Xenium, and neither says that a particular unflagged cell is predicted correctly.

**(d) Conformal interval from the DM predictive variance.** Per composition type, the interval is the DM expected fraction plus or minus q times the DM predictive standard deviation (p(1-p)(N0+A)/(N0(1+A)) with N0 = 6), where q is the 90 percent split-conformal quantile of |truth - prediction| / standard deviation on the 1,000 validation cells; coverage is measured on the held-out blocks:

| n | lambda | coverage per type (mean over 11 types, nominal 0.90) | all 11 types inside their intervals | mean interval width |
|---|---|---|---|---|
{d_rows}

Marginal per-type coverage is {Cf.loc[('all', 1.0), 'coverage_mean_over_types']:.3f} on held-out blocks (n = all, lambda = 1), per type from {cov_types.min():.2f} to {cov_types.max():.2f}, essentially unchanged by alignment, so it holds under the block shift. This is per-type marginal coverage: each type's interval covers that type's measured fraction about 90 percent of the time, not a joint statement (all 11 types fall inside their intervals together for only {100 * Cf.loc[('all', 1.0), 'coverage_all_types_in_interval']:.0f} percent of cells). Trivially covered types: {trivial_txt}. For a type that is zero in at least 90 percent of cells a zero lies inside any interval that contains 0, so the coverage of those types (shown above) says little; types that are zero in 85 to 87 percent of cells ({semi_txt}) are largely trivial as well. The informative coverage is that of the remaining types (zero in {100 * zs[[j for j in range(11) if zs[j] < 0.85]].min():.0f} to {100 * zs[[j for j in range(11) if zs[j] < 0.85]].max():.0f} percent of cells: {rest_txt}), where per-type coverage is {', '.join(f'{n_} {c_:.2f}' for n_, c_ in rest_pairs)}. No coverage claim is made for scRNA, where there is no truth.

Rung 4 not started.
"""
md2 = md + section + closing + rung2 + later
open("../../docs/notes/09_transfer_lopo.md", "w").write(md2); print(len(md2.split()), "words")
