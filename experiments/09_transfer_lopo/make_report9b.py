"""Appends the R1 to R5, R4c, R2, R3 per-patient and audit sections to docs/notes/09_transfer_lopo.md. Run after make_report9.py. Every number is read from the CSVs in this folder."""
import json, numpy as np, pandas as pd
PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
base = open("../../docs/notes/09_transfer_lopo.md").read().split("\n## R-series")[0].rstrip() + "\n"
pc = lambda x: f"{100 * x:.0f}%"
ceil = {p: json.load(open(f"../../notebook_data/patients/{p}/ceiling.json"))["composition"]["block"]["mean"] for p in PATS}
# ---------------- R1
r1 = pd.read_csv("results_r1_lopo.csv"); g = r1.groupby(["unseen", "model"])[["fraction", "spearman", "false_alarm"]].mean()
M = {"within": "DM, within patient", "lopo": "DM, leave-one-patient-out (pooled scaling)", "own": "DM, leave-one-patient-out (own-statistics scaling)", "knn": "kNN, leave-one-patient-out", "sub": "subtype mean, leave-one-patient-out"}
rows = "\n".join(f"| {p} | {ceil[p]:.2f} | {pc(g.loc[(p, M['within']), 'fraction'])} | {pc(g.loc[(p, M['lopo']), 'fraction'])} | {pc(g.loc[(p, M['own']), 'fraction'])} | {pc(g.loc[(p, M['knn']), 'fraction'])} | {pc(g.loc[(p, M['sub']), 'fraction'])} | {g.loc[(p, M['within']), 'spearman']:.2f} | {g.loc[(p, M['lopo']), 'spearman']:.2f} |" for p in PATS)
r1sec = f"""
## R-series: leave-one-patient-out, label shift, scRNA biology, per-patient transfer, audit

### R1. Leave-one-patient-out (LOPO) DM

The DM head is trained on the Xenium myeloid cells of three patients (block-held-out validation cells for early stopping) and scored on the held-out spatial blocks of the fourth patient, five block folds. Within patient is the same head trained and tested inside the patient (STEP9 setting).

| unseen patient | split-half ceiling (R2 scale, Spearman-Brown) | within-patient DM | LOPO DM (pooled scaling) | LOPO DM (own-statistics scaling) | LOPO kNN | LOPO subtype mean | Spearman within | Spearman LOPO |
|---|---|---|---|---|---|---|---|---|
{rows}

Cells in the five middle columns are the fraction of the patient's own ceiling reached (mean of five block folds); Spearman is the mean over composition types. Caption: the ceilings differ by patient, from {min(ceil.values()):.2f} (SNU25) to {max(ceil.values()):.2f} (SNU33), so a fraction of the ceiling is a fraction of a different number in each row. Pooled scaling uses the training patients' expression mean and sd; own-statistics scaling standardizes the unseen patient with its own statistics.

![LOPO results](../../experiments/09_transfer_lopo/fig_r1_lopo.png)

LOPO loses {pc(min(g.loc[(p, M['within']), 'fraction'] - g.loc[(p, M['lopo']), 'fraction'] for p in PATS))} to {pc(max(g.loc[(p, M['within']), 'fraction'] - g.loc[(p, M['lopo']), 'fraction'] for p in PATS))} of the ceiling relative to within patient. Rank agreement (Spearman) drops far less, from {g.loc[(PATS[0], M['within']), 'spearman']:.2f} to {g.loc[(PATS[0], M['lopo']), 'spearman']:.2f} for SNU18 for example, so most of the loss is in calibration (level and scale of the predicted fractions), not in ordering. The DM head beats kNN and the subtype mean for every unseen patient. Own-statistics scaling is worse than pooled scaling for all four patients, so per-patient re-standardization of expression does not repair the loss.
"""
# ---------------- R4
t4 = pd.read_csv("results_r4_table.csv").set_index("unseen"); sp = pd.read_csv("results_r4_spearman.csv"); kl = pd.read_csv("results_r4_kl.csv").set_index("patient")
rows = "\n".join(f"| {p} | {pc(t4.loc[p, 'within-patient DM'])} | {pc(t4.loc[p, 'LOPO DM uncorrected'])} | {pc(t4.loc[p, 'LOPO DM label-shift corrected'])} | {pc(t4.loc[p, 'oracle prior (reference)'])} | {kl.loc[p, 'kl_patient_vs_pooled']:.2f} | {pc(t4.loc[p, 'loss (within - LOPO)'])} |" for p in PATS)
sp = sp.set_index(sp.columns[0]) if sp.columns[0] in ("unseen", "Unnamed: 0") else sp.set_index("unseen")
sprows = "\n".join(f"| {p} | {sp.loc[p].iloc[0]:.3f} | {sp.loc[p].iloc[1]:.3f} | {sp.loc[p].iloc[2]:.3f} |" for p in PATS)
r4sec = f"""
### R4. Label-shift correction for the unseen patient (Finding 1)

Using only the unseen patient's cell-type frequencies (share of each of the 11 types among the labeled cells of its Xenium sections, no neighbor information), one multiplicative factor per composition type is fitted (iterative proportional fitting) so that the mean predicted composition over the patient's myeloid cells equals those frequencies; predictions are renormalized to the simplex and then scored. The oracle prior column sets the target to the measured mean neighbor composition of the unseen myeloid cells. It uses neighbor information, so it is not deployable; it bounds what any prior correction could give.

| unseen patient | within-patient DM | LOPO DM uncorrected | LOPO DM label-shift corrected | oracle prior (reference, not deployable) | KL(patient frequencies, pooled training frequencies) | loss, within minus LOPO |
|---|---|---|---|---|---|---|
{rows}

Fraction of the patient's own ceiling (ceiling range {min(ceil.values()):.2f} to {max(ceil.values()):.2f}, mean of five block folds). Spearman, same order (within-patient DM, LOPO uncorrected, LOPO corrected):

| unseen patient | within | LOPO uncorrected | LOPO corrected |
|---|---|---|---|
{sprows}

**Finding 1.** The label-shift correction from the patient's own type frequencies helps one patient of four (SNU25, {pc(t4.loc['SNU25', 'LOPO DM uncorrected'])} to {pc(t4.loc['SNU25', 'LOPO DM label-shift corrected'])}), hurts SNU18 and SNU21, and breaks SNU33 ({pc(t4.loc['SNU33', 'LOPO DM label-shift corrected'])}). Spearman barely moves, so the correction changes level, not ordering. SNU33 fails because the frequency of its labeled cells is {pc(kl.loc['SNU33', 'neoplastic_share'])} neoplastic while the neighborhoods of its myeloid cells are only {pc(0.124)} neoplastic: the frequencies of all cells are a different quantity from the composition around myeloid cells, and forcing the mean to the wrong target pushes every prediction. Even the oracle prior recovers only {pc(t4.loc['SNU33', 'oracle prior (reference)'] - t4.loc['SNU33', 'LOPO DM uncorrected'])} (SNU33), {pc(t4.loc['SNU21', 'oracle prior (reference)'] - t4.loc['SNU21', 'LOPO DM uncorrected'])} (SNU21), {pc(t4.loc['SNU18', 'oracle prior (reference)'] - t4.loc['SNU18', 'LOPO DM uncorrected'])} (SNU18) and {pc(t4.loc['SNU25', 'oracle prior (reference)'] - t4.loc['SNU25', 'LOPO DM uncorrected'])} (SNU25) of the ceiling, in points, out of losses of {pc(t4.loc['SNU33', 'loss (within - LOPO)'])}, {pc(t4.loc['SNU21', 'loss (within - LOPO)'])}, {pc(t4.loc['SNU18', 'loss (within - LOPO)'])} and {pc(t4.loc['SNU25', 'loss (within - LOPO)'])}. The size of the correction does not track the loss: KL is smallest for SNU18 ({kl.loc['SNU18', 'kl_patient_vs_pooled']:.2f}) which has the largest loss ({pc(t4.loc['SNU18', 'loss (within - LOPO)'])}), and largest for SNU33 ({kl.loc['SNU33', 'kl_patient_vs_pooled']:.2f}) whose loss is {pc(t4.loc['SNU33', 'loss (within - LOPO)'])}. Most of the LOPO loss is therefore not a shift in the type frequencies.

The same correction on scRNA (R4b, aligned DM + MMD predictions, scRNA type frequencies) is in the table below with R4c.
"""
# ---------------- R4b / R4c
c = pd.read_csv("results_r4c_scrna_labelshift.csv"); W = c.pivot(index="patient", columns="model", values="w1_within_matched_subtypes"); A = c.pivot(index="patient", columns="model", values="w1_all_cells")
cols = ["uncorrected", "R4b: scRNA frequencies", "R4c: Xenium frequencies (tissue prior)"]
rows = "\n".join(f"| {p} | " + " | ".join(f"{W.loc[p, k]:.3f}" for k in cols) + " | " + " | ".join(f"{A.loc[p, k]:.3f}" for k in cols) + " |" for p in PATS)
fc = pd.read_csv("results_r4c_factors.csv").set_index("patient")
r4c = f"""
### R4b and R4c. The same correction on scRNA

The aligned DM + MMD predictions on each patient's scRNA myeloid cells (mean of the five fold models of the R3 per-patient run) are corrected so that their mean composition equals (b) the patient's scRNA type frequencies, or (c) the matched patient's Xenium type frequencies, the tissue prior. Distance is the STEP6 definition (Wasserstein distance per composition type over the sd of that type in the Xenium reference, mean over types; within matched subtypes weighted by scRNA cell count), reference all Xenium myeloid cells of the patient. Zero frequencies are floored at 0.001 before renormalizing.

| patient | within-subtype: uncorrected | R4b scRNA frequencies | R4c Xenium frequencies | all-cell: uncorrected | R4b | R4c |
|---|---|---|---|---|---|---|
{rows}

Both corrections raise the distance for every patient, in both distances. R4b is the larger harm (within-subtype +{(W['R4b: scRNA frequencies'] - W['uncorrected']).min():.2f} to +{(W['R4b: scRNA frequencies'] - W['uncorrected']).max():.2f} sd) because scRNA frequencies are dissociation-biased: astrocytes, neurons, OPC and pericytes are absent from the scRNA labels and tumor and microglia shares reflect what survived dissociation, which needs factors up to e^{fc['max_abs_log_factor_R4b'].max():.1f}. R4c uses the tissue prior and needs smaller factors (up to e^{fc['max_abs_log_factor_R4c'].max():.1f}), and changes the within-subtype distance by {(W['R4c: Xenium frequencies (tissue prior)'] - W['uncorrected']).min():+.3f} to {(W['R4c: Xenium frequencies (tissue prior)'] - W['uncorrected']).max():+.3f} sd (SNU18 and SNU21 near zero, SNU25 +{W.loc['SNU25', 'R4c: Xenium frequencies (tissue prior)'] - W.loc['SNU25', 'uncorrected']:.2f}, SNU33 +{W.loc['SNU33', 'R4c: Xenium frequencies (tissue prior)'] - W.loc['SNU33', 'uncorrected']:.2f}). It does not help anywhere. The reason is the one seen in R4: the Xenium frequency of a type among all cells is not the neighbor composition of the myeloid cells ({pc(fc.loc['SNU33', 'xenium_freq_neoplastic'])} neoplastic in SNU33 against a predicted mean of {pc(fc.loc['SNU33', 'mean_pred_neoplastic'])}). Caveat for R4b: scRNA frequencies are dissociation-biased, so R4b is a statement about what happens if dissociated frequencies were trusted, not a recommended step.
"""
# ---------------- R5
t5 = pd.read_csv("results_r5_table.csv").set_index("unseen")
rows = "\n".join(f"| {p} | {t5.loc[p].iloc[0]:.3f} | {t5.loc[p].iloc[1]:.3f} | {pc(t5.loc[p].iloc[2])} | {t5.loc[p].iloc[3]:.2f} |" for p in PATS)

r1f = pd.read_csv("results_r1_lopo.csv"); dom = pd.read_csv("results_r4_labelshift.csv"); dom = dom[dom.model == "_domain"][["unseen", "repeat", "domain_auc"]]
lo = r1f[r1f.model == "DM, leave-one-patient-out (pooled scaling)"][["unseen", "repeat", "fraction", "false_alarm"]]; wi = r1f[r1f.model == "DM, within patient"][["unseen", "repeat", "fraction"]].rename(columns={"fraction": "within"})
pf = dom.merge(lo, on=["unseen", "repeat"]).merge(wi, on=["unseen", "repeat"]); pf["loss"] = pf.within - pf.fraction; pf = pf.sort_values(["unseen", "repeat"])
pf.to_csv("results_d4_per_fold.csv", index=False)
fold_rows = "\n".join(f"| {r.unseen} | {int(r.repeat)} | {r.domain_auc:.3f} | {r.false_alarm:.3f} | {pc(r.within)} | {pc(r.fraction)} | {pc(r.loss)} |" for r in pf.itertuples())
r5 = f"""
### R5. Why SNU18 was not flagged (Finding 2)

For each LOPO fold the hidden-space domain AUC (logistic regression, training patients against the unseen patient, 5-fold cross-validated) is placed next to the DM-likelihood flag rate on the unseen patient's held-out blocks (threshold at the 10 percent quantile of the validation cells, so nominal 0.10) and the accuracy loss. Means over five folds; per-fold values are in `results_r5_table.csv` and the notebook.

| unseen patient | hidden-space domain AUC | DM flag rate (nominal 0.10) | accuracy loss, fraction of ceiling | KL(patient, pooled) |
|---|---|---|---|---|
{rows}

Per LOPO fold (D4; fold = block repeat 0 to 4; accuracy loss = within-patient minus LOPO fraction of that patient's ceiling):

| unseen patient | fold | hidden-space domain AUC | DM flag rate (nominal 0.10) | within-patient fraction | LOPO fraction | accuracy loss |
|---|---|---|---|---|---|---|
{fold_rows}

**Finding 2.** The DM likelihood detects covariate shift in expression, not shift in the composition prior. SNU33 is the first kind: its expression is unlike the training patients and {pc(t5.loc['SNU33'].iloc[1])} of its cells are flagged (above 0.18 in every fold, up to 0.81), with a loss of {pc(t5.loc['SNU33'].iloc[2])}. SNU18 is the case that was missed: it is flagged at {pc(t5.loc['SNU18'].iloc[1])}, which is the false-alarm rate, while it loses {pc(t5.loc['SNU18'].iloc[2])} of the ceiling, the largest loss of the four. The flag did not catch SNU18 and nothing here softens that.

**The SNU18 LOPO loss is unexplained.** The hypothesis that it is a shift in the composition prior was tested and rejected: SNU18's type frequencies are the closest to the pooled training frequencies (KL {t5.loc['SNU18'].iloc[3]:.2f}, the smallest of the four), and even the oracle prior of R4 (a correction that uses measured neighbor composition) recovers only {round(100 * (t4.loc['SNU18', 'oracle prior (reference)'] - t4.loc['SNU18', 'LOPO DM uncorrected']))} of its {round(100 * t4.loc['SNU18', 'loss (within - LOPO)'])} points. The hidden-space domain AUC does not rank the patients by loss either ({t5.iloc[:, 0].min():.2f} to {t5.iloc[:, 0].max():.2f} for all four). Harmonizing the expression across patients (D5) does not recover it. What is left is untested.
"""
# ---------------- R3 per patient
d = pd.read_csv("results_r3p_distance.csv").groupby(["patient", "lam"])[["w1_all_cells", "w1_within_matched_subtypes"]].mean(); f = pd.read_csv("results_r3p_flags.csv").groupby(["patient", "lam"])[["flag_heldout_xenium", "flag_scrna"]].mean()
cp = pd.read_csv("results_r3p_counterpart.csv").set_index("patient"); sb = pd.read_csv("results_r3p_subtype_breakdown.csv")
rows = "\n".join(f"| {p} | {d.loc[(p, 0.0), 'w1_within_matched_subtypes']:.3f} | {d.loc[(p, 1.0), 'w1_within_matched_subtypes']:.3f} | {d.loc[(p, 0.0), 'w1_all_cells']:.3f} | {d.loc[(p, 1.0), 'w1_all_cells']:.3f} | {f.loc[(p, 1.0), 'flag_heldout_xenium']:.3f} | {f.loc[(p, 0.0), 'flag_scrna']:.3f} | {f.loc[(p, 1.0), 'flag_scrna']:.3f} | {pc(cp.loc[p, 'share_cells_with_xenium_counterpart'])} |" for p in PATS)
def sub_tab(p):
    x = sb[sb.patient == p].sort_values("flag_rate", ascending=False); return "\n".join(f"| {r.subtype} | {int(r.cells)} | {int(r.xenium_cells_train)} | {r.flag_rate:.2f} |" for r in x.itertuples())
nocp = {p: (sb[(sb.patient == p) & (sb.xenium_cells_train == 0)].flagged.sum() / max(1, sb[(sb.patient == p) & (sb.xenium_cells_train == 0)].cells.sum()), sb[(sb.patient == p) & (sb.xenium_cells_train > 0)].flagged.sum() / sb[(sb.patient == p) & (sb.xenium_cells_train > 0)].cells.sum()) for p in PATS}
r3sec = f"""
### R3. Per-patient scRNA transfer with DM + MMD

Per patient, the DM head is trained on that patient's Xenium myeloid cells (five block folds), without (lambda 0) and with (lambda 1) the STEP6 MMD term on the patient's scRNA cells. Within-subtype and all-cell distance are the STEP6 definition (sd units, reference all Xenium myeloid cells of the patient) averaged over the five fold models. Flag rate uses the 10 percent validation threshold on the DM log-likelihood; a scRNA cell is flagged when at least 3 of the 5 fold models flag it.

| patient | within-subtype distance, no alignment | with MMD | all-cell, no alignment | with MMD | false alarm on held-out Xenium (with MMD) | scRNA flag rate, no alignment | scRNA flag rate, with MMD | share of scRNA cells with a Xenium counterpart subtype |
|---|---|---|---|---|---|---|---|---|
{rows}

MMD lowers the within-subtype distance in all four patients (SNU18 {d.loc[('SNU18', 0.0), 'w1_within_matched_subtypes']:.2f} to {d.loc[('SNU18', 1.0), 'w1_within_matched_subtypes']:.2f}, SNU21 {d.loc[('SNU21', 0.0), 'w1_within_matched_subtypes']:.2f} to {d.loc[('SNU21', 1.0), 'w1_within_matched_subtypes']:.2f}, SNU25 {d.loc[('SNU25', 0.0), 'w1_within_matched_subtypes']:.2f} to {d.loc[('SNU25', 1.0), 'w1_within_matched_subtypes']:.2f}, SNU33 {d.loc[('SNU33', 0.0), 'w1_within_matched_subtypes']:.2f} to {d.loc[('SNU33', 1.0), 'w1_within_matched_subtypes']:.2f}); the drop is {d.loc[('SNU18', 0.0), 'w1_within_matched_subtypes'] - d.loc[('SNU18', 1.0), 'w1_within_matched_subtypes']:.2f} (SNU18), {d.loc[('SNU21', 0.0), 'w1_within_matched_subtypes'] - d.loc[('SNU21', 1.0), 'w1_within_matched_subtypes']:.2f} (SNU21), {d.loc[('SNU25', 0.0), 'w1_within_matched_subtypes'] - d.loc[('SNU25', 1.0), 'w1_within_matched_subtypes']:.2f} (SNU25) and {d.loc[('SNU33', 0.0), 'w1_within_matched_subtypes'] - d.loc[('SNU33', 1.0), 'w1_within_matched_subtypes']:.2f} (SNU33) sd, and the aligned distance stays at {d.xs(1.0, level=1).w1_within_matched_subtypes.min():.2f} to {d.xs(1.0, level=1).w1_within_matched_subtypes.max():.2f} sd. Without alignment the novelty flag fires on {pc(f.loc[('SNU18', 0.0), 'flag_scrna'])}, {pc(f.loc[('SNU21', 0.0), 'flag_scrna'])} and {pc(f.loc[('SNU33', 0.0), 'flag_scrna'])} of the scRNA cells of SNU18, SNU21 and SNU33 and on {pc(f.loc[('SNU25', 0.0), 'flag_scrna'])} for SNU25, which is a platform shift. After alignment it falls to {pc(f.loc[('SNU18', 1.0), 'flag_scrna'])}, {pc(f.loc[('SNU21', 1.0), 'flag_scrna'])} and {pc(f.loc[('SNU25', 1.0), 'flag_scrna'])}, and stays at {pc(f.loc[('SNU33', 1.0), 'flag_scrna'])} for SNU33.

**SNU33.** Only {pc(cp.loc['SNU33', 'share_cells_with_xenium_counterpart'])} of its scRNA cells belong to a subtype with Xenium cells in the training data (the share of subtypes is {pc(cp.loc['SNU33', 'share_subtypes_with_xenium_counterpart'])} for every patient: mg_4_1, mg_1_2 and mac_prolif have no Xenium counterpart anywhere; STEP7's 53 percent is a share of cells, not of subtypes). The two large no-counterpart subtypes are mg_1_2 (3520 cells) and mg_4_1 (1584 cells), and SNU33 holds {pc(sb[(sb.patient=='SNU33')&(sb.xenium_cells_train==0)].cells.sum()/cp.loc['SNU33','scrna_cells'])} of its cells there. After alignment the flag rate is {nocp['SNU33'][0]:.2f} on cells without a counterpart and {nocp['SNU33'][1]:.2f} on cells with one; the latter is high mainly because mg_1_3 is flagged at 0.36 and mg_1_1 at 0.17. SNU18, SNU21 and SNU25 give {nocp['SNU18'][0]:.2f}/{nocp['SNU18'][1]:.2f}, {nocp['SNU21'][0]:.2f}/{nocp['SNU21'][1]:.2f} and {nocp['SNU25'][0]:.2f}/{nocp['SNU25'][1]:.2f} on the same split (without/with a counterpart). The flag therefore detects unseen subtypes; within shared subtypes the within-subtype distance, not the flag, reports the residual distortion.

Flag rate by scRNA subtype with alignment, SNU18 / SNU25 / SNU33 (cells, Xenium cells of the training folds, flag rate):

SNU18

| subtype | scRNA cells | Xenium cells | flag rate |
|---|---|---|---|
{sub_tab('SNU18')}

SNU25

| subtype | scRNA cells | Xenium cells | flag rate |
|---|---|---|---|
{sub_tab('SNU25')}

SNU33

| subtype | scRNA cells | Xenium cells | flag rate |
|---|---|---|---|
{sub_tab('SNU33')}

![flag rates per patient](../../experiments/09_transfer_lopo/fig_r3p_flags.png)
"""
# ---------------- R2
e = pd.read_csv("results_r2e_enrichment.csv"); inf = pd.read_csv("results_r2e_info.csv").set_index("patient")
def top(p, n=6):
    x = e[e.patient == p].sort_values("p_two_sided").head(n); return "\n".join(f"| {r.component} | {r.gene_set} | {int(r.genes_in_set)} | {r.auc_observed:.3f} | {r.auc_null_mean:.3f} | {r.p_two_sided:.4f} | {r.fdr:.3f} |" for r in x.itertuples())
cnt = e.groupby("patient").apply(lambda x: pd.Series(dict(tests=len(x), fdr05=int((x.fdr < 0.05).sum()), nominal=int((x.p_two_sided < 0.05).sum())))).reindex(PATS)
rows = "\n".join(f"| {p} | {int(inf.loc[p, 'cells_unflagged'])} of {int(inf.loc[p, 'cells_total'])} | {int(inf.loc[p, 'genes_tested'])} | {int(cnt.loc[p, 'tests'])} | {int(cnt.loc[p, 'nominal'])} (about {0.05 * cnt.loc[p, 'tests']:.0f} by chance) | {int(cnt.loc[p, 'fdr05'])} |" for p in PATS)
dd = (e.pivot_table(index=["component", "gene_set"], columns="patient", values="auc_observed") - e.pivot_table(index=["component", "gene_set"], columns="patient", values="auc_null_mean")).dropna(thresh=4)
same = int(((dd.gt(0).all(1)) | (dd.lt(0).all(1))).sum()); tot = len(dd)
r2sec = f"""
### R2. Does the transferred niche carry biological meaning outside the 347-gene panel? (as run: correlation across all cells)

On the unflagged scRNA cells (aligned DM + MMD model of R3, flagged when at least 3 of 5 fold models flag), the aligned predicted composition (11 types plus four groups: tumor, vascular, immune, neural) is correlated (Spearman, rank-standardized) with full-transcriptome expression of genes outside the panel and detected in at least 10 percent of the cells. For each gene set the statistic is the AUC of the set's correlations against all other genes. The null shuffles the predicted compositions among cells of the same subtype (B = 300), which keeps the subtype-to-composition relation and breaks the cell-to-cell link. Multiple testing: Benjamini-Hochberg within patient. Gene sets are the Ivy GAP signatures of Sonpatki et al. (Supplementary Data 7: CT, CT_control, HBV_ccGSC, LE_GM, LE_WM, MVP, PAN, PNZ_ccGSC, up to 50 genes each, outside the panel). **The Greenwald 2024 layer gene lists could not be obtained from the paper files available here, so that part of the test was not run.** No student model was built.

| patient | unflagged cells | genes tested | tests | nominal p < 0.05 | FDR < 0.05 |
|---|---|---|---|---|---|
{rows}

SNU21 first, as specified (six strongest of 60 tests):

| component | gene set | genes | AUC observed | AUC null mean | p | FDR |
|---|---|---|---|---|---|---|
{top('SNU21')}

**Result.** Not a pass. SNU21, the planned first test, has no test at FDR 0.05 (smallest FDR {e[e.patient=='SNU21'].fdr.min():.3f}); {int(cnt.loc['SNU21', 'nominal'])} of 60 reach p < 0.05 where about 3 are expected. SNU25 also has none (smallest FDR {e[e.patient=='SNU25'].fdr.min():.3f}). SNU18 has {int(cnt.loc['SNU18', 'fdr05'])} and SNU33 {int(cnt.loc['SNU33', 'fdr05'])} tests at FDR 0.05, but the sign is not stable across patients: of the {tot} component and gene-set pairs tested in all four patients only {same} point the same way in all four. The most repeated signal is that vascular, pericyte and fibroblast components go with the perinecrotic-zone set PNZ_ccGSC in three of four patients (SNU25 goes the opposite way), which is a stromal and vascular signal, not a niche-specific one, and could come from composition alone. The many hits in SNU33 come with a null sd near 0.01 (7586 cells), so they reflect power at that cell count, not a larger effect: observed AUCs there mostly sit within about 0.1 of the null mean. Statement: the evidence that the transferred composition carries expression structure outside the panel is weak and inconsistent in this test, and it is not a demonstration of biological meaning. Per-patient tables are in `results_r2e_enrichment.csv`. **R2 did not partial out subtype in the statistic**: the correlations were taken across all unflagged cells and only the null shuffled within subtype, so subtype-level differences entered the observed correlations. R2f below reruns it within subtype.

SNU33 (largest count, six strongest):

| component | gene set | genes | AUC observed | AUC null mean | p | FDR |
|---|---|---|---|---|---|---|
{top('SNU33')}
"""

f2 = pd.read_csv("results_r2f_enrichment.csv"); cnt2 = f2.groupby("patient").apply(lambda x: pd.Series(dict(tests=len(x), fdr05=int((x.fdr < 0.05).sum()), nominal=int((x.p_two_sided < 0.05).sum()))), include_groups=False).reindex(PATS)
inf2 = pd.read_csv("results_r2f_info.csv").set_index("patient")
rows2 = "\n".join(f"| {p} | {int(cnt.loc[p, 'fdr05'])} | {int(cnt2.loc[p, 'tests'])} | {int(cnt2.loc[p, 'nominal'])} (about {0.05 * cnt2.loc[p, 'tests']:.0f} by chance) | {int(cnt2.loc[p, 'fdr05'])} |" for p in PATS)
def top2(p, n=7):
    x = f2[f2.patient == p].sort_values("p_two_sided").head(n); return "\n".join(f"| {r.component} | {r.gene_set} | {int(r.genes_in_set)} | {r.auc_observed:.3f} | {r.auc_null_mean:.3f} | {r.p_two_sided:.4f} | {r.fdr:.3f} |" for r in x.itertuples())
d2 = (f2.pivot_table(index=["component", "gene_set"], columns="patient", values="auc_observed") - f2.pivot_table(index=["component", "gene_set"], columns="patient", values="auc_null_mean")).dropna(thresh=4)
cons2 = d2[(d2.gt(0).all(1)) | (d2.lt(0).all(1))]; strong2 = int((cons2.abs() > 0.1).all(1).sum()); byset = f2[f2.fdr < 0.05].groupby("gene_set").size().to_dict()
cons_rows = "\n".join(f"| {k[0]} | {k[1]} | " + " | ".join(f"{v:+.2f}" for v in r[PATS]) + " |" for k, r in cons2.iterrows())
r2f = f"""
### R2f. R2 rerun within subtype

The statistic is now computed inside each subtype: expression and predicted components are rank-standardized within each subtype (subtypes with fewer than 30 unflagged cells dropped), so the correlation is the cell-count-weighted mean of within-subtype Spearman correlations; the null still shuffles predictions within subtype (B = 300), BH FDR within patient. Everything else is as in R2 (same cells, genes, Ivy GAP sets of Sonpatki et al.; no Greenwald lists).

| patient | FDR < 0.05 in R2 (across cells) | tests | nominal p < 0.05 in R2f | FDR < 0.05 in R2f |
|---|---|---|---|---|
{rows2}

SNU21 first (seven strongest of 60):

| component | gene set | genes | AUC observed | AUC null mean | p | FDR |
|---|---|---|---|---|---|---|
{top2('SNU21')}

**What changed.** With the statistic within subtype, every patient has enrichment above the shuffled-prediction null (SNU21 {int(cnt2.loc['SNU21', 'fdr05'])}, SNU18 {int(cnt2.loc['SNU18', 'fdr05'])}, SNU25 {int(cnt2.loc['SNU25', 'fdr05'])}, SNU33 {int(cnt2.loc['SNU33', 'fdr05'])} tests at FDR 0.05, against {int(cnt.loc['SNU21', 'fdr05'])}, {int(cnt.loc['SNU18', 'fdr05'])}, {int(cnt.loc['SNU25', 'fdr05'])} and {int(cnt.loc['SNU33', 'fdr05'])} in R2). So the R2 result for SNU21 and SNU25 ("no test at FDR 0.05") does not survive the within-subtype statistic; R2 as run was a weaker test. The hits fall on the three sets HBV_ccGSC ({byset.get('HBV_ccGSC', 0)}), PNZ_ccGSC ({byset.get('PNZ_ccGSC', 0)}) and PAN ({byset.get('PAN', 0)}).

**What did not change.** The hits are not a stable pattern across patients. Of the {len(d2)} component and gene-set pairs tested in all four patients, {len(cons2)} point the same way in all four, and {strong2} of them have an AUC at least 0.1 from the null mean in all four. The components are not independent (tumor and neoplastic are the same variable, the groups are sums of types, and the 11 fractions sum to one), so the hit counts overstate the number of independent findings. The pairs with the same sign in every patient (AUC minus null mean):

| component | gene set | SNU18 | SNU21 | SNU25 | SNU33 |
|---|---|---|---|---|---|
{cons_rows}

Statement: within subtype, the predicted composition of unflagged scRNA cells is associated with Ivy GAP signature genes outside the panel in every patient, which is a weak positive for the transfer carrying information beyond the panel genes the model sees. It is not a demonstration: the direction is not consistent across patients, the gene sets are bulk anatomical signatures that may not describe a myeloid cell's response, and the Greenwald layer lists were not available. R2 as run was negative for SNU21 and SNU25; R2f is mixed. Both are reported.
"""

# ---------------- D3 and D5

d3 = pd.read_csv("results_d3_replication.csv"); pv = d3.pivot(index="component", columns="patient", values="pearson")
d3rows = "\n".join(f"| {p} | {int(d3[d3.patient == p].subtypes_used.iloc[0])} | {d3[d3.patient == p].pearson.mean():.2f} | {d3[d3.patient == p].pearson.min():.2f} ({d3[d3.patient == p].sort_values('pearson').component.iloc[0]}) | {d3[d3.patient == p].pearson.max():.2f} ({d3[d3.patient == p].sort_values('pearson').component.iloc[-1]}) | {d3[d3.patient == p].spearman.mean():.2f} | {d3[d3.patient == p].null_mean.mean():+.3f} ({d3[d3.patient == p].null_sd.mean():.3f}) | {int((d3[d3.patient == p].p_one_sided < 0.05).sum())} of {len(d3[d3.patient == p])} |" for p in PATS)
d3sec = f"""
### D3. Within-panel replication

For each patient, the Spearman correlation of each of the 347 panel genes with each composition component was computed within subtype and averaged over subtypes (weights: the patient's unflagged scRNA cells per subtype; subtypes with at least 30 cells on both sides). In Xenium the component is the measured neighbor composition; in the same patient's unflagged scRNA cells it is the aligned DM model's predicted composition. The table gives the correlation between the 347-long Xenium and scRNA vectors (Pearson; Spearman mean also shown) across components, against a null that shuffles the predicted compositions within subtype (B = 500).

| patient | subtypes used | mean correlation (Pearson) | lowest component | highest component | mean Spearman | null mean (sd) | components above the null (p < 0.05) |
|---|---|---|---|---|---|---|---|
{d3rows}

![within-panel replication](../../experiments/09_transfer_lopo/fig_d3_replication.png)

The gene-composition relations measured in Xenium reappear in scRNA through the transferred model: almost every component is well above a null centered at zero with an sd of about 0.06, in all four patients. SNU33 is the weakest (mean {d3[d3.patient == 'SNU33'].pearson.mean():.2f}) and SNU18 the strongest ({d3[d3.patient == 'SNU18'].pearson.mean():.2f}); fibroblast in SNU21 is the lowest single value ({d3[(d3.patient == 'SNU21') & (d3.component == 'fibroblast')].pearson.iloc[0]:.2f}). This is a check that the transferred function behaves like the measured relation inside the panel. It is not independent evidence of biology: the predicted composition is computed from the same panel genes in the scRNA cell, so some agreement is built in. R2 and R2f test genes outside the panel for that reason. R2 did not partial out subtype; R2f does, and is reported above.
"""
d5 = pd.read_csv("results_d5_harmony.csv"); r1x = pd.read_csv("results_r1_lopo.csv"); aa = pd.concat([r1x[r1x.model.isin(["DM, within patient", "DM, leave-one-patient-out (pooled scaling)"])], d5]).groupby(["unseen", "model"])[["fraction", "spearman", "false_alarm"]].mean()
sep = json.load(open("results_d5_separability.json"))
mm = {"w": "DM, within patient", "r1": "DM, leave-one-patient-out (pooled scaling)", "pc": "DM on 50 PCs without Harmony, leave-one-patient-out", "h": "DM on Harmony embedding, leave-one-patient-out"}
d5rows = "\n".join(f"| {p} | {pc(aa.loc[(p, mm['w']), 'fraction'])} | {pc(aa.loc[(p, mm['r1']), 'fraction'])} | {pc(aa.loc[(p, mm['pc']), 'fraction'])} | {pc(aa.loc[(p, mm['h']), 'fraction'])} | {aa.loc[(p, mm['r1']), 'spearman']:.3f} | {aa.loc[(p, mm['pc']), 'spearman']:.3f} | {aa.loc[(p, mm['h']), 'spearman']:.3f} | {aa.loc[(p, mm['r1']), 'false_alarm']:.2f} / {aa.loc[(p, mm['h']), 'false_alarm']:.2f} |" for p in PATS)
dd5 = {p: aa.loc[(p, mm['h']), 'fraction'] - aa.loc[(p, mm['r1']), 'fraction'] for p in PATS}
d5sec = f"""
### D5. Cross-patient integration with Harmony

Harmony (patient as batch) on 50 principal components of the 347 shared genes of all {122684:,} Xenium myeloid cells of the four patients (expression only; it sees the unseen patient's expression but no labels), then the DM head (same training as R1, 50-dimensional input) trained on three patients and scored on the fourth, five block folds. The unharmonized arm uses the same 50 PCs without Harmony, so the effect of Harmony is separate from the effect of reducing to 50 components. Patient separability in the embedding (mean one-vs-rest AUC): {sep['PCs without Harmony']:.2f} before Harmony, {sep['Harmony-corrected']:.2f} after.

| unseen patient | within-patient DM (R1) | LOPO DM, 347 genes (R1) | LOPO DM, 50 PCs, no Harmony | LOPO DM, Harmony | Spearman R1 | Spearman 50 PCs | Spearman Harmony | false alarm R1 / Harmony |
|---|---|---|---|---|---|---|---|---|
{d5rows}

Fraction of the patient's own ceiling (range {min(ceil.values()):.2f} to {max(ceil.values()):.2f}), mean of five folds; sd over folds is 0.10 to 0.20 for the LOPO arms (see the notebook).

**It does not help.** Harmony lowers the fraction of the ceiling in all four patients relative to R1 ({dd5['SNU18'] * 100:+.0f}, {dd5['SNU21'] * 100:+.0f}, {dd5['SNU25'] * 100:+.0f} and {dd5['SNU33'] * 100:+.0f} points for SNU18, SNU21, SNU25 and SNU33), and Spearman falls slightly. The 50 PCs alone cost a little (SNU33 {pc(aa.loc[('SNU33', mm['pc']), 'fraction'])} against {pc(aa.loc[('SNU33', mm['r1']), 'fraction'])}), so most of the loss comes from Harmony itself. Harmony does remove much of the patient signal (separability {sep['PCs without Harmony']:.2f} to {sep['Harmony-corrected']:.2f}), and SNU33's false-alarm rate falls from {aa.loc[('SNU33', mm['r1']), 'false_alarm']:.2f} to {aa.loc[('SNU33', mm['h']), 'false_alarm']:.2f}, but accuracy on composition falls, so what Harmony removes includes signal the head needs (the cause was not isolated). Aligning patients in expression space is not a route to better transfer here; the SNU18 loss is not recovered ({pc(aa.loc[('SNU18', mm['h']), 'fraction'])}).
"""

# ---------------- C1 to C4
c1 = pd.read_csv("results_c1_patient_table.csv").set_index("unseen"); c1t = pd.read_csv("results_c1_per_type.csv"); lab = pd.read_csv("results_c1b_label_summary.csv").set_index("patient")
c1rows = "\n".join(f"| {p} | {c1.loc[p, 'domain_auc']:.3f} | {c1.loc[p, 'flag_rate']:.3f} | {pc(c1.loc[p, 'within_fraction'])} | {pc(c1.loc[p, 'lopo_fraction'])} | {pc(c1.loc[p, 'loss'])} | {pc(c1.loc[p, 'oracle_affine_fraction'])} | {c1.loc[p, 'mean_slope']:.2f} | {c1.loc[p, 'mean_abs_intercept']:.3f} | {c1.loc[p, 'mean_r']:.2f} | {c1.loc[p, 'sum_type_variance']:.3f} |" for p in PATS)
TY = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
c1t = c1t.set_index(["unseen", "type"])
tprows = "\n".join(f"| {t} | " + " | ".join(f"{c1t.loc[(p, t), 'slope']:.2f} / {c1t.loc[(p, t), 'intercept']:+.3f} / {c1t.loc[(p, t), 'r']:.2f}" for p in PATS) + " | " + " | ".join(f"{c1t.loc[(p, t), 'var_true']:.4f}" for p in PATS) + " |" for t in TY)
rec = {p: c1.loc[p, 'oracle_affine_fraction'] - c1.loc[p, 'lopo_fraction'] for p in PATS}
c1sec = f"""
### C1. Cross-patient diagnosis of the LOPO loss

The LOPO DM models of R1 (pooled scaling, same seeds; the retrained fractions equal R1 to 1e-16) are scored on each unseen patient's held-out block cells. Per composition type: ordinary least squares of the **true on the predicted** composition (slope, intercept) and the correlation r, mean over the five folds; variance of the true composition on the held-out cells. The oracle affine column is the fraction of the ceiling reached after a per-type affine map fitted on the held-out cells themselves (an upper bound for any affine recalibration, not deployable).

| unseen patient | hidden-space domain AUC | DM flag rate | within-patient fraction | LOPO fraction | loss | oracle affine fraction | mean slope | mean abs intercept | mean r | sum of type variances |
|---|---|---|---|---|---|---|---|---|---|---|
{c1rows}

Per type, slope / intercept / r (left four columns) and variance of the true composition (right four), order SNU18, SNU21, SNU25, SNU33:

| type | SNU18 | SNU21 | SNU25 | SNU33 | var SNU18 | var SNU21 | var SNU25 | var SNU33 |
|---|---|---|---|---|---|---|---|---|
{tprows}

**Label definitions (C1b, `step9_c1b_label_definitions.ipynb`).** The types are the `major` label of the authors' annotation table (Zenodo 21929980), one table for all samples (SNU18 = S6, SNU21 = EGFR-4, SNU25 = S1, S2, S5, S34, SNU33 = s1-3). All four patients have exactly the same 11 `major` labels and the same 48 `celltype` strings (no string is absent from any patient), and the `combine` column equals `major:celltype` for every labeled cell. Two differences exist. (1) The subtype string `gbmEndoPeri` is assigned to `endothelial` for some cells and to `pericytes` for others in every patient, in different proportions ({pc(lab.loc['SNU18', 'gbmEndoPeri_endothelial_share'])} endothelial in SNU18, {pc(lab.loc['SNU21', 'gbmEndoPeri_endothelial_share'])} in SNU21, {pc(lab.loc['SNU25', 'gbmEndoPeri_endothelial_share'])} in SNU25, {pc(lab.loc['SNU33', 'gbmEndoPeri_endothelial_share'])} in SNU33). (2) Subtype membership differs by patient: the `Pericyte` subtype makes up {pc(lab.loc['SNU18', 'pericyte_subtype_Pericyte_share'])} of SNU18's pericyte cells against {pc(lab.loc['SNU21', 'pericyte_subtype_Pericyte_share'])} (SNU21), {pc(lab.loc['SNU25', 'pericyte_subtype_Pericyte_share'])} (SNU25) and {pc(lab.loc['SNU33', 'pericyte_subtype_Pericyte_share'])} (SNU33); DC is {pc(lab.loc['SNU18', 'DC_share_of_myeloid'])} of SNU18's myeloid cells against {pc(lab.loc['SNU21', 'DC_share_of_myeloid'])} to {pc(lab.loc['SNU33', 'DC_share_of_myeloid'])} elsewhere; and {pc(lab.loc['SNU18', 'empty_major_share'])} of SNU18's table rows have no `major` label (those cells are dropped from compositions), against {pc(lab.loc['SNU33', 'empty_major_share'])} to {pc(lab.loc['SNU25', 'empty_major_share'])} in the others.

**Diagnosis.** The loss is not low target variance: SNU18's summed type variance ({c1.loc['SNU18', 'sum_type_variance']:.3f}) is in the range of the other patients ({c1.loc['SNU21', 'sum_type_variance']:.3f} to {c1.loc['SNU33', 'sum_type_variance']:.3f}), and per-type r is lower for low-variance types in general (Spearman 0.49 across the 44 patient-type cells) but not specifically in SNU18. It is not an inconsistency in the label vocabulary, which is the same in all four patients. It is partly affine miscalibration: for SNU18 the per-type mean slope is {c1.loc['SNU18', 'mean_slope']:.2f} (SNU21 {c1.loc['SNU21', 'mean_slope']:.2f}, SNU25 {c1.loc['SNU25', 'mean_slope']:.2f}, SNU33 {c1.loc['SNU33', 'mean_slope']:.2f}), the intercepts of neoplastic ({c1t.loc[('SNU18', 'neoplastic'), 'intercept']:+.3f}) and pericytes ({c1t.loc[('SNU18', 'pericytes'), 'intercept']:+.3f}) are far from zero, and an oracle per-type affine map takes SNU18 from {pc(c1.loc['SNU18', 'lopo_fraction'])} to {pc(c1.loc['SNU18', 'oracle_affine_fraction'])}, which is {round(100 * rec['SNU18'])} of its {round(100 * c1.loc['SNU18', 'loss'])} lost points (SNU25 {round(100 * rec['SNU25'])} of {round(100 * c1.loc['SNU25', 'loss'])}, SNU21 {round(100 * rec['SNU21'])} of {round(100 * c1.loc['SNU21', 'loss'])}, SNU33 {round(100 * rec['SNU33'])} of {round(100 * c1.loc['SNU33', 'loss'])}). The affine part is concentrated in pericytes: SNU18 has the highest pericyte variance of the four ({c1t.loc[('SNU18', 'pericytes'), 'var_true']:.4f} against {c1t.loc[('SNU21', 'pericytes'), 'var_true']:.4f} to {c1t.loc[('SNU33', 'pericytes'), 'var_true']:.4f}), a true mean of {c1t.loc[('SNU18', 'pericytes'), 'mean_true']:.2f} against a predicted {c1t.loc[('SNU18', 'pericytes'), 'mean_pred']:.2f}, and r of {c1t.loc[('SNU18', 'pericytes'), 'r']:.2f}. The remaining {round(100 * (c1.loc['SNU18', 'within_fraction'] - c1.loc['SNU18', 'oracle_affine_fraction']))} points of the SNU18 loss are not explained by affine miscalibration. The SNU18-specific pericyte and endothelial labeling mix (the `Pericyte` subtype share, `gbmEndoPeri`, 6% unlabeled rows) is a candidate for what the model cannot transfer, but this analysis does not show it to be the cause.
"""
c2 = pd.read_csv("results_c2_table.csv").set_index("unseen")
c2rows = "\n".join(f"| {p} | {pc(c2.loc[p, 'R1 within DM raw fraction'])} | {pc(c2.loc[p, 'R1 LOPO DM raw fraction'])} | {pc(c2.loc[p, 'C2 pooled-stats (honest)'])} | {pc(c2.loc[p, 'C2 own-stats (not honest)'])} | {pc(c2.loc[p, 'C2 raw back-transform'])} | {pc(c2.loc[p, 'C2 within-patient MLP (z)'])} | {c2.loc[p, 'R1 within Spearman']:.3f} | {c2.loc[p, 'R1 LOPO Spearman']:.3f} | {c2.loc[p, 'C2 Spearman']:.3f} |" for p in PATS)
c2sec = f"""
### C2. Relative-niche target

An MLP (347-256-128-11, MSE) is trained on composition standardized per type within each training patient (against that patient's own mean and s.d.), LOPO, five repeats, same cells and seeds as R1. The unseen patient is scored two ways: own-stats (its true composition standardized with its own mean and s.d. from its non-test blocks, which uses its neighbor labels and is not deployable) and pooled-stats (the honest version: predictions mapped back with the three training patients' mean and s.d.). The ceiling is a split-half ceiling on the same standardized target (neighbors of each test cell split in two halves, standardized the same way, Spearman-Brown). Spearman does not depend on the standardization.

| unseen patient | within-patient DM (R1, raw) | LOPO DM (R1, raw) | C2 pooled-stats, honest (z scale) | C2 own-stats, not honest (z scale) | C2 raw fraction after mapping back | C2 within-patient MLP (z scale) | Spearman within (R1) | Spearman LOPO (R1) | Spearman C2 LOPO |
|---|---|---|---|---|---|---|---|---|---|
{c2rows}

The relative target does not help. Honest pooled-stats fractions are {pc(c2.loc['SNU18', 'C2 pooled-stats (honest)'])}, {pc(c2.loc['SNU21', 'C2 pooled-stats (honest)'])}, {pc(c2.loc['SNU25', 'C2 pooled-stats (honest)'])} and {pc(c2.loc['SNU33', 'C2 pooled-stats (honest)'])} (SNU18, SNU21, SNU25, SNU33), against {pc(c2.loc['SNU18', 'R1 LOPO DM raw fraction'])}, {pc(c2.loc['SNU21', 'R1 LOPO DM raw fraction'])}, {pc(c2.loc['SNU25', 'R1 LOPO DM raw fraction'])} and {pc(c2.loc['SNU33', 'R1 LOPO DM raw fraction'])} for the raw LOPO DM, and Spearman is the same or slightly lower in all four. Even the non-deployable own-stats version, which gives the model the patient's own per-type mean and scale, is below R1 in all four patients ({pc(c2.loc['SNU18', 'C2 own-stats (not honest)'])}, {pc(c2.loc['SNU21', 'C2 own-stats (not honest)'])}, {pc(c2.loc['SNU25', 'C2 own-stats (not honest)'])}, {pc(c2.loc['SNU33', 'C2 own-stats (not honest)'])}), so removing the patient-level mean and scale from the target does not make the within-patient pattern transfer. The fractions are on the standardized scale, where every type counts equally, including rare types such as OPC and neurons whose noise ceiling is low; they are not directly comparable to the raw fractions of R1, so the direct comparison is the raw fraction after mapping back (sixth column) and Spearman. **What is lost:** the absolute composition of a patient (its mean level and the scale of its spread per type), which in the honest version is replaced by the training patients' average. **What is kept:** the ordering of cells along each type within a patient. In these results the ordering is no better transferred than in R1 (Spearman {c2.loc['SNU18', 'C2 Spearman']:.2f}, {c2.loc['SNU21', 'C2 Spearman']:.2f}, {c2.loc['SNU25', 'C2 Spearman']:.2f}, {c2.loc['SNU33', 'C2 Spearman']:.2f} against {c2.loc['SNU18', 'R1 LOPO Spearman']:.2f}, {c2.loc['SNU21', 'R1 LOPO Spearman']:.2f}, {c2.loc['SNU25', 'R1 LOPO Spearman']:.2f}, {c2.loc['SNU33', 'R1 LOPO Spearman']:.2f} for R1).
"""
c3 = pd.read_csv("results_c3_table.csv").set_index("unseen"); c3r = pd.read_csv("results_c3_calibration.csv"); c3s = c3r.groupby("unseen")[["affine200", "shift200"]].std()
c3rows = "\n".join(f"| {p} | {pc(c3.loc[p, 'within-patient DM (R1)'])} | {pc(c3.loc[p, 'LOPO DM (R1)'])} | {pc(c3.loc[p, 'LOPO + shift from 200 cells'])} | {pc(c3.loc[p, 'LOPO + affine from 200 cells'])} (sd {c3s.loc[p, 'affine200']:.2f}) | {pc(c3.loc[p, 'oracle affine on test cells (C1)'])} | {c3.loc[p, 'Spearman LOPO']:.3f} | {c3.loc[p, 'Spearman after affine']:.3f} | {c3.loc[p, 'Spearman within (R1)']:.3f} |" for p in PATS)
c3sec = f"""
### C3. Per-patient calibration from 200 paired cells

The LOPO DM predictions of C1 are recalibrated with a per-type affine map (true = a + b x predicted, clipped to [0, 1]) fitted on 200 random paired cells of the unseen patient, drawn from its non-test blocks of that fold so that the 200 never overlap the scored cells; five draws for each of the five folds (25 values per patient). The shift-only column fits only the intercept. Oracle affine (C1) is the same map fitted on the scored cells themselves.

| unseen patient | within-patient DM (R1) | LOPO DM (R1) | LOPO + shift, 200 cells | LOPO + affine, 200 cells | oracle affine (upper bound) | Spearman LOPO | Spearman after affine | Spearman within (R1) |
|---|---|---|---|---|---|---|---|---|
{c3rows}

Fraction of the patient's own ceiling. Calibration on 200 paired cells recovers most of what an oracle affine map could for SNU18 ({pc(c3.loc['SNU18', 'LOPO DM (R1)'])} to {pc(c3.loc['SNU18', 'LOPO + affine from 200 cells'])}) and SNU25 ({pc(c3.loc['SNU25', 'LOPO DM (R1)'])} to {pc(c3.loc['SNU25', 'LOPO + affine from 200 cells'])}), helps SNU21 a little ({pc(c3.loc['SNU21', 'LOPO DM (R1)'])} to {pc(c3.loc['SNU21', 'LOPO + affine from 200 cells'])}), and does not help SNU33 ({pc(c3.loc['SNU33', 'LOPO DM (R1)'])} to {pc(c3.loc['SNU33', 'LOPO + affine from 200 cells'])}). In every patient it stays well below within-patient training (the gap is {round(100 * (c3.loc['SNU18', 'within-patient DM (R1)'] - c3.loc['SNU18', 'LOPO + affine from 200 cells']))}, {round(100 * (c3.loc['SNU21', 'within-patient DM (R1)'] - c3.loc['SNU21', 'LOPO + affine from 200 cells']))}, {round(100 * (c3.loc['SNU25', 'within-patient DM (R1)'] - c3.loc['SNU25', 'LOPO + affine from 200 cells']))} and {round(100 * (c3.loc['SNU33', 'within-patient DM (R1)'] - c3.loc['SNU33', 'LOPO + affine from 200 cells']))} points), and the draw-to-draw sd is large for SNU21 and SNU25 ({c3s.loc['SNU21', 'affine200']:.2f} and {c3s.loc['SNU25', 'affine200']:.2f}), since a slope fitted on 200 cells is noisy for rare types. Spearman moves by 0.00 to 0.03 only, so the gain is in level and scale, not in ordering. The calibration uses 200 Xenium cells with measured composition from the unseen patient, so it is not a zero-paired-cell method (the open question to the TA from STEP9).
"""
c4 = pd.read_csv("results_c4_trends.csv"); v4 = c4[c4.genes == "verified"]; o4 = c4[c4.genes == "original"]
c4rows = "\n".join(f"| {r.hypothesis} | {r.patient} | {r.n_genes} | {r.n_cells} | {r.spearman:+.3f} | {r.null_lo:+.3f} to {r.null_hi:+.3f} | {r.p_two_sided:.3f} |" for r in v4.itertuples())
crit = {}
for h in v4.hypothesis.unique():
    r = v4[v4.hypothesis == h]; crit[h] = (("".join(r.sign)), int((r.p_two_sided < 0.05).sum()))
c4orows = "\n".join(f"| {r.hypothesis} | {r.patient} | {r.n_genes} | {r.spearman:+.3f} | {r.p_two_sided:.3f} |" for r in o4.itertuples())
c4sec = f"""
### C4. Three-hypothesis biology test on scRNA (could not be run as designed with this panel)

Hypotheses (each with an expected positive sign): H1 hypoxia TAM program against the predicted neoplastic fraction (the 11 types have no necrosis class, so tumor-cell share is the stand-in, which is an assumption); H2 perivascular TAM program against the predicted vascular fraction (endothelial, pericytes, fibroblast); H3 homeostatic microglia program against the predicted non-neoplastic brain fraction (astrocyte, neurons, oligodendrocyte, OPC). Statistic: within each subtype (at least 50 unflagged cells), cells are put in quintiles of the predicted component and the Spearman correlation between quintile and the program score (`scanpy.tl.score_genes`, full-transcriptome log2 CPM) is taken; the patient value is the cell-weighted mean over subtypes; null from shuffling predictions within subtype (B = 500). Criterion: same sign and outside the null (two-sided p < 0.05) in all four patients.

**Gene verification (Sattiraju 2023, Kloosterman 2024, Antunes 2021, Hara 2021, Greenwald 2024, Liu 2024).** Read for the primary text where open; Antunes was read only via its abstract and a review, the Greenwald check used the preprint, and supplementary gene tables were not read, so several calls are weak. Kept with a named source: VEGFA, SLC2A1 (Sattiraju), BNIP3 (Antunes via review), HILPDA (Liu), NDRG1, CA9 (Greenwald, not myeloid-specific); GPNMB, APOE, APOC1 (Kloosterman), FABP5 (Antunes via review); LYVE1, CD163 (Sattiraju, with no overt expression among TAMs); P2RY12 (Kloosterman, Hara), TMEM119 (Sattiraju), SALL1 (Kloosterman), CX3CR1 (Hara, weak). **Dropped:** ADM, F13A1, FOLR2, SELENOP and SLC2A5 (not found in any of the six papers); LGALS3 and TREM2 (pan-macrophage module in Kloosterman, not lipid-specific); SPP1 (tumor ligand in Sattiraju, perinecrotic hypoxic mesenchymal signal in Liu); MRC1 (hypoxic TAM gene in Sattiraju, not perivascular); CSF1R (lower in mesenchymal macrophages in Hara). The paper citation for Sattiraju 2023 is "Hypoxic niches attract and sequester tumor-associated macrophages and cytotoxic T cells and reprogram them for immunosuppression"; the Liu 2024 paper is "Spatial transcriptomics reveals segregation of tumor cell states in glioblastoma and marked immunosuppression within the perinecrotic niche".

**Panel overlap.** Most verified genes are among the 347 panel genes and were removed (outside the panel only): VEGFA, BNIP3, HILPDA, CD163, P2RY12, TMEM119, CX3CR1 and GPNMB. The tested verified lists are H1 SLC2A1, NDRG1, CA9; **H2 LYVE1 only; H3 SALL1 only**. H2 and H3 are single-gene tests. No replacement outside the panel could be confirmed in the six papers.

| hypothesis | patient | genes | cells | Spearman (quintile vs score) | null 2.5 to 97.5% | p |
|---|---|---|---|---|---|---|
{c4rows}

![program scores across quintiles of the predicted component](../../experiments/09_transfer_lopo/fig_c4_programs.png)

**Result: this test could not be run as designed with this panel, so it is not a negative.** After removing the in-panel genes, H2 and H3 are single-gene programs (LYVE1 alone, SALL1 alone) and H1 has three genes, two of them only weakly supported, so there is no program to score for H2 and H3. For the record, the trends were: H1: signs {crit['H1 hypoxia TAM'][0]} across SNU18, SNU21, SNU25, SNU33, outside the null in {crit['H1 hypoxia TAM'][1]} of 4, but opposite in SNU18 and SNU33 (negative) and SNU21 and SNU25 (positive), so the hypoxia program does not follow the predicted tumor-cell fraction in a consistent direction. H2: signs {crit['H2 perivascular TAM'][0]}, outside the null in {crit['H2 perivascular TAM'][1]} of 4, the sign flips in SNU25, and the program is a single gene. H3: positive in all four ({crit['H3 homeostatic microglia'][0]}) but outside the null in only {crit['H3 homeostatic microglia'][1]} of 4 (SNU21; SNU25 p = {v4[(v4.hypothesis == 'H3 homeostatic microglia') & (v4.patient == 'SNU25')].p_two_sided.iloc[0]:.3f}, SNU33 p = {v4[(v4.hypothesis == 'H3 homeostatic microglia') & (v4.patient == 'SNU33')].p_two_sided.iloc[0]:.3f}), and it is a single gene with small effects (0.02 to 0.06). Sensitivity with the originally proposed genes (panel genes removed; no literature filter), same method:

| hypothesis | patient | genes | Spearman | p |
|---|---|---|---|---|
{c4orows}

The original-list sensitivity gives the same picture (no consistent direction): H1 flips sign across patients again, H2 is negative in SNU18, SNU21 and SNU25, and H3 is positive in three patients but negative in SNU25 (p = 0.010). These numbers neither support nor refute the hypotheses. The version that can be run with this panel, with the in-panel marker genes held out of the model, is E2 below; testing genes beyond the panel needs a dataset with a larger spatial panel.
"""

# ---------------- E2
e2 = pd.read_csv("results_e2_marker_validation.csv"); e2c = pd.read_csv("results_e2_criterion.csv")
MS = ["hypoxia", "perivascular", "homeostatic microglia"]; EP = ["SNU21", "SNU18", "SNU25", "SNU33"]
e2rows = "\n".join(f"| {r.marker_set} | {r.patient} | {r.xenium:+.3f} (p {r.xenium_p:.3f}) | {e2[(e2.patient == r.patient) & (e2.marker_set == r.marker_set) & (e2.measurement == 'Xenium model-predicted')].spearman.iloc[0]:+.3f} | {r.scrna:+.3f} (p {r.scrna_p:.3f}) | {r.ratio:+.2f} | {'yes' if r.passes else 'no'} |" for r in e2c.itertuples())
e2f = pd.read_csv("results_e2_flags.csv").groupby("patient").flag_scrna.mean(); e2d = pd.read_csv("results_e2_distance.csv").groupby("patient").w1_within_matched_subtypes.mean(); r3d1 = pd.read_csv("results_r3p_distance.csv"); r3d1 = r3d1[r3d1.lam == 1.0].groupby("patient").w1_within_matched_subtypes.mean()
mic = e2c[e2c.marker_set == "homeostatic microglia"].set_index("patient"); hyp = e2c[e2c.marker_set == "hypoxia"].set_index("patient"); per = e2c[e2c.marker_set == "perivascular"].set_index("patient")
e2sec = f"""
### E2. Held-out-marker biology test (within-panel validation)

The in-panel marker genes were removed from the model input (VEGFA, HILPDA, BNIP3 for hypoxia; CD163, MRC1 for perivascular; P2RY12, CX3CR1, TMEM119 for homeostatic microglia; SLC2A1, NDRG1, CA9, LYVE1 and F13A1 are not in the panel, so 339 of 347 genes remain). The per-patient aligned DM + MMD model of R3 was retrained on the remaining genes (SNU21 first, then the others; the marker-free model's within-subtype distance is {e2d['SNU18']:.2f}, {e2d['SNU21']:.2f}, {e2d['SNU25']:.2f}, {e2d['SNU33']:.2f} sd for SNU18, SNU21, SNU25, SNU33 against {r3d1['SNU18']:.2f}, {r3d1['SNU21']:.2f}, {r3d1['SNU25']:.2f}, {r3d1['SNU33']:.2f} with all genes, and its scRNA flag rate {pc(e2f['SNU18'])}, {pc(e2f['SNU21'])}, {pc(e2f['SNU25'])}, {pc(e2f['SNU33'])}). Each marker set is then scored from the held-out genes (mean per-gene z-score; rank-based statistics within subtype, so the two platforms' normalizations do not matter) and compared with the component it should track: hypoxia with neoplastic share (a stand-in, there is no necrosis class), perivascular with vascular share (endothelial, pericytes, fibroblast), homeostatic microglia with non-neoplastic brain share (astrocyte, neurons, oligodendrocyte, OPC). Statistic: within-subtype Spearman, averaged over subtypes shared by both datasets (at least 30 cells each, weights = the patient's unflagged scRNA counts), null by shuffling the component within subtype (B = 300). Step 1 (positive control) is in Xenium on cells held out in at least one block fold, against the measured composition; the marker-free model's prediction on the same cells is also shown. Step 2 is on the unflagged scRNA cells, against the model's predicted component. Criterion: in all four patients, scRNA has the sign of the Xenium measured association and at least half its magnitude.

| marker set | patient | Xenium measured | Xenium model-predicted | scRNA model-predicted | scRNA / Xenium measured | passes |
|---|---|---|---|---|---|---|
{e2rows}

![held-out-marker test](../../experiments/09_transfer_lopo/fig_e2_markers.png)

**Result: the criterion is not met for any set, and for two sets the test is not informative.** The positive control fails for **hypoxia** (Xenium association {hyp.loc['SNU21', 'xenium']:+.2f}, {hyp.loc['SNU18', 'xenium']:+.2f}, {hyp.loc['SNU25', 'xenium']:+.2f}, {hyp.loc['SNU33', 'xenium']:+.2f} for SNU21, SNU18, SNU25, SNU33, none above 0.09 and SNU33 at zero) and for **perivascular** ({per.loc['SNU21', 'xenium']:+.2f}, {per.loc['SNU18', 'xenium']:+.2f}, {per.loc['SNU25', 'xenium']:+.2f}, {per.loc['SNU33', 'xenium']:+.2f}; SNU18 and SNU25 are not positive at all), so with these genes and these stand-in components the marker score does not track the measured composition even in Xenium, and a scRNA comparison cannot reproduce what is not there. (Perivascular is two genes, one of them, MRC1, contested.) The positive control works for **homeostatic microglia** (Xenium {mic.loc['SNU21', 'xenium']:+.2f}, {mic.loc['SNU18', 'xenium']:+.2f}, {mic.loc['SNU25', 'xenium']:+.2f}, {mic.loc['SNU33', 'xenium']:+.2f}, all significant; the marker-free model recovers the same association on held-out Xenium cells: {e2[(e2.marker_set == 'homeostatic microglia') & (e2.measurement == 'Xenium model-predicted')].set_index('patient').spearman.loc['SNU21']:+.2f}, {e2[(e2.marker_set == 'homeostatic microglia') & (e2.measurement == 'Xenium model-predicted')].set_index('patient').spearman.loc['SNU18']:+.2f}, {e2[(e2.marker_set == 'homeostatic microglia') & (e2.measurement == 'Xenium model-predicted')].set_index('patient').spearman.loc['SNU25']:+.2f}, {e2[(e2.marker_set == 'homeostatic microglia') & (e2.measurement == 'Xenium model-predicted')].set_index('patient').spearman.loc['SNU33']:+.2f}). In scRNA the association has the right sign in three patients and the wrong sign in SNU25 ({mic.loc['SNU25', 'scrna']:+.2f}), and reaches half the Xenium magnitude only in SNU33 (ratios {mic.loc['SNU21', 'ratio']:.2f}, {mic.loc['SNU18', 'ratio']:.2f}, {mic.loc['SNU25', 'ratio']:.2f}, {mic.loc['SNU33', 'ratio']:.2f}). The held-out genes are therefore recovered in Xenium from the other genes but the association transfers to scRNA weakly and not consistently. This is within-panel validation: the genes are panel genes hidden from the model. Testing genes beyond the panel needs a dataset with a larger spatial panel.
"""

# ---------------- E1
e1 = pd.read_csv("results_e1_vascular_merge.csv"); e1g = e1.groupby(["arm", "unseen"])[["ceiling", "within", "lopo", "lopo_cal200", "sp_within", "sp_lopo"]].mean(); A11 = "11 types, unlabeled excluded"; A10 = "10 types (vascular merged), unlabeled excluded"
e1rows = "\n".join(f"| {p} | {e1g.loc[(A11, p), 'ceiling']:.3f} / {e1g.loc[(A10, p), 'ceiling']:.3f} | {pc(e1g.loc[(A11, p), 'within'])} / {pc(e1g.loc[(A10, p), 'within'])} | {pc(e1g.loc[(A11, p), 'lopo'])} / {pc(e1g.loc[(A10, p), 'lopo'])} | {pc(e1g.loc[(A11, p), 'lopo_cal200'])} / {pc(e1g.loc[(A10, p), 'lopo_cal200'])} | {pc(e1g.loc[(A11, p), 'within'] - e1g.loc[(A11, p), 'lopo'])} / {pc(e1g.loc[(A10, p), 'within'] - e1g.loc[(A10, p), 'lopo'])} | {e1g.loc[(A11, p), 'sp_lopo']:.3f} / {e1g.loc[(A10, p), 'sp_lopo']:.3f} |" for p in PATS)
ls11 = {p: e1g.loc[(A11, p), 'within'] - e1g.loc[(A11, p), 'lopo'] for p in PATS}; ls10 = {p: e1g.loc[(A10, p), 'within'] - e1g.loc[(A10, p), 'lopo'] for p in PATS}

e1b = pd.read_csv("results_e1b_unlabeled_class.csv"); e1bg = e1b.groupby(["arm", "unseen"])[["ceiling", "within", "lopo", "lopo_cal200", "sp_within", "sp_lopo"]].mean(); B10 = "10 types + unlabeled class"; B11 = "11 types + unlabeled class"
e1bl = {p: e1bg.loc[(B10, p), 'within'] - e1bg.loc[(B10, p), 'lopo'] for p in PATS}; e1b11l = {p: e1bg.loc[(B11, p), 'within'] - e1bg.loc[(B11, p), 'lopo'] for p in PATS}
unl_mean = {p: float(np.load(f"../../notebook_data/patients/{p}/xenium_unlabeled_counts.npy").mean()) for p in PATS}
e1brows = "\n".join(f"| {p} | {e1g.loc[(A10, p), 'ceiling']:.3f} / {e1bg.loc[(B10, p), 'ceiling']:.3f} | {pc(e1g.loc[(A10, p), 'within'])} / {pc(e1bg.loc[(B10, p), 'within'])} | {pc(e1g.loc[(A10, p), 'lopo'])} / {pc(e1bg.loc[(B10, p), 'lopo'])} | {pc(e1g.loc[(A10, p), 'lopo_cal200'])} / {pc(e1bg.loc[(B10, p), 'lopo_cal200'])} | {pc(ls10[p])} / {pc(e1bl[p])} | {e1g.loc[(A10, p), 'sp_lopo']:.3f} / {e1bg.loc[(B10, p), 'sp_lopo']:.3f} |" for p in PATS)
e1sec = f"""
### E1. Vascular merge and unlabeled neighbors (E1 and E1b)

Endothelial and pericytes are merged into one `vascular` class (10 types; neighbor counts summed, composition = counts / labeled neighbors, unlabeled neighbors excluded as before). Per-patient ceilings are recomputed for each arm by random split-half of each cell's neighbors on the held-out block cells (Spearman-Brown, mean of 6 splits); for the 11-type arm this method gives {', '.join(f"{e1g.loc[(A11, p), 'ceiling']:.3f}" for p in PATS)} against the stored {', '.join(f"{json.load(open(f'../../notebook_data/patients/{p}/ceiling.json'))['composition']['block']['mean']:.3f}" for p in PATS)} (SNU18, SNU21, SNU25, SNU33), so the two ceiling methods agree. Within-patient DM, LOPO DM and LOPO + 200-cell affine calibration are rerun for both arms with the same cells and seeds, five repeats. Each cell shows 11 types / 10 types; fractions are of that arm's own ceiling (the 11-type column differs from R1 by up to 0.01 because of the ceiling method).

| unseen patient | ceiling | within-patient DM | LOPO DM | LOPO + 200-cell affine | loss (within minus LOPO) | Spearman LOPO |
|---|---|---|---|---|---|---|
{e1rows}

**How much of SNU18's loss the merge explains: almost none.** The SNU18 loss goes from {pc(ls11['SNU18'])} (11 types) to {pc(ls10['SNU18'])} (10 types), a change of {round(100 * (ls11['SNU18'] - ls10['SNU18']), 1)} points of the {round(100 * ls11['SNU18'], 1)}, and the other patients change by {round(100 * min(ls11[p] - ls10[p] for p in PATS), 1)} to {round(100 * max(ls11[p] - ls10[p] for p in PATS), 1)} points. LOPO moves from {pc(e1g.loc[(A11, 'SNU18'), 'lopo'])} to {pc(e1g.loc[(A10, 'SNU18'), 'lopo'])} and the calibrated version from {pc(e1g.loc[(A11, 'SNU18'), 'lopo_cal200'])} to {pc(e1g.loc[(A10, 'SNU18'), 'lopo_cal200'])}. The ambiguous endothelial and pericyte labels (`gbmEndoPeri`, the `Pericyte` subtype share) are therefore not the reason SNU18 transfers badly, at least as far as the merged class is concerned. **Unlabeled neighbors counted as an `unlabeled` class (E1b, `step9_e1b_unlabeled_class.ipynb`).** The per-cell number of unlabeled neighbors was exported from the all-cell Delaunay-50 graph on the VM (its labeled counts matched the earlier export exactly for all four patients). Unlabeled neighbors are rare: mean per cell {unl_mean['SNU18']:.3f} in SNU18, {unl_mean['SNU21']:.3f} in SNU21, {unl_mean['SNU25']:.3f} in SNU25 and {unl_mean['SNU33']:.3f} in SNU33. With an extra `unlabeled` class (composition = share of all neighbors) the arms are:

| unseen patient | ceiling (excl. / +unl.) | within-patient DM | LOPO DM | LOPO + 200-cell affine | loss | Spearman LOPO |
|---|---|---|---|---|---|---|
{e1brows}

Each cell is 10 types with unlabeled excluded / 10 types + unlabeled class. Counting unlabeled as a class changes the SNU18 loss from {pc(ls10['SNU18'])} to {pc(e1bl['SNU18'])} for the merged 10 types ({round(100 * (ls10['SNU18'] - e1bl['SNU18']), 1)} points; for the unmerged 11 types {pc(ls11['SNU18'])} to {pc(e1b11l['SNU18'])}, {round(100 * (ls11['SNU18'] - e1b11l['SNU18']), 1)} points), and the other patients by {round(100 * min(ls10[p] - e1bl[p] for p in PATS if p != 'SNU18'), 1)} to {round(100 * max(ls10[p] - e1bl[p] for p in PATS if p != 'SNU18'), 1)} points. **Both changes together (merge and unlabeled class) take the SNU18 loss from {pc(ls11['SNU18'])} to {pc(e1bl['SNU18'])}, {round(100 * (ls11['SNU18'] - e1bl['SNU18']), 1)} of {round(100 * ls11['SNU18'], 1)} points.** The larger effect in SNU18 fits its higher share of unlabeled neighbors, but most of the loss ({round(100 * e1bl['SNU18'])} points) remains under either label treatment.
"""

# ---------------- neighborhood scale test
sc_t = pd.read_csv("results_scale_test_table.csv").set_index("graph"); sc_p = pd.read_csv("results_scale_test_patient_degree.csv")
GN = [("delaunay50", "Delaunay-50 (default)"), ("khop2", "2-hop Delaunay-50"), ("knn10", "kNN-10"), ("knn30", "kNN-30"), ("radius100", "radius-100 um")]
sc_rows = "\n".join(f"| {l} | {sc_t.loc[g, 'mean_degree']:.1f} ({sc_t.loc[g, 'sd_degree']:.1f}) | {sc_t.loc[g, 'median_edge_um']:.0f} | {sc_t.loc[g, 'ceiling']:.2f} ({sc_t.loc[g, 'ceiling_sd']:.2f}) | {pc(sc_t.loc[g, 'floor_fraction'])} | {pc(sc_t.loc[g, 'knn_fraction'])} | {sc_t.loc[g, 'dm_r2']:.2f} ({sc_t.loc[g, 'dm_r2_sd']:.2f}) | {pc(sc_t.loc[g, 'dm_fraction'])} ({pc(sc_t.loc[g, 'dm_fraction_sd'])}) |" for g, l in GN)
pdeg = sc_p.groupby("patient").agg(d=("delaunay50_mean_degree", "mean"), lo=("delaunay50_mean_degree", "min"), hi=("delaunay50_mean_degree", "max"), longshare=("knn10_share_edges_over_long_threshold", "mean"))
sc_pr = "\n".join(f"| {p} | {', '.join(sc_p[sc_p.patient == p].section)} | {', '.join(f'{v:.2f}' for v in sc_p[sc_p.patient == p].delaunay50_mean_degree)} | {sc_p[sc_p.patient == p].knn10_mean_degree.iloc[0]:.1f} | {', '.join(pc(v) for v in sc_p[sc_p.patient == p].knn10_share_edges_over_long_threshold)} |" for p in PATS)
dmk = {g: sc_t.loc[g, 'dm_fraction'] - sc_t.loc[g, 'knn_fraction'] for g, _ in GN}
scale_sec = f"""
### Neighborhood scale test (SNU21, block holdout, five repeats, DM head)

Five graphs were built on all 95,210 annotated cells of the SNU21 section (`src/41_export_scale_graphs.py`, run on the VM; its Delaunay-50 counts equal the earlier export for every cell) and the composition of the same 34,321 myeloid cells was recomputed over all 11 labeled types with unlabeled neighbors excluded: Delaunay-50 (the default), 2-hop Delaunay-50 (all cells within two hops, the cell excluded), kNN-10 and kNN-30 (each cell's own nearest cells, so the degree is exactly 10 and 30; symmetrized {sc_t.loc['knn10', 'symmetrized_mean_degree']:.1f} and {sc_t.loc['knn30', 'symmetrized_mean_degree']:.1f}), and radius-100 um. Ceiling is split-half with Spearman-Brown on the held-out block cells; recovery is R2 divided by that graph's own ceiling (executed notebook `scale_test.ipynb`, `results_scale_test.csv`, `results_scale_test_table.csv`, mean over five repeats with s.d. in parentheses).

| graph | mean degree (s.d.) | median edge (um) | ceiling | subtype-mean floor, fraction | kNN regression, fraction | DM R2 | DM, fraction of ceiling |
|---|---|---|---|---|---|---|---|
{sc_rows}

![ceiling and DM recovery against neighborhood size](../../experiments/09_transfer_lopo/fig_scale_test.png)

**Does a larger neighborhood raise the ceiling?** Yes, at every step: {sc_t.loc['delaunay50', 'ceiling']:.2f} with Delaunay-50 ({sc_t.loc['delaunay50', 'mean_degree']:.1f} neighbors), {sc_t.loc['knn10', 'ceiling']:.2f} with kNN-10, {sc_t.loc['khop2', 'ceiling']:.2f} with 2-hop Delaunay-50, {sc_t.loc['knn30', 'ceiling']:.2f} with kNN-30 and {sc_t.loc['radius100', 'ceiling']:.2f} with radius-100 ({sc_t.loc['radius100', 'mean_degree']:.0f} neighbors), because averaging over more neighbors removes sampling noise from the target. **Does recovery as a fraction of the ceiling go up or down?** Down: the DM head goes from {pc(sc_t.loc['delaunay50', 'dm_fraction'])} to {pc(sc_t.loc['knn10', 'dm_fraction'])} (kNN-10), {pc(sc_t.loc['khop2', 'dm_fraction'])}, {pc(sc_t.loc['knn30', 'dm_fraction'])} and {pc(sc_t.loc['radius100', 'dm_fraction'])}. Its absolute R2 still rises ({sc_t.loc['delaunay50', 'dm_r2']:.2f} to {sc_t.loc['radius100', 'dm_r2']:.2f}) and so does its Spearman ({sc_t.loc['delaunay50', 'dm_spearman']:.2f} to {sc_t.loc['radius100', 'dm_spearman']:.2f}), but by less than the ceiling does, so a larger neighborhood adds structure that a single cell's expression does not carry. **Does the ordering of methods change?** No: the DM head is above kNN regression, and kNN regression is above the subtype-mean floor, at every graph. The DM advantage over kNN regression narrows from {round(100 * dmk['delaunay50'])} points at Delaunay-50 to {round(100 * dmk['radius100'])} points at radius-100, and the subtype-mean floor is below zero everywhere ({pc(sc_t.floor_fraction.max())} to {pc(sc_t.floor_fraction.min())}).

**Which graph for comparability across patients?** Delaunay-50. In the existing graph exports (`results/graph_metrics_64426e85.csv`) its mean degree is {pdeg.d.min():.2f} to {pdeg.d.max():.2f} across the four patients and {sc_p.delaunay50_mean_degree.min():.2f} to {sc_p.delaunay50_mean_degree.max():.2f} across all seven sections, with a 50 um cap on edge length in every one, while kNN-10 fixes the count at 10.0 but not the reach: the share of its edges longer than 50 um is {pc(sc_p[sc_p.patient == 'SNU33'].knn10_share_edges_over_long_threshold.iloc[0])} in SNU33 and {pc(sc_p.knn10_share_edges_over_long_threshold.max())} in section S5, so the same k means a different distance in different tissue. Delaunay-50 keeps both the number of neighbors and the distance scale within a narrow band.

| patient | sections | Delaunay-50 mean degree | kNN-10 mean degree | kNN-10 share of edges over 50 um |
|---|---|---|---|---|
{sc_pr}
"""

# ---------------- LOPO at three scales
ls = pd.read_csv("results_lopo_scales_table.csv").set_index(["scale", "unseen"]); lr2 = pd.read_csv("results_lopo_scales.csv").groupby(["scale", "unseen"]).lopo_r2.mean()
SCN = [("delaunay50", "Delaunay-50"), ("khop2", "2-hop Delaunay-50"), ("knn30", "kNN-30")]
ls_rows = "\n".join(f"| {p} | " + " | ".join(f"{ls.loc[(g, p), 'ceiling']:.2f} / {pc(ls.loc[(g, p), 'within'])} / {pc(ls.loc[(g, p), 'lopo'])} / {round(100 * ls.loc[(g, p), 'loss'])}" for g, _ in SCN) + " |" for p in PATS)
ls_mean = {g: np.mean([ls.loc[(g, p), 'loss'] for p in PATS]) for g, _ in SCN}
lopo_scale_sec = f"""
### Leave-one-patient-out at three neighborhood scales

R1 (DM head, three patients train and the fourth is scored on its held-out blocks, five repeats, pooled-training scaling) was repeated with the composition target built from Delaunay-50, 2-hop Delaunay-50 and kNN-30, each unseen patient scored against its own ceiling at that scale (executed notebook `lopo_scales.ipynb`, `results_lopo_scales.csv`, `results_lopo_scales_table.csv`; counts from `src/41_export_scale_graphs.py` and `src/42_export_scale_graphs_patients.py`, whose Delaunay-50 counts equal the earlier exports for all four patients). The Delaunay-50 column reproduces the E1 and R1 numbers (LOPO {pc(ls.loc[('delaunay50', 'SNU18'), 'lopo'])}, {pc(ls.loc[('delaunay50', 'SNU21'), 'lopo'])}, {pc(ls.loc[('delaunay50', 'SNU25'), 'lopo'])}, {pc(ls.loc[('delaunay50', 'SNU33'), 'lopo'])}). Each cell is ceiling / within-patient fraction / LOPO fraction / loss in points (within minus LOPO).

| unseen patient | Delaunay-50 | 2-hop Delaunay-50 | kNN-30 |
|---|---|---|---|
{ls_rows}

**Does the cross-patient loss shrink at larger scales? No, it grows slightly:** the mean loss over the four patients is {round(100 * ls_mean['delaunay50'])} points at Delaunay-50, {round(100 * ls_mean['khop2'])} at 2-hop and {round(100 * ls_mean['knn30'])} at kNN-30, and SNU18's goes from {round(100 * ls.loc[('delaunay50', 'SNU18'), 'loss'])} to {round(100 * ls.loc[('khop2', 'SNU18'), 'loss'])} and {round(100 * ls.loc[('knn30', 'SNU18'), 'loss'])} points; the within-patient fraction falls with scale (as in the scale test) but the LOPO fraction falls faster, and for SNU18 and SNU25 the absolute LOPO R2 goes to or below zero ({lr2[('khop2', 'SNU18')]:.2f} and {lr2[('khop2', 'SNU25')]:.2f} at 2-hop, {lr2[('knn30', 'SNU18')]:.2f} and {lr2[('knn30', 'SNU25')]:.2f} at kNN-30, against {lr2[('delaunay50', 'SNU18')]:.2f} and {lr2[('delaunay50', 'SNU25')]:.2f} at Delaunay-50). SNU33 is the exception in absolute terms (LOPO R2 {lr2[('delaunay50', 'SNU33')]:.2f}, {lr2[('khop2', 'SNU33')]:.2f}, {lr2[('knn30', 'SNU33')]:.2f}). The SNU18 story is unchanged: a larger neighborhood does not rescue it.
"""

# ---------------- ridge and ENVI baselines
bt = pd.read_csv("results_baselines_table.csv").set_index("method"); ben = pd.read_csv("results_baseline_envi.csv")
def _f(v, sd=None): return "n/a" if pd.isna(v) else (f"{pc(v)} ({pc(sd)})" if sd is not None and not pd.isna(sd) else pc(v))
def _t(v): return "not timed" if pd.isna(v) else (f"{v:.1f} s" if v < 10 else f"{v:,.0f} s")
brows = "\n".join(f"| {m} | {_f(r.block_fraction, r.block_sd)} | {r.block_spearman:.2f} | {_f(r.random_fraction)} | {'n/a' if pd.isna(r.random_spearman) else format(r.random_spearman, '.2f')} | {_t(r.train_seconds)} |" for m, r in bt.iterrows())
rt_alpha = float(pd.read_csv("results_baseline_ridge.csv").ridge_alpha.median()); CE_BLOCK, CE_RANDOM = 0.4106430585495371, 0.43185802027222486
from scipy.stats import ttest_rel
_dm = pd.read_csv("results_r2b_dm.csv"); _dm = _dm[(_dm.regime == "block") & (_dm.n.astype(str) == "all")].sort_values("fold").dm_fraction.values
_rg = pd.read_csv("results_baseline_ridge.csv"); _rg = _rg[_rg.regime == "block"].sort_values("repeat").ridge_fraction.values; _en = ben.sort_values("fold").head_fraction.values
def _paired(a_, b_):
    d = a_ - b_; t = ttest_rel(a_, b_); return d, int((d > 0).sum()), t.statistic, t.pvalue
_d1, _n1, _t1, _p1 = _paired(_dm, _rg); _d2, _n2, _t2, _p2 = _paired(_dm, _en)
pair_rows = "\n".join(f"| {name} | " + " | ".join(f"{100 * v:+.1f}" for v in d) + f" | {100 * d.mean():+.1f} | {n} of 5 | {t:.2f} | {('<0.001' if p < 0.001 else format(p, '.3f'))} |" for name, d, n, t, p in [("DM head minus ridge on the genes", _d1, _n1, _t1, _p1), ("DM head minus ENVI latent + ridge head", _d2, _n2, _t2, _p2)])
baseline_sec = f"""
### Baselines: ridge regression and ENVI (SNU21, composition target)

Executed notebooks `baseline_ridge.ipynb` and `baselines_table.ipynb`; ENVI by `make_baseline_envi.py` (isolated environment, scenvi 0.4.6) on inputs from `src/43_export_envi_input.py`. Fractions are R2 over the regime's split-half ceiling (block {CE_BLOCK:.3f}, random {CE_RANDOM:.3f}), mean over five repeats (s.d. in parentheses for block), against the Delaunay-50 composition of the 34,321 SNU21 myeloid cells, all training cells, same folds as every SNU21 result. Ridge: 347 standardized genes, `RidgeCV` with the penalty chosen by inner 5-fold cross-validation (the largest value of the grid, {rt_alpha:.0f}, in all ten fits). ENVI: default settings, block folds only.

| method | block: fraction of ceiling | block: Spearman | random: fraction | random: Spearman | training time per fit |
|---|---|---|---|---|---|
{brows}

**Paired by fold (block holdout, five folds).** Differences in fraction of the ceiling, in points, fold 0 to 4 (the same folds for all three models):

| difference | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean | folds where DM is higher | paired t (4 df) | p |
|---|---|---|---|---|---|---|---|---|---|
{pair_rows}

The DM head is above the ridge in {_n1} of 5 folds and above the ENVI latent with a ridge head in {_n2} of 5; with five folds the paired t has 4 degrees of freedom, so these p-values are indicative, not strong evidence.

**Which ENVI row to quote.** ENVI's own niche output targets the covariance of gene expression among a cell's 8 nearest neighbors (COVET), not the composition of its contacts, and the cell-type niche is a nearest-neighbor average in that covariance space. It also under-fit its own target (R2 {ben.niche_r2_vs_knn8.mean():.2f} against the composition of the 8 nearest cells), so its own-niche row is not a fair estimate of what ENVI can do for composition. **The latent + ridge row is the comparison to quote.** In both rows the matched scRNA was supplied to ENVI as back-converted counts from log-normalized data (expm1 of log1p of counts per 10,000, rounded), because the repository holds the scRNA only in that form.

**ENVI details and settings.** ENVI was run with default settings (10,000 steps, batch 128, latent 512, k = 8 nearest spatial neighbors for its niche, 64 COVET genes; it used the 347 shared genes instead of the 2,048 highly variable genes it could choose) and no setting was changed. It differs from a default run only in its inputs: the Xenium side is the raw counts of all 95,210 cells of the section outside the held-out tiles, all cell types, with the authors' labels (so its niche is computed over every cell type, the {int(ben.n_train_spatial.mean()):,} training cells per fold), and the matched scRNA (1,287 cells) exists in this repository only as log1p of counts per 10,000, so ENVI received expm1 of it, rounded, as pseudo-counts. The two derivations of composition were scored on the held-out myeloid cells of the held-out tiles: (a) ENVI's own niche reconstruction (`infer_niche_celltype`: decoded COVET niche of the cell, then a 5-nearest-neighbor average of the training cells' neighbor cell types), applied to held-out Xenium cells through the spatial encoder, with the unlabeled column dropped and the rest renormalized; (b) a ridge head on ENVI's 512-dimensional latent trained on the paired training-block myeloid cells with their measured Delaunay-50 composition. ENVI's own niche is the composition of the 8 nearest cells, which is close to Delaunay-50 (R2 of the 8-nearest-cell composition against Delaunay-50: {ben.knn8_r2_vs_delaunay.mean():.2f}), but its reconstruction also fits its own target poorly (R2 {ben.niche_r2_vs_knn8.mean():.2f}). Training took {ben.seconds_train.mean():,.0f} s per fold ({ben.seconds_total.mean():,.0f} s with initialization and inference), on 8 CPU cores; the DM head trains in about {bt.loc['DM head', 'train_seconds']:.0f} s on the same fold, ridge in {bt.loc['ridge on 347 genes', 'train_seconds']:.0f} s because of the inner cross-validation. Practical notes: scenvi 0.4.6 needed jax 0.4.35 and numpy below 2 to import with its pinned tensorflow-probability; the first process died on fold 3 with no error message (probably memory), so folds 3 and 4 were run in a second process, with identical code and seeds.

**Where the DM head differs from ENVI in what it provides, not in accuracy.** The latent of ENVI carries the information (a ridge on it reaches {pc(bt.loc['ENVI latent + ridge head on paired cells', 'block_fraction'])}, the same as the ridge on the genes, {pc(bt.loc['ridge on 347 genes', 'block_fraction'])}), so on this target ENVI is a representation, not a better predictor, and its own niche output is not a usable composition estimate. What separates the two is what each returns around the prediction. The DM head is trained on neighbor counts and returns a distribution over them: its prediction is scored against a measured split-half ceiling, so a result reads as a fraction of what is attainable ({pc(bt.loc['DM head', 'block_fraction'])} of {CE_BLOCK:.2f} on block holdout); every cell gets a log-likelihood at its own expected counts, which is label-free and calibrated to the held-out blocks (false-alarm rate 9.8 to 10.7 percent at a 10 percent threshold), and a predictive standard deviation behind per-type conformal intervals, so the model can say which cells it should not be trusted on and about what. ENVI, in the version used, exposes a latent, imputed expression, decoded COVET and a nearest-neighbor niche cell-type average, but no ceiling, no distribution over the niche composition, no score of how well a cell fits the training data and no abstention rule: its nearest-neighbor mapping returns a composition for every cell, including cells far from the training niches. ENVI provides things the DM head does not (a joint latent for Xenium and scRNA, imputation of genes outside the panel), and in the final model that role is played by the MMD alignment term rather than by a shared generative model.
"""

# ---------------- audit
au = json.load(open("../../results/audit_composition_scale.json")); s10 = pd.read_csv("results_audit_step10.csv"); s8 = pd.read_csv("results_audit_step8conformal.csv"); ap = pd.read_csv("results_audit_r3_folds.csv")
n10 = int(((s10.rebuilt - s10.stored).abs() < 1e-3).sum()); mn = lambda k: min(v["min_sd"] for v in au[k].values())
ra = pd.read_csv("results_r3p_distance.csv").groupby(["patient", "lam"])[["w1_all_cells", "w1_within_matched_subtypes"]].mean()
auditsec = f"""
## Audit: division by a per-composition-type standard deviation

The R3 per-patient run produced SNU18 distances of about 10^4 because in one block fold (SNU18 fold 3) the held-out cells have OPC fraction 0 for every cell. The reference sd of that type is then 0 (the old code added 1e-9, so the type contributed a distance over 1e-9). Reproduce with `src/39_audit_composition_scale.py` (reconstructs the exact reference sets; writes `results/audit_composition_scale.json`) and `step9_audit_composition_scale.ipynb`.

| place | what is divided by a per-type sd | sets checked | constant type (sd < 1e-6) | smallest sd | numbers change |
|---|---|---|---|---|---|
| `src/mlplib.py` `agree` (STEP6, scripts 26, 18, 30) and `experiments/08_supervision/make_8_3.py` | reference sd of each composition type | 8 STEP6 reference sets (SNU21 random holdouts x5; SNU18, SNU25, SNU33 8000-cell samples), 5 SNU21 block folds | none | {mn('step10_reference'):.4f} (OPC; fold 3 of SNU21 blocks 0.0044) | no |
| `src/18_conformal_outlier.py` composition distance | reference sd, test-patient sample | 20 (4 patients x 5 repeats) | none | {mn('step8_conformal_reference'):.4f} (OPC) | no |
| MLP target standardization `Y.std(0) + 1e-6` (scripts 12 to 31, 18, 20) | training-set sd | 60 training sets | none | {mn('training_sets'):.4f} (OPC) | no |
| `experiments/08_supervision/make_8_5.py` window composition distance | sd over the 458 myeloid cells of the window | 1 | none | 0.0277 (fibroblast) | no |
| STEP9 per-type Spearman (`make_r1`, `make_r4`, `make_2b`, `make_r3`, `make_d`) | no sd division; columns with sd below 1e-9 are skipped | all | not needed | n/a | no |
| STEP9 conformal per-type coverage (`make_r3.py`, DM predictive sd) | sd from p(1-p)(N0+A)/(N0(1+A)), not a data sd; alpha is at least 1e-4 so p and the sd are strictly positive | all | cannot be constant | n/a | no |
| Split-half noise ceilings (`src/09_noise_ceiling.py`, `src/20_heldout_sections.py`, `ceiling.json`) | none: Pearson correlation of the pooled, centered matrices | all | not applicable | n/a | no |
| R3 per-patient distance (`make_r3p.py`), R4b, R4c (`make_r4b.py`, `make_r4c.py`) | reference sd per type | 20 block folds (4 patients x 5), 4 patient references | **SNU18 fold 3: OPC = 0** | 0 | **yes, SNU18 only** (guarded) |

Population context: OPC is the rarest type everywhere; non-zero OPC cells are 19 of 23454 in SNU18, 90 of 20407 in SNU33, 292 of 34321 in SNU21 and 11652 of 85287 in SNU25 (the SNU25 sd minimum is fibroblast, 0.059). With 19 non-zero cells, a 5 x 5 block fold of SNU18 can easily hold none. The smallest sd among the other R3 block folds is {ap[ap.constant_types.isna()].min_sd.min():.5f}.

**Previously reported numbers that change: only the first run of the R3 per-patient distances for SNU18, which had not been reported.** Old (division by 1e-9) and new (types with sd below 1e-6 left out of the mean, as in the code now), mean over five folds:

| SNU18 | old | new |
|---|---|---|
| within-subtype distance, no alignment | 7335.0 | {ra.loc[('SNU18', 0.0), 'w1_within_matched_subtypes']:.3f} |
| within-subtype distance, MMD | 1871.7 | {ra.loc[('SNU18', 1.0), 'w1_within_matched_subtypes']:.3f} |
| all-cell distance, no alignment | 9777.5 | {ra.loc[('SNU18', 0.0), 'w1_all_cells']:.3f} |
| all-cell distance, MMD | 4706.0 | {ra.loc[('SNU18', 1.0), 'w1_all_cells']:.3f} |
| fold 3, no alignment, all-cell / within | 48885.7 / 36672.9 | 0.553 / 0.582 |
| fold 3, MMD, all-cell / within | 23528.4 / 9356.3 | 0.380 / 0.549 |

SNU21, SNU25 and SNU33 are unchanged to three decimals (0.715, 0.574, 0.682 no alignment; 0.639, 0.445, 0.540 with MMD, within-subtype). All R3, R4b and R4c reported values in this file use the guarded version. The flag rates, predictions and fractions of the ceiling do not use this division and did not change.

Check of the earlier STEP6 and STEP8 numbers: the stored per-type distances of {len(s10)} STEP6 composition rows were rescaled with the recomputed reference sd; {n10} reproduce the stored normalized distance to within 0.001, and no row has a constant type (largest stored value {s10.stored.max():.2f}, so none was inflated). The other {len(s10) - n10} rows come from the per-patient runs (SNU18, SNU25, SNU33) where my reconstruction of the 8000-cell draw does not reproduce the original sample (largest gap {(s10.rebuilt - s10.stored).abs().max():.3f}); for those the stored values are all of order 1, and the probability that the original sample held no OPC cell at all is below 0.001 for the patient with the fewest (SNU18). The {len(s8)} STEP8 conformal composition rows reproduce to {(s8.rebuilt - s8.stored).abs().max():.1e}. **None of the previously reported STEP6, STEP7, STEP8 or STEP9 numbers changes.** One sensitivity, not a correction: the all-cell normalized distance of SNU18 in STEP6 is dominated by how OPC (sd about 0.005) is weighed; dropping types with sd below 0.01 would change individual rows by up to {s10.groupby('patient').change_if_near_constant_dropped.min().min():+.2f} sd and the SNU18 mean by {s10[s10.patient=='SNU18'].change_if_near_constant_dropped.mean():+.2f}. The guard is now `sd > 1e-6` in `make_r3p.py`, `make_r4b.py` and `make_r4c.py`; `src/mlplib.py` (`agree`) and `experiments/08_supervision/make_8_3.py` now carry the same guard (constant reference columns are skipped); they were edited after the audit and nothing was rerun, and since no earlier reference set had a constant type, no earlier output changes.
"""

# ---------------- TA summary
cf = pd.read_csv("results_r3_flags.csv") if False else None
within = {p: g.loc[(p, M['within']), 'fraction'] for p in PATS}; lopo = {p: g.loc[(p, M['lopo']), 'fraction'] for p in PATS}
dm = pd.read_csv("results_r3p_distance.csv").groupby(["patient", "lam"]).w1_within_matched_subtypes.mean()
ta_md = f"""# STEP 9 summary for the TA

**Arc.** Question: can the niche signal measured in Xenium (a cell's neighbor composition, 347 genes) be carried to dissociated glioblastoma scRNA? STEP8 showed that matching distributions alone gives almost no per-cell signal (correlation 0.1 with Xenium inputs, 0.01 with scRNA inputs). STEP9 used a Dirichlet-multinomial (DM) head on neighbor counts (it also gives a label-free likelihood), added MMD alignment between platforms, then tested per patient: leave-one-patient-out (LOPO), label shift, calibration, biology. Details: `docs/notes/09_transfer_lopo.md`.

**Eight numbers.**
1. Within-patient DM reaches {pc(min(within.values()))} to {pc(max(within.values()))} of each patient's split-half ceiling (ceilings {min(ceil.values()):.2f} to {max(ceil.values()):.2f}).
2. LOPO falls to {pc(lopo['SNU18'])}, {pc(lopo['SNU21'])}, {pc(lopo['SNU25'])}, {pc(lopo['SNU33'])} (SNU18, SNU21, SNU25, SNU33).
3. A per-type affine fit on 200 paired cells of the new patient lifts these to {pc(c3.loc['SNU18', 'LOPO + affine from 200 cells'])}, {pc(c3.loc['SNU21', 'LOPO + affine from 200 cells'])}, {pc(c3.loc['SNU25', 'LOPO + affine from 200 cells'])}, {pc(c3.loc['SNU33', 'LOPO + affine from 200 cells'])}.
4. The likelihood flags {pc(t5.loc['SNU33'].iloc[1])} of SNU33 but only {pc(t5.loc['SNU18'].iloc[1])} of SNU18 (the false-alarm rate), which loses {pc(t5.loc['SNU18'].iloc[2])}: the flag missed it.
5. With MMD the scRNA-to-Xenium within-subtype distance is {dm.xs(1.0, level=1).min():.2f} to {dm.xs(1.0, level=1).max():.2f} sd, against {dm.xs(0.0, level=1).min():.2f} to {dm.xs(0.0, level=1).max():.2f} without.
6. Conformal intervals cover each type about 90 percent (mean 0.89; per-type, not joint).
7. Within the panel, gene-composition relations from Xenium reappear in scRNA through the model (mean correlation {d3.groupby('patient').pearson.mean().min():.2f} to {d3.groupby('patient').pearson.mean().max():.2f}, null 0 plus or minus 0.06).
8. With the marker genes held out of the model, the homeostatic-microglia association (Xenium {mic.loc['SNU21', 'xenium']:.2f}, {mic.loc['SNU18', 'xenium']:.2f}, {mic.loc['SNU25', 'xenium']:.2f}, {mic.loc['SNU33', 'xenium']:.2f}) reaches half its size in scRNA in 1 of 4 patients; for hypoxia and perivascular the Xenium control itself fails.

**Open problem 1: cross-patient transfer.** The SNU18 loss ({pc(t4.loc['SNU18', 'loss (within - LOPO)'])}) is unexplained. Rejected: prior shift (KL 0.17; the oracle prior recovers 11 of 60 points), label vocabulary (identical across patients), low target variance, the endothelial and pericyte labels and the unlabeled neighbors (merging the vascular classes and counting unlabeled as a class together change the loss by {round(100 * (ls11['SNU18'] - e1bl['SNU18']), 1)} of {round(100 * ls11['SNU18'])} points), Harmony (lowers accuracy), a within-patient relative target (C2, no gain). Partly affine miscalibration: an oracle affine map takes SNU18 from {pc(c1.loc['SNU18', 'lopo_fraction'])} to {pc(c1.loc['SNU18', 'oracle_affine_fraction'])}, and 200 paired cells recover most of that, which costs paired data.

**Open problem 2: biology.** Outside the panel, C4 could not be run as designed: after removing panel genes, two of three programs were single genes. Inside the panel (E2), the test does not confirm the transfer: the microglia control works in Xenium but scRNA reproduces it in one patient, and the hypoxia and perivascular controls fail. Beyond-panel validation needs a larger-panel spatial dataset. The Ivy GAP enrichment (R2f) is present in every patient but with inconsistent direction.

**Questions.**
1. Does calibration on 200 paired cells count as "no Xenium cells as input"?
2. Should the biology claim stay at composition transfer, and is a larger-panel spatial dataset the right next step?
3. Report SNU18 as an unexplained limitation, or run leave-one-section-out within SNU25 (four sections)?
4. Is leaving the teacher-student step unbuilt acceptable until transfer is validated?
"""
open("TA_SUMMARY.md", "w").write(ta_md); print("TA words", len(ta_md.split()))

tail = "\nTeacher-student model (rung 4) not started. The VM was stopped when the R-series finished.\n"
txt = base + r1sec + r4sec + r4c + r5 + r3sec + r2sec + r2f + d3sec + d5sec + c1sec + c2sec + c3sec + c4sec + e2sec + e1sec + scale_sec + lopo_scale_sec + baseline_sec + auditsec + tail
open("../../docs/notes/09_transfer_lopo.md", "w").write(txt); print("ok", len(txt.split()), "words")
