"""Assemble docs/notes/external.md from the result files of the external-dataset runs (run from experiments/external/)."""
import os, pandas as pd
pc = lambda x: "%.0f%%" % (100 * x); f2 = lambda x: "%.2f" % x
def md_table(df, cols = None):
    cols = cols or list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows(): out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)
diag = pd.read_csv("comparability_per_slide.csv"); R = {ds: pd.read_csv("%s/results_%s_all.csv" % (ds, ds)) for ds in ("nsclc", "brain")}
pt = {ds: pd.read_csv("results_%s_pooled_table.csv" % ds, index_col = 0) for ds in ("nsclc", "brain")}; gbm = pd.read_csv("results_gbm_per_patient.csv", index_col = 0); js = pd.read_csv("ring_js_vs_lopo_loss.csv"); jsd = pd.read_csv("ring_js_dataset_summary.csv", index_col = 0)
sec = {}
for ds in ("nsclc", "brain"):
    a = R[ds]; g = a.groupby(["setting", "model", "sample"])[["fraction", "spearman"]].mean(); rows = []
    for s in diag[diag.dataset == ds].slide:
        d = diag[(diag.dataset == ds) & (diag.slide == s)].iloc[0]
        rows.append({"slide": s, "patient/animal": d.group, "mean degree": "%.2f" % d.mean_delaunay_degree, "cap (um)": int(d.edge_cap_um), "focal cells": int(d.focal_cells), "ceiling": f2(d.ceiling_mean), "within-slide DM": "%s (%.2f)" % (pc(g.loc[("within sample", "DM head", s), "fraction"]), g.loc[("within sample", "DM head", s), "spearman"]), "LOSO DM": "%s (%.2f)" % (pc(g.loc[("LOSO DM", "DM head", s), "fraction"]), g.loc[("LOSO DM", "DM head", s), "spearman"]), "LOSO + oracle context": "%s (%.2f)" % (pc(g.loc[("LOSO DM + oracle context", "DM head", s), "fraction"]), g.loc[("LOSO DM + oracle context", "DM head", s), "spearman"])})
    sec[ds] = pd.DataFrame(rows)
def grp_stats(ds):
    t = pt[ds]; return {k: (t[c].mean(), t[c].min(), t[c].max()) for k, c in (("within", "within slide DM (mean of slides)"), ("LOSO", "LOPO DM"), ("oracle", "LOPO DM + oracle context"))}
GS = {"GBM": {k: (gbm[c].mean(), gbm[c].min(), gbm[c].max()) for k, c in (("within", "within slide DM (mean of slides)"), ("LOSO", "LOPO DM"), ("oracle", "LOPO DM + oracle context"))}, "NSCLC": grp_stats("nsclc"), "brain": grp_stats("brain")}
fmt = lambda t: "%s (%s to %s)" % (pc(t[0]), pc(t[1]), pc(t[2]))
summ = pd.DataFrame({"": ["within-sample DM", "leave one patient/animal out, DM", "LOSO with oracle context"], "GBM (4 patients)": [fmt(GS["GBM"][k]) for k in ("within", "LOSO", "oracle")], "NSCLC (5 patients)": [fmt(GS["NSCLC"][k]) for k in ("within", "LOSO", "oracle")], "brain (2 animals)": [fmt(GS["brain"][k]) for k in ("within", "LOSO", "oracle")]})
lk = {ds: (R[ds].groupby(["setting", "model", "sample"]).fraction.mean().max(), R[ds].fraction.max()) for ds in R}
# baselines tables
BT = {ds: pd.read_csv("%s/results_%s_baseline_table.csv" % (ds, ds)) for ds in ("nsclc", "brain") if os.path.exists("%s/results_%s_baseline_table.csv" % (ds, ds))}
def bl_table(ds):
    t = BT[ds].copy(); t["within sample"] = t.apply(lambda r: "%s (%.2f)" % (pc(r["within fraction"]), r["within Spearman"]) if pd.notna(r["within fraction"]) else "", axis = 1); t["LOSO"] = t.apply(lambda r: "%s (%.2f)" % (pc(r["LOSO fraction"]), r["LOSO Spearman"]) if pd.notna(r["LOSO fraction"]) else "", axis = 1)
    t["seconds per fit"] = t["train seconds per fit"].map(lambda x: "" if pd.isna(x) else "%.0f" % x); return md_table(t, ["method", "repeats", "within sample", "LOSO", "seconds per fit"])
cd = pd.read_csv("results_cd_tests_table.csv") if os.path.exists("results_cd_tests_table.csv") else None
gb = pd.read_csv("gbm_snu21_baseline_table.csv", index_col = 0) if os.path.exists("gbm_snu21_baseline_table.csv") else None
envi = {ds: pd.read_csv("%s/results_envi_%s.csv" % (ds, ds)) for ds in ("nsclc", "brain") if os.path.exists("%s/results_envi_%s.csv" % (ds, ds))}
pn = pt["nsclc"]; pb = pt["brain"]; mn = pn[pn.n_slides > 1]; mb = pb[pb.n_slides > 1]

def V(ds, m, c): return BT[ds].set_index("method").loc[m, c]
dsn = {"nsclc": "NSCLC", "brain": "brain"}
verdicts = f"""**Does the ordering DM > MLP > ridge ~ ENVI latent > kNN > Tangram > floor hold, and does any baseline transfer better than the DM head?**

* **GBM (SNU21, earlier runs):** yes, approximately: DM {pc(gb.loc['DM head', 'within fraction'])} > multinomial {pc(gb.loc['multinomial head', 'within fraction'])} > MLP {pc(gb.loc['MLP (MSE)', 'within fraction'])} > ENVI latent {pc(gb.loc['ENVI latent + ridge', 'within fraction'])} > ridge {pc(gb.loc['ridge', 'within fraction'])} > kNN {pc(gb.loc['kNN regression', 'within fraction'])} > Tangram {pc(gb.loc['Tangram-style mapping', 'within fraction'])} > floor {pc(gb.loc['subtype-mean floor', 'within fraction'])}; across patients only DM, kNN and the floor were run, and the DM head is best.
* **NSCLC: no.** Within slide ridge is slightly ahead of the DM head ({pc(V('nsclc', 'ridge', 'within fraction'))} against {pc(V('nsclc', 'DM head', 'within fraction'))}), then multinomial {pc(V('nsclc', 'multinomial head', 'within fraction'))}, MLP {pc(V('nsclc', 'MLP (MSE)', 'within fraction'))}, kNN {pc(V('nsclc', 'kNN regression', 'within fraction'))}, floor {pc(V('nsclc', 'subtype-mean floor', 'within fraction'))}, Tangram {pc(V('nsclc', 'Tangram-style mapping', 'within fraction'))}; ENVI latent (repeat 0) {pc(V('nsclc', 'ENVI latent + ridge', 'within fraction'))} equals the DM head on the same repeat ({pc(V('nsclc', 'DM head, repeats 0 (as ENVI)', 'within fraction'))}). Across patients every method is below zero; ridge ({pc(V('nsclc', 'ridge', 'LOSO fraction'))}) and the ENVI latent ({pc(V('nsclc', 'ENVI latent + ridge', 'LOSO fraction'))} against {pc(V('nsclc', 'DM head, repeats 0 (as ENVI)', 'LOSO fraction'))} for the DM head on the same repeat) lose a few points less than the DM head ({pc(V('nsclc', 'DM head', 'LOSO fraction'))}), so two baselines transfer slightly better, but none transfers: nothing is above the floor of zero in the mean.
* **Brain: partly.** DM {pc(V('brain', 'DM head', 'within fraction'))} and multinomial {pc(V('brain', 'multinomial head', 'within fraction'))} lead within section, then MLP {pc(V('brain', 'MLP (MSE)', 'within fraction'))}, kNN {pc(V('brain', 'kNN regression', 'within fraction'))}, ridge {pc(V('brain', 'ridge', 'within fraction'))}; ENVI latent is negative ({pc(V('brain', 'ENVI latent + ridge', 'within fraction'))}), below the floor ({pc(V('brain', 'subtype-mean floor', 'within fraction'))}), and Tangram is {pc(V('brain', 'Tangram-style mapping', 'within fraction'))}. Across animals the DM head is best ({pc(V('brain', 'DM head', 'LOSO fraction'))}) with kNN ({pc(V('brain', 'kNN regression', 'LOSO fraction'))}) and ridge ({pc(V('brain', 'ridge', 'LOSO fraction'))}) close behind, so no baseline transfers better than the DM head; kNN ties it. DM > MLP holds in both settings, ridge above kNN does not, and ENVI latent as run here fails (spatial-only, 2,000 steps).
* In all three datasets the count likelihood (DM, multinomial) is at or above the MSE MLP within sample ({pc(V('nsclc', 'DM head', 'within fraction'))} against {pc(V('nsclc', 'MLP (MSE)', 'within fraction'))} in NSCLC, {pc(V('brain', 'DM head', 'within fraction'))} against {pc(V('brain', 'MLP (MSE)', 'within fraction'))} in brain, {pc(gb.loc['DM head', 'within fraction'])} against {pc(gb.loc['MLP (MSE)', 'within fraction'])} in GBM) and the Tangram-style mapping is among the weakest models (only the floor, and in brain also ENVI, are lower), but the differences among the top models in NSCLC and brain are within the spread over slides (ranges in the tables), so only the large gaps (Tangram, floor, ENVI in brain) are clear.
"""

txt = f"""# External datasets: CosMx NSCLC and mouse brain MERFISH against the GBM pattern

Frozen definitions (same as the GBM pipeline, see `ext_lib.py`): Delaunay graph per section with a per-dataset edge cap (smallest cap keeping 97% of the Delaunay edges; NSCLC 40 um, brain 75 um, GBM 50 um), target = composition of the labelled neighbor types of each focal cell, split-half ceiling with Spearman-Brown (20 splits, mean of five block repeats), 5 x 5 tile block holdout (20% of focal cells), five repeats, DM head 256-128 MLP, validation set min(1000, 15% of training cells). Leave one sample out (LOSO) means one patient (NSCLC) or one animal (brain). Oracle context = fractions of labelled types in an annulus 50 to 100 um and a ring 100 to 200 um, with the cell and its 1-hop and 2-hop Delaunay neighbors excluded. Fraction = R2 divided by the sample's own ceiling; Spearman in brackets. Notebooks: `nsclc/nsclc_pipeline.ipynb`, `brain/brain_pipeline.ipynb`, `comparability_pooled_js.ipynb`, `cd_tests.ipynb`, `nsclc/nsclc_baselines.ipynb`, `brain/brain_baselines.ipynb`, `external_baselines_summary.ipynb`; ENVI by `envi_baseline.py`.

## 1. Data
* **CosMx NSCLC (He et al. 2022)**: public NanoString bucket, 8 slides from 5 patients (Lung5 x3, Lung6, Lung9 x2, Lung12, Lung13), 960 genes, the authors' `cell_type` (22 labels) and `niche` from their Giotto object (about 5% of cells unlabeled, kept in the graph). Focal class: myeloid (macrophage, monocyte, mDC, pDC). 9 coarse neighbor types.
* **Mouse brain (Zhuang-ABCA-1 and -2, Allen ABC atlas)**: 4 coronal sections, 2 per animal, matched on z within 0.12 mm (animal 1 sections 078 and 092, animal 2 sections 036 and 044), 1,122 genes, taxonomy labels transferred to the cells. Focal class: microglia. 10 coarse neighbor types. A control: stereotyped anatomy.
* GBM numbers are the STEP9 and STEP10 results (R1 within-patient and LOPO; oracle context = G0d with all labels, same ring definition).

## 2. The three numbers per dataset
Fraction of the sample's own ceiling; mean of five repeats; the last three columns are within-slide DM, leave-one-patient-out DM and leave-one-patient-out DM with oracle context.

**NSCLC**

{md_table(sec['nsclc'])}

**Mouse brain**

{md_table(sec['brain'])}

Leak check: the largest mean fraction of the ceiling over all settings is {pc(lk['nsclc'][0])} in NSCLC and {pc(lk['brain'][0])} in brain (largest single repeat {pc(lk['nsclc'][1])} and {pc(lk['brain'][1])}), none above 100%.

### Three-row summary next to GBM (mean over patients or animals, range in brackets)

{md_table(summ)}

**NSCLC.** The GBM pattern holds in direction and is stronger across patients: within slide the DM head reaches {pc(GS['NSCLC']['within'][0])} of the ceiling (far below GBM's {pc(GS['GBM']['within'][0])}, with low values for the two slides that have fewer than 3,500 myeloid cells), leave-one-patient-out is {pc(GS['NSCLC']['LOSO'][0])} (below zero in {int((pt['nsclc']['LOPO DM'] < 0).sum())} of 5 patients, GBM {pc(GS['GBM']['LOSO'][0])}), and the true ring context restores it to {pc(GS['NSCLC']['oracle'][0])}, a gain of {round(100 * (GS['NSCLC']['oracle'][0] - GS['NSCLC']['LOSO'][0]))} points and above within-slide accuracy in {int((R['nsclc'][R['nsclc'].setting == 'LOSO DM + oracle context'].groupby('sample').fraction.mean() > R['nsclc'][R['nsclc'].setting == 'within sample'].query("model == 'DM head'").groupby('sample').fraction.mean()).sum())} of 8 slides.

**Mouse brain (control).** The GBM pattern does not hold here, as expected for the control: cross-animal transfer without context ({pc(GS['brain']['LOSO'][0])}) is higher than within-section ({pc(GS['brain']['within'][0])}), the loss is {round(100 * (GS['brain']['within'][0] - GS['brain']['LOSO'][0]))} points (a gain), and the oracle context adds {round(100 * (GS['brain']['oracle'][0] - GS['brain']['LOSO'][0]))} points ({pc(GS['brain']['oracle'][0])}). Both within-section and leave-one-animal-out stay far below the ceiling, so the brain is high in transfer relative to within-section, not high in absolute terms.

## 3. Comparability diagnosis

Per slide (mean degree, ceiling, focal cells, mean number of labelled neighbors; GBM, NSCLC and brain; full table `comparability_per_slide.csv`): mean degree is 5.8 to 6.0 in all 16 sections (so the graphs are comparable), ceilings are 0.29 to 0.60 in GBM, 0.43 to 0.58 in NSCLC and 0.43 to 0.50 in brain, and the number of focal cells per section differs by two orders of magnitude (GBM 20,000 to 45,000, NSCLC 2,600 to 21,000, brain 1,400 to 1,600). Label mappings: GBM 11 types (OPC, astrocyte, endothelial, fibroblast, lymphoid, microglia, myeloid, neoplastic, neurons, oligodendrocyte, pericytes); NSCLC 9 types (B/plasma, T/NK, endothelial, epithelial, fibroblast, mast, myeloid, neutrophil, tumor; the five tumor clusters are one type); brain 10 types (Glut neuron, GABA neuron, other neuron, astrocyte-ependymal, oligodendrocyte, OPC, endothelial, mural/VLMC, microglia, other immune/OEC); mappings in `nsclc/nsclc_label_mapping.csv` and `brain/brain_label_mapping.csv`.

**Pooled within patient** (all slides of a patient trained together, each slide keeps its block holdout and ceiling; rule fixed in advance: substantial if the pooled DM head gains at least 15 points over within-slide for multi-slide patients). Fraction of the ceiling, DM head:

{md_table(pd.concat([pt['nsclc'], pt['brain']]).reset_index().assign(**{'within slide DM': lambda d: d['within slide DM (mean of slides)'].map(pc), 'pooled DM': lambda d: d['pooled within patient, DM head'].map(pc), 'pooled kNN': lambda d: d['pooled within patient, kNN regression'].map(pc), 'pooled ridge': lambda d: d['pooled within patient, ridge'].map(pc), 'pooled floor': lambda d: d['pooled within patient, subtype-mean floor'].map(pc), 'LOPO DM': lambda d: d['LOPO DM'].map(pc), 'LOPO + oracle': lambda d: d['LOPO DM + oracle context'].map(pc)}).rename(columns = {'group': 'patient/animal'}), ['dataset', 'patient/animal', 'n_slides', 'within slide DM', 'pooled DM', 'pooled kNN', 'pooled ridge', 'pooled floor', 'LOPO DM', 'LOPO + oracle'])}

Pooled minus within-slide for the multi-slide groups: NSCLC {', '.join('%s %+.1f' % (g, 100 * v) for g, v in (mn['pooled within patient, DM head'] - mn['within slide DM (mean of slides)']).items())} points; brain {', '.join('%s %+.1f' % (g, 100 * v) for g, v in (mb['pooled within patient, DM head'] - mb['within slide DM (mean of slides)']).items())} points. **The rise is not substantial** (largest {100 * max(((mn['pooled within patient, DM head'] - mn['within slide DM (mean of slides)']).max()), ((mb['pooled within patient, DM head'] - mb['within slide DM (mean of slides)']).max())):.1f} points against the 15-point rule), so the within-slide numbers are not explained by training-set size alone. Two further observations: in the brain the block holdout removes whole anatomical regions that the training sections of the same animal also lack, while the other animal's sections contain every region, which is why leave-one-animal-out beats within-section there; and the NSCLC slides with few myeloid cells (Lung9_Rep2 3,431, Lung12 2,622) have within-slide DM at 11% of the ceiling while Lung13 (21,122) reaches 47%, so size matters inside NSCLC even though pooling did not help.

""" + (f"""**Tests (c) and (d)** (run because pooling did not help; DM head, ceiling mean over slides; within slide and leave-one-patient/animal-out):

{md_table(cd.assign(**{c: cd[c].map(lambda x: '%.2f' % x if c in ('ceiling_mean',) else ('%.0f' % x if c == 'focal_cells' else pc(x))) for c in ['focal_cells', 'ceiling_mean', 'within sample fraction', 'LOSO DM fraction'] if c in cd.columns}), [c for c in ['dataset', 'variant', 'focal_cells', 'ceiling_mean', 'within sample fraction', 'LOSO DM fraction'] if c in cd.columns])}

""" if cd is not None else "**Tests (c) and (d):** still running when this report was assembled.\n") + (f"""**Reading (c) and (d).** NSCLC: with fibroblasts as the focal class the pattern is the same (ceiling {cd[cd.variant.str.contains('fibroblast')].ceiling_mean.iloc[0]:.2f}, within-slide DM {pc(cd[cd.variant.str.contains('fibroblast')]['within sample fraction'].iloc[0])}, leave-one-patient-out {pc(cd[cd.variant.str.contains('fibroblast')]['LOSO DM fraction'].iloc[0])}), and with the authors' 22 labels as the target the ceiling is unchanged ({cd[cd.dataset.eq('nsclc') & cd.variant.str.startswith('(d)')].ceiling_mean.iloc[0]:.2f} against {cd[cd.dataset.eq('nsclc') & cd.variant.str.startswith('baseline')].ceiling_mean.iloc[0]:.2f}), within-slide DM is {pc(cd[cd.dataset.eq('nsclc') & cd.variant.str.startswith('(d)')]['within sample fraction'].iloc[0])} against {pc(cd[cd.dataset.eq('nsclc') & cd.variant.str.startswith('baseline')]['within sample fraction'].iloc[0])} and leave-one-patient-out {pc(cd[cd.dataset.eq('nsclc') & cd.variant.str.startswith('(d)')]['LOSO DM fraction'].iloc[0])} against {pc(cd[cd.dataset.eq('nsclc') & cd.variant.str.startswith('baseline')]['LOSO DM fraction'].iloc[0])}: neither the focal class nor the coarse label set explains the weak NSCLC numbers. Brain: the taxonomy's class labels as the target (28 of the 34 classes occur in these four sections) give a slightly higher ceiling ({cd[cd.dataset.eq('brain') & cd.variant.str.startswith('(d)')].ceiling_mean.iloc[0]:.2f} against {cd[cd.dataset.eq('brain') & cd.variant.str.startswith('baseline')].ceiling_mean.iloc[0]:.2f}) and about the same DM numbers (within section {pc(cd[cd.dataset.eq('brain') & cd.variant.str.startswith('(d)')]['within sample fraction'].iloc[0])}, leave-one-animal-out {pc(cd[cd.dataset.eq('brain') & cd.variant.str.startswith('(d)')]['LOSO DM fraction'].iloc[0])}). The brain second focal class (the largest neuron subclass present in every section, L2/3 IT cortical glutamatergic neurons, 1,040 to 1,497 cells per section) has a ceiling of only {cd[cd.dataset.eq('brain') & cd.variant.str.contains('second')].ceiling_mean.iloc[0]:.2f}: the neighbor composition of these neurons is nearly the same for all of them, there is almost nothing beyond sampling noise to predict, and the fractions of that ceiling (about -250% to -360%) are not interpretable (R2 about -0.04 to -0.13). Only one alternative class per dataset was tested.
""" if cd is not None else "") + f"""
**Ring-distribution divergence.** Jensen-Shannon divergence (bits) between the mean ring compositions (annulus and ring, averaged) of each pair of samples, mean over pairs of samples of different patients: GBM {jsd.loc['GBM'].iloc[0]:.3f}, NSCLC {jsd.loc['nsclc'].iloc[0]:.3f}, brain {jsd.loc['brain'].iloc[0]:.3f}. Against the mean leave-one-patient-out loss (within-slide DM minus LOPO DM): GBM {jsd.loc['GBM', 'LOPO_loss']:.2f}, NSCLC {jsd.loc['nsclc', 'LOPO_loss']:.2f}, brain {jsd.loc['brain', 'LOPO_loss']:.2f}. The three datasets order the same way on both axes (brain lowest, GBM middle, NSCLC highest). Per held-out patient (figure `ring_js_vs_lopo_loss.png`, table `ring_js_vs_lopo_loss.csv`) the relation inside a dataset is weak: within GBM the loss ranges 0.22 to 0.60 at almost the same divergence (0.077 to 0.082). Three datasets give a coarse axis, not a fitted relation, and JS is computed on different label sets (9, 10 and 11 types).

## 4. Baselines (gain decomposition, same folds, ceilings and focal classes)
Within-sample and LOSO fraction of the ceiling (Spearman), mean over samples of the mean over repeats. Models: DM head (from the pipeline notebooks), MLP with MSE, multinomial head, Tangram-style mapping (Tangram objective re-implemented, 200 steps, mapping onto 5,000 training cells; NSCLC repeats 0 and 1 only), ridge, kNN, floor, and ENVI latent + ridge head run **spatial-only** (no public dissociated set was used: the dissociated input is a 20,000-cell subset of the training cells with positions removed; 2,000 training steps; repeat 0 for NSCLC and repeats 0 and 1 for brain; at most 100,000 spatial cells per fit, all training focal cells always kept: 61,000 to 100,000 spatial cells for NSCLC within-slide fits, 70,000 to 89,000 for the NSCLC leave-one-patient-out fits, whose cap had to be lowered to 70,000 and 60,000 on restarts after the process was killed for memory at 100,000 on the 17 GB laptop; 22,000 to 26,000 within section and 63,000 to 65,000 leave-one-animal-out for brain; seconds per fit are medians, one NSCLC fit took 3.7 hours under heavy machine load; the SNU21 run used 10,000 steps and about 25 minutes per fold). ENVI was run on fewer repeats and fewer steps than the other models and its numbers should be read as a lower bound.

**Mouse brain**

{bl_table('brain')}

**CosMx NSCLC**

{bl_table('nsclc')}

**GBM, SNU21 (earlier runs)**

{md_table(gb.reset_index().assign(w = lambda d: d['within fraction'].map(pc), l = lambda d: d['LOSO fraction'].map(lambda x: '' if pd.isna(x) else pc(x))), ['method', 'w', 'l']).replace('| w |', '| within sample |').replace('| l |', '| LOSO |') if gb is not None else ''}

{verdicts}

Combined figure: `external_baselines.png` (GBM SNU21, NSCLC, brain; within and LOSO bars per method).

Nicheformer embeddings with a DM head and LUNA-derived composition: not run (no GPU time was granted). Public dissociated sets for ENVI (Allen 10x for the brain regions, a public lung tumor atlas for NSCLC): not used; not attempted beyond the decision above.

## 5. Caveats
* Brain within-section training sets are about 1,100 focal cells; NSCLC slides have 2,600 to 21,000; GBM 20,000 and more. Pooling slides of a patient did not change the picture, but different focal-class sizes remain a confound across datasets.
* Brain labels are transferred taxonomy labels, NSCLC labels are the authors' own; the label sets, cell densities and neighbor-type numbers differ across datasets, so fractions of the ceiling are comparable in construction, not in difficulty.
* Tangram is a re-implementation of the objective, not the package; ENVI is spatial-only with few steps and repeats.
* The three-row summary averages over patients or animals; only 2 animals and 5 patients are available.
"""

bw = pd.read_csv("breast/results_breast_within.csv"); bi = pd.read_csv("breast/breast_section_info.csv").iloc[0]; bd = pd.read_csv("breast/results_breast_scffpe_distance.csv"); bf = pd.read_csv("breast/results_breast_scffpe_flags.csv").groupby("lam")[["flag_heldout_xenium", "flag_scffpe"]].mean(); dg = pd.read_csv("predictability_diagnostic.csv")
bwm = bw.groupby("model").fraction.agg(["mean", "min", "max"]); bws = bw.groupby("model").spearman.mean()
side = pd.DataFrame({"": ["within-sample DM", "leave one patient out, DM", "LOSO with oracle context"], "GBM (4 patients)": [fmt(GS["GBM"][k]) for k in ("within", "LOSO", "oracle")], "NSCLC (5 patients)": [fmt(GS["NSCLC"][k]) for k in ("within", "LOSO", "oracle")], "brain (2 animals)": [fmt(GS["brain"][k]) for k in ("within", "LOSO", "oracle")], "breast (1 section)": ["%s (%s to %s over 5 repeats)" % (pc(bwm.loc["DM head", "mean"]), pc(bwm.loc["DM head", "min"]), pc(bwm.loc["DM head", "max"])), "not possible (one section)", "not possible (one section)"]})
dgt = dg.copy(); dgt["median counts per focal cell"] = dgt.median_counts_per_focal_cell.map(lambda x: "%.0f" % x); dgt["marker genes"] = dgt.apply(lambda r: "%d (%s)" % (r.marker_genes, pc(r.marker_fraction)), axis = 1); dgt["within-sample DM"] = dgt.within_sample_DM.map(pc); dgt["panel genes"] = dgt.panel_genes
from scipy.stats import spearmanr
rho_m = spearmanr(dg.marker_fraction, dg.within_sample_DM).correlation; rho_c = spearmanr(dg.median_counts_per_focal_cell, dg.within_sample_DM).correlation
txt += f"""
## 6. Additions: breast (Janesick et al. 2023) and a predictability diagnostic

### 6.1 Breast, 10x Xenium Rep1 and scFFPE-seq
Notebook `breast/breast_pipeline.ipynb`, files `breast/results_breast_*.csv`, figure `breast/breast_summary.png`, mapping `breast/breast_label_mapping.csv`. Data: Xenium FFPE Human Breast Cancer Rep1 (167,780 cells, 313 genes; 10x CDN), the supervised labels of the paper (GEO GSE243280, 20 labels), scFFPE-seq of the same block (GEO GSE243275, GSM7782698, raw barcode matrix, cells called at 2,000 UMI or more: 17,983). Focal class myeloid (Macrophages_1 and _2, IRF7+ and LAMP3+ DCs; {int(bi.n_focal):,} cells, median {dg.set_index('dataset').loc['breast (Xenium Rep1)', 'median_counts_per_focal_cell']:.0f} panel transcripts per cell), 9 coarse types, edge cap {int(bi.cap_um)} um, mean degree {bi.mean_degree:.2f}, ceiling {bi.ceiling_mean:.2f}.

Within sample (block holdout, five repeats), fraction of the ceiling (Spearman): DM head {pc(bwm.loc['DM head', 'mean'])} ({bws.loc['DM head']:.2f}), ridge {pc(bwm.loc['ridge', 'mean'])} ({bws.loc['ridge']:.2f}), kNN {pc(bwm.loc['kNN regression', 'mean'])} ({bws.loc['kNN regression']:.2f}), subtype-mean floor {pc(bwm.loc['subtype-mean floor', 'mean'])}. The DM head leads ridge and kNN by 9 points here.

**Transfer to the scFFPE-seq cells.** The scFFPE barcodes have no public labels, so 1,692 myeloid cells were picked by label transfer from the Xenium cells (kNN in 30 principal components of the 313 genes, at least 60% myeloid neighbors; 1,339 Macrophages_1, 195 Macrophages_2, 131 IRF7+ DCs, 27 LAMP3+ DCs), which is circular for cell-type claims and only selects the cells. The DM head with the MMD term (lambda = 1) against the Xenium focal cells gives a Wasserstein-1 distance to the measured Xenium composition of {bd.set_index('model').loc['DM head, MMD lambda = 1', 'w1_within_matched_subtypes']:.3f} within matched (transferred) subtypes and {bd.set_index('model').loc['DM head, MMD lambda = 1', 'w1_all_cells']:.3f} over all cells (sd units), against {bd.set_index('model').loc['DM head, MMD lambda = 0', 'w1_within_matched_subtypes']:.3f} and {bd.set_index('model').loc['DM head, MMD lambda = 0', 'w1_all_cells']:.3f} without alignment, and the DM flag (threshold flagging 10% of validation cells) marks {pc(bf.loc[1.0, 'flag_scffpe'])} of the scFFPE myeloid cells with the alignment (held-out Xenium {pc(bf.loc[1.0, 'flag_heldout_xenium'])}) against {pc(bf.loc[0.0, 'flag_scffpe'])} without it. So alignment lowers the distance by about 0.05 and halves the flag rate, but 17% flagged against the 10% expected still says the scFFPE cells are out of distribution for a part of the population. Caveat: one section, one scFFPE sample, selection of myeloid cells by transfer, and no scFFPE labels to check subtypes.

**Datasets side by side**

{md_table(side)}

### 6.2 Predictability diagnostic
Median panel counts per focal cell, panel size, fraction of panel genes that are markers of the neighbor types (rule: at least 20% of a type's cells express the gene and its mean normalized expression is at least 2 times that of the other labelled cells; same rule everywhere; computed on up to 60,000 labelled cells per dataset), and the within-sample DM fraction (`predictability_diagnostic.csv`, `predictability_diagnostic.ipynb`):

{md_table(dgt, ['dataset', 'focal', 'samples', 'panel genes', 'median counts per focal cell', 'n_types', 'marker genes', 'within-sample DM'])}

**One sentence.** Within-sample accuracy follows the share of panel genes that mark the composition types (Spearman across the four datasets {rho_m:.1f}; GBM {pc(dg.set_index('dataset').loc['GBM (Xenium)', 'marker_fraction'])}, breast {pc(dg.set_index('dataset').loc['breast (Xenium Rep1)', 'marker_fraction'])}, brain {pc(dg.set_index('dataset').loc['brain (MERFISH)', 'marker_fraction'])}, NSCLC {pc(dg.set_index('dataset').loc['NSCLC (CosMx)', 'marker_fraction'])}) better than it follows the counts per cell ({rho_c:.1f}; breast has the fewest counts and the second-best accuracy), with the brain the one dataset off the line (its marker share ranks third, its accuracy last, and it has about 1,100 focal training cells per section). With four datasets this is a pattern to look at, not a result: the marker rule is data-driven, the label sets differ, and the focal classes differ.
"""

open("../../docs/notes/external.md", "w").write(txt); print("docs/notes/external.md", len(txt.split()), "words")
