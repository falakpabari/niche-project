"""Week 1, step 1: interim-report EDA for the SHERLOCK spatial project.
Reads only the per-section h5ad files from niche_transfer (read-only) and writes small tables and figures into sherlock_spatial/results/eda and figures."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent.parent            # sherlock_spatial/
sys.path.insert(0, str(HERE))
from spatialkit.graphs import build_graph, graph_stats
from spatialkit.composition import neighbor_composition

NT = Path("/mnt/disks/gse311112/niche_transfer")
H5 = NT / "intermediate/h5ad"
HASH = "3baad046"
SECTIONS = ["S1", "S2", "S5", "S6", "SNU21", "S34", "SNU33"]
OUT = HERE / "results/eda"; OUT.mkdir(parents=True, exist_ok=True); FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
MYELOID = {"myeloid", "microglia"}
THRS = [0.1, 0.2, 0.3]
Q = 0.10                                                   # control quantile

# ---------- load sections
obs_all, comp_all = [], []
adatas = {}
for s in SECTIONS:
    a = ad.read_h5ad(H5 / f"{s}_{HASH}.h5ad"); adatas[s] = a
    print(s, a.shape, flush=True)
types = sorted(set(pd.concat([a.obs["major"].astype(str) for a in adatas.values()])) - {"unlabeled", "nan"})
tix = {t: i for i, t in enumerate(types)}; nt = len(types)
non_my = [t for t in types if t not in MYELOID]; nm_idx = [tix[t] for t in non_my]
print("types", types, flush=True)

rows_stats = []
for s in SECTIONS:
    a = adatas[s]; o = a.obs.copy()
    xy = np.c_[o["x_centroid"].values, o["y_centroid"].values]
    lab = np.array([tix.get(str(m), -1) for m in o["major"]])
    A, D = build_graph(xy, "delaunay_50"); st = graph_stats(A, D)
    my = np.where(o["is_myeloid"].values)[0]
    F, deg = neighbor_composition(A, lab, nt, cells=my, mode="exclude")
    d = o.iloc[my][["celltype", "major", "patient", "section"]].copy(); d["cell"] = o.index[my]
    d["deg"] = deg; d["x"] = xy[my, 0]; d["y"] = xy[my, 1]
    for t in types: d["f_" + t] = F[:, tix[t]]
    d["nonmy_frac"] = F[:, nm_idx].sum(1)
    obs_all.append(d)
    rows_stats.append(dict(section=s, patient=o["patient"].iloc[0], n_cells=len(o), n_myeloid=len(my), n_myeloid_with_neighbor=int((deg > 0).sum()), **st))
    print(s, "graph", {k: round(v, 3) for k, v in st.items()}, flush=True)
M = pd.concat(obs_all, ignore_index=True)
pd.DataFrame(rows_stats).to_csv(OUT / "section_summary.csv", index=False)

# anatomical region (af) from the 4480 consensus-niche table, joined by (section, cell)
cn = pd.read_parquet(NT / "intermediate/niches/consensus_niches_afea06ee.parquet", columns=["section", "cell", "af"]).drop_duplicates(["section", "cell"])
M = M.merge(cn, on=["section", "cell"], how="left"); M["af"] = M["af"].fillna("NA").astype(str)
print("af coverage among myeloid cells: %.3f" % (M["af"] != "NA").mean(), M["af"].value_counts().to_dict(), flush=True)

# ---------- (a) cells per type per patient
allobs = pd.concat([adatas[s].obs[["major", "patient", "section"]] for s in SECTIONS])
ct = allobs.groupby(["patient", "major"]).size().unstack(0).fillna(0).astype(int); ct.to_csv(OUT / "cells_per_type_per_patient.csv")
allobs.groupby(["section", "major"]).size().unstack(0).fillna(0).astype(int).to_csv(OUT / "cells_per_type_per_section.csv")
M.groupby(["patient", "celltype"]).size().unstack(0).fillna(0).astype(int).to_csv(OUT / "myeloid_subtype_per_patient.csv")
fig, ax = plt.subplots(figsize=(8, 4)); (ct / ct.sum()).T.plot.bar(stacked=True, ax=ax, width=.8, legend=False); ax.set_ylabel("fraction of cells"); ax.set_title("Cell types per patient (authors' major annotation)")
ax.legend(ct.index, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7); plt.tight_layout(); plt.savefig(FIG / "eda_cells_per_type_per_patient.png", dpi=150); plt.close()

# ---------- (b) neighbor-fraction distributions (Delaunay-50, myeloid cells with >=1 annotated neighbor)
Mv = M[M["deg"] > 0].copy()
qs = [0.05, 0.25, 0.5, 0.75, 0.95]
dist = []
for t in non_my + ["nonmy_frac"]:
    col = "f_" + t if t != "nonmy_frac" else t
    for p, g in list(Mv.groupby("patient")) + [("all", Mv)]:
        v = g[col].values; dist.append(dict(neighbor_type=t, patient=p, n=len(v), mean=v.mean(), frac_zero=(v == 0).mean(), **{f"q{int(q*100)}": np.quantile(v, q) for q in qs}))
pd.DataFrame(dist).to_csv(OUT / "neighbor_fraction_distributions.csv", index=False)
top = Mv[["f_" + t for t in non_my]].mean().sort_values(ascending=False).index[:8]
fig, axs = plt.subplots(2, 4, figsize=(14, 6))
for ax, c in zip(axs.ravel(), top):
    for p, g in Mv.groupby("patient"): ax.hist(g[c], bins=30, range=(0, 1), histtype="step", density=True, label=p)
    ax.set_title(c[2:]); ax.set_yscale("log")
axs[0, 0].legend(fontsize=7); fig.suptitle("Neighbor-type fractions of myeloid cells (Delaunay-50, of annotated neighbors)"); plt.tight_layout(); plt.savefig(FIG / "eda_neighbor_fractions.png", dpi=150); plt.close()

# ---------- (c) pair labels and support
def pair_label(F, names, thr):
    out = []
    for r in F:
        pres = [(r[i], names[i]) for i in range(len(names)) if r[i] >= thr]; pres.sort(key=lambda x: -x[0])
        out.append("none" if not pres else pres[0][1] if len(pres) == 1 else "+".join(sorted([pres[0][1], pres[1][1]])))
    return np.array(out)
Fn = Mv[["f_" + t for t in non_my]].values
pair_tabs = []
for thr in THRS:
    lab = pair_label(Fn, non_my, thr); Mv[f"pair_{thr}"] = lab
    tab = Mv.groupby([f"pair_{thr}", "patient"]).size().unstack(1).fillna(0).astype(int)
    tab["n_patients_ge200"] = (tab[[c for c in tab.columns if c != "n_patients_ge200"]] >= 200).sum(1)
    tab["supported"] = tab["n_patients_ge200"] >= 3; tab["threshold"] = thr; tab.index.name = "label"
    pair_tabs.append(tab.reset_index())
    two = tab[tab.index.str.contains(r"\+")]
    print(f"thr {thr}: {int(two.supported.sum())} of {len(two)} two-type pairs supported (>=200 cells in >=3 patients); single/none labels: {int((~tab.index.str.contains(r'[+]')).sum())}", flush=True)
pd.concat(pair_tabs).to_csv(OUT / "neighbor_pair_support.csv", index=False)

# ---------- (d) control counts under both definitions, stratified
fcols = ["f_" + t for t in non_my]
pat_mean = Mv.groupby("patient")[fcols].mean()
Mv["dist_avg"] = np.abs(Mv[fcols].values - pat_mean.loc[Mv["patient"]].values).sum(1)
Mv["stratum"] = Mv["patient"] + "|" + Mv["af"] + "|" + Mv["celltype"].astype(str)
def pick(g, col):
    if len(g) < 20: return pd.Series(False, index=g.index)
    return g[col] <= np.quantile(g[col], Q)
Mv["ctrl_lowfrac"] = Mv.groupby("stratum", group_keys=False).apply(lambda g: pick(g, "nonmy_frac"))
Mv["ctrl_avgcomp"] = Mv.groupby("stratum", group_keys=False).apply(lambda g: pick(g, "dist_avg"))
Mv["ctrl_lowfrac_patient"] = Mv.groupby("patient", group_keys=False).apply(lambda g: g["nonmy_frac"] <= np.quantile(g["nonmy_frac"], Q))
Mv["ctrl_avgcomp_patient"] = Mv.groupby("patient", group_keys=False).apply(lambda g: g["dist_avg"] <= np.quantile(g["dist_avg"], Q))
strat = Mv.groupby(["patient", "af", "celltype"]).agg(n_cells=("cell", "size"), n_ctrl_lowfrac=("ctrl_lowfrac", "sum"), n_ctrl_avgcomp=("ctrl_avgcomp", "sum"),
                                                      overlap=("ctrl_lowfrac", lambda s: 0)).drop(columns="overlap").reset_index()
both = Mv.groupby(["patient", "af", "celltype"]).apply(lambda g: int((g.ctrl_lowfrac & g.ctrl_avgcomp).sum())).rename("n_ctrl_both").reset_index()
strat = strat.merge(both, on=["patient", "af", "celltype"]); strat.to_csv(OUT / "control_counts_by_stratum.csv", index=False)
summ = Mv.groupby("patient").agg(n_myeloid=("cell", "size"), lowfrac_stratified=("ctrl_lowfrac", "sum"), avgcomp_stratified=("ctrl_avgcomp", "sum"),
                                 lowfrac_patientwide=("ctrl_lowfrac_patient", "sum"), avgcomp_patientwide=("ctrl_avgcomp_patient", "sum")).reset_index()
ov = Mv.groupby("patient").apply(lambda g: (g.ctrl_lowfrac_patient & g.ctrl_avgcomp_patient).sum() / max(g.ctrl_lowfrac_patient.sum(), 1)).rename("frac_of_lowfrac_that_is_also_avgcomp").reset_index()
summ = summ.merge(ov, on="patient"); summ.to_csv(OUT / "control_counts_by_patient.csv", index=False)
big = strat[strat.n_cells >= 20]
print(summ.to_string(), flush=True)
print("strata (patient x af x subtype) with >=20 cells:", len(big), "of", len(strat), "| with >=20 controls lowfrac:", int((big.n_ctrl_lowfrac >= 20).sum()), "avgcomp:", int((big.n_ctrl_avgcomp >= 20).sum()), flush=True)
# where do the low-nonmyeloid-fraction controls sit?
Mv.groupby("af").agg(n=("cell", "size"), mean_nonmy=("nonmy_frac", "mean"), ctrl_lowfrac_patientwide=("ctrl_lowfrac_patient", "mean"), ctrl_avgcomp_patientwide=("ctrl_avgcomp_patient", "mean")).to_csv(OUT / "control_region_enrichment.csv")

# ---------- (e) ligand-receptor coverage of the panel (CellChatDB human)
import rdata
db = rdata.read_rda(str(HERE / "work/CellChatDB.human.rda"))["CellChatDB.human"]
inter, cplx = db["interaction"], db["complex"]
subs = {str(k): [str(x) for x in r if str(x) != ""] for k, r in cplx.iterrows()}
def units(name): name = str(name); return subs.get(name, [name])
panel = set(adatas[SECTIONS[0]].var_names)
Xm = []  # fraction of myeloid cells expressing each gene (counts>0)
expr = pd.Series(0.0, index=adatas[SECTIONS[0]].var_names); nmy = 0
for s in SECTIONS:
    a = adatas[s]; m = a.obs["is_myeloid"].values
    X = a.layers["counts"][m]; X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
    expr += np.asarray((X > 0).sum(0)).ravel(); nmy += int(m.sum())
expr = expr / nmy; expr.to_csv(OUT / "myeloid_detection_fraction_per_gene.csv", header=["frac_myeloid_cells_detected"])
recs = []
for name, r in inter.iterrows():
    lu, ru = units(r["ligand"]), units(r["receptor"])
    lp, rp = all(g in panel for g in lu), all(g in panel for g in ru)
    recs.append(dict(interaction=str(r["interaction_name"]), ligand=str(r["ligand"]), receptor=str(r["receptor"]), annotation=str(r["annotation"]), pathway=str(r["pathway_name"]),
                     ligand_in_panel=lp, receptor_in_panel=rp, both_in_panel=lp and rp,
                     receptor_myeloid_frac=min(expr.get(g, 0) for g in ru) if rp else np.nan,
                     ligand_myeloid_frac=min(expr.get(g, 0) for g in lu) if lp else np.nan))
lr = pd.DataFrame(recs); lr.to_csv(OUT / "cellchatdb_panel_coverage_all_interactions.csv", index=False)
cov = lr[lr.both_in_panel]; cov.to_csv(OUT / "cellchatdb_cognate_pairs_in_panel.csv", index=False)
res = dict(n_interactions_cellchatdb_human=len(lr), n_ligand_in_panel=int(lr.ligand_in_panel.sum()), n_receptor_in_panel=int(lr.receptor_in_panel.sum()), n_cognate_pairs_both_in_panel=len(cov),
           n_unique_ligands=cov.ligand.nunique(), n_unique_receptors=cov.receptor.nunique(), by_annotation=cov.annotation.value_counts().to_dict())
for thr in (0.05, 0.10):
    sel = cov[cov.receptor_myeloid_frac >= thr]; res[f"pairs_with_myeloid_receptor_ge{int(thr*100)}pct"] = len(sel); res[f"unique_myeloid_receptors_ge{int(thr*100)}pct"] = int(sel.receptor.nunique())
res["panel_size"] = len(panel); json.dump(res, open(OUT / "lr_coverage_summary.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str), flush=True)
cov[cov.receptor_myeloid_frac >= 0.10].sort_values("receptor_myeloid_frac", ascending=False).head(40).to_csv(OUT / "cellchatdb_myeloid_receptor_pairs_top40.csv", index=False)

# ---------- (f) myeloid-state gene coverage (TSKGA scRef_xeniumPanel.csv)
pn = pd.read_csv(NT / "TSKGA/Fig5/scRef_xeniumPanel.csv", index_col=0)
state = pn[pn["celltype"].str.contains("Mg|Mac|Monocyte|DC|Granulocyte", regex=True)][["celltype", "major_celltype"]].copy()
state["in_h5ad_panel"] = [g in panel for g in state.index]; state["frac_myeloid_cells_detected"] = [expr.get(g, np.nan) for g in state.index]
state.index.name = "gene"; state.sort_values(["celltype", "gene"]).to_csv(OUT / "myeloid_state_genes_63.csv")
print("myeloid-state genes:", len(state), "in panel:", int(state.in_h5ad_panel.sum()), state.celltype.value_counts().to_dict(), flush=True)
print("genes:", " ".join(sorted(state.index)), flush=True)
print("DONE", flush=True)
