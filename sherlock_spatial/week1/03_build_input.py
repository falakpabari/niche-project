"""Week 1, step 3: build the spatial SHERLOCK input from myeloid cells of all 7 sections (nothing is masked or filtered by gene here; masks are stored).
Output: work/spatial_input_myeloid.h5ad (not tracked) + small tables in results/spatial_input."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from spatialkit.graphs import build_graph
from spatialkit.composition import neighbor_composition
from spatialkit.holdout import holdout_block

NT = Path("/mnt/disks/gse311112/niche_transfer"); H5 = NT / "intermediate/h5ad"; HASH = "3baad046"
SECTIONS = ["S1", "S2", "S5", "S6", "SNU21", "S34", "SNU33"]; MYELOID = {"myeloid", "microglia"}
THR = 0.10; Q = 0.10; MIN_STRATUM = 20
OUT = HERE / "results/spatial_input"; OUT.mkdir(parents=True, exist_ok=True)

adatas = {s: ad.read_h5ad(H5 / f"{s}_{HASH}.h5ad") for s in SECTIONS}
types = sorted(set(pd.concat([a.obs["major"].astype(str) for a in adatas.values()])) - {"unlabeled", "nan"}); tix = {t: i for i, t in enumerate(types)}; nt = len(types)
non_my = [t for t in types if t not in MYELOID]; nm_idx = [tix[t] for t in non_my]
panel = list(adatas[SECTIONS[0]].var_names)
pn = pd.read_csv(NT / "TSKGA/Fig5/scRef_xeniumPanel.csv", index_col=0)
my63 = sorted(pn[pn["celltype"].str.contains("Mg|Mac|Monocyte|DC|Granulocyte", regex=True)].index); assert len(my63) == 63 and set(my63) <= set(panel)
mask285 = [g for g in panel if g not in set(my63)]; assert len(mask285) == 285

# ---------- per-section: graph, composition, cells
parts, Fs, Xs = [], [], []
for s in SECTIONS:
    a = adatas[s]; o = a.obs; xy = np.c_[o["x_centroid"].values, o["y_centroid"].values]
    lab = np.array([tix.get(str(m), -1) for m in o["major"]]); A, D = build_graph(xy, "delaunay_50")
    my = np.where(o["is_myeloid"].values)[0]; F, deg = neighbor_composition(A, lab, nt, cells=my, mode="exclude")
    keep = deg > 0; my = my[keep]; F = F[keep]
    d = o.iloc[my][["celltype", "major", "patient", "section"]].copy(); d.index = [f"{s}:{c}" for c in o.index[my]]; d["cell"] = o.index[my].values
    d["deg"] = deg[keep]; d["x"] = xy[my, 0]; d["y"] = xy[my, 1]
    parts.append(d); Fs.append(F); Xs.append(a.layers["counts"][my].tocsr() if sp.issparse(a.layers["counts"]) else sp.csr_matrix(a.layers["counts"][my]))
    print(s, len(my), "myeloid cells with >=1 annotated neighbor", flush=True)
M = pd.concat(parts); F = np.vstack(Fs); X = sp.vstack(Xs).tocsr()
M["nonmy_frac"] = F[:, nm_idx].sum(1)
cn = pd.read_parquet(NT / "intermediate/niches/consensus_niches_afea06ee.parquet", columns=["section", "cell", "af"]).drop_duplicates(["section", "cell"])
M = M.reset_index().merge(cn, on=["section", "cell"], how="left").set_index("index"); M["af"] = M["af"].fillna("NA").astype(str); M.index.name = None
M["celltype"] = M["celltype"].astype(str); M["major"] = M["major"].astype(str)

# ---------- perturbation descriptor: non-myeloid neighbor-type fractions; version-1 label = two most abundant types present (>= THR)
Fn = F[:, nm_idx]
def pair_label(r):
    pres = sorted([(r[i], non_my[i]) for i in range(len(non_my)) if r[i] >= THR], key=lambda z: -z[0])
    return "none" if not pres else pres[0][1] if len(pres) == 1 else "+".join(sorted([pres[0][1], pres[1][1]]))
M["pair_label"] = [pair_label(r) for r in Fn]
cnt = M.groupby(["pair_label", "patient"]).size().unstack(1).fillna(0)
supported = set(cnt.index[(cnt >= 200).sum(1) >= 3]) - {"none"}; M["label_supported"] = M["pair_label"].isin(supported)

# ---------- controls under both definitions (stratified patient x af x subtype; plus patient-wide versions)
fcols = [f"f_{t}" for t in non_my];
for j, t in enumerate(non_my): M[f"f_{t}"] = Fn[:, j]
pat_mean = M.groupby("patient")[fcols].mean(); M["dist_avg"] = np.abs(M[fcols].values - pat_mean.loc[M["patient"]].values).sum(1)
M["stratum"] = M["patient"] + "|" + M["af"] + "|" + M["celltype"]
def q_flag(g, col): return (g[col] <= np.quantile(g[col], Q)) if len(g) >= MIN_STRATUM else pd.Series(False, index=g.index)
for name, col in (("lowfrac", "nonmy_frac"), ("avgcomp", "dist_avg")):
    M[f"ctrl_{name}"] = M.groupby("stratum", group_keys=False).apply(lambda g, c=col: q_flag(g, c)).reindex(M.index).values
    M[f"ctrl_{name}_patient"] = M.groupby("patient", group_keys=False).apply(lambda g, c=col: g[c] <= np.quantile(g[c], Q)).reindex(M.index).values
M = M.drop(columns=["stratum"])
for name in ("lowfrac", "avgcomp"):    # SHERLOCK-style label columns: controls 'NTC'; other cells keep the version-1 label if supported, else 'drop' (not used)
    lab = np.where(M[f"ctrl_{name}"], "NTC", np.where(M["label_supported"], M["pair_label"], "drop")); M[f"pert_{name}"] = lab

# ---------- spillover gene masks (stored, not applied)
def log_cp10k(Xc): tot = np.asarray(Xc.sum(1)).ravel(); Xc = sp.diags(1e4 / np.maximum(tot, 1)) @ Xc; return Xc.log1p()
rng = np.random.default_rng(0)
allX, allmajor = [], []
for s in SECTIONS:
    a = adatas[s]; idx = np.arange(a.n_obs); idx = rng.choice(idx, min(len(idx), 25000), replace=False)
    Xc = a.layers["counts"][idx]; Xc = Xc.tocsr() if sp.issparse(Xc) else sp.csr_matrix(Xc); allX.append(log_cp10k(Xc)); allmajor += list(a.obs["major"].astype(str).values[idx])
Xall = sp.vstack(allX).tocsr(); allmajor = np.array(allmajor); is_my = np.isin(allmajor, list(MYELOID))
def stats(m): sub = Xall[m]; return np.asarray(sub.mean(0)).ravel(), np.asarray((sub > 0).mean(0)).ravel()
mu_my, det_my = stats(is_my); cand = np.array([g not in set(my63) for g in panel]); top10 = {}
for t in non_my:
    mu, det = stats(allmajor == t); score = np.where(cand & (det >= 0.2), mu - mu_my, -np.inf); top10[t] = [panel[j] for j in np.argsort(-score)[:10]]
union = sorted({g for v in top10.values() for g in v})
pd.DataFrame([(t, i + 1, g) for t, v in top10.items() for i, g in enumerate(v)], columns=["neighbor_type", "rank", "gene"]).to_csv(OUT / "spillover_top10_markers_per_type.csv", index=False)
pd.Series(mask285, name="gene").to_csv(OUT / "spillover_full_285_genes.csv", index=False); pd.Series(my63, name="gene").to_csv(OUT / "myeloid_state_63_genes.csv", index=False)
print("top-10 union:", len(union), "genes; full mask:", len(mask285), flush=True)

# ---------- spatial-block holdouts on SNU21 myeloid cells (same helper and settings as 4480: 5x5 grid, 20%, seed 0, repeats 0-4)
sn = (M["section"] == "SNU21").values; xy_sn = M.loc[sn, ["x", "y"]].values
for rep in range(5):
    h = np.zeros(len(M), bool); h[sn] = holdout_block(xy_sn, rep, grid=5, fraction=0.2, seed=0); M[f"holdout_block_rep{rep}"] = h

# ---------- assemble AnnData
var = pd.DataFrame(index=panel); var["myeloid_state_63"] = var.index.isin(my63); var["spill_285"] = var.index.isin(mask285); var["spill_top10_union"] = var.index.isin(union)
adata = ad.AnnData(X=X, obs=M.drop(columns=["cell"]).copy(), var=var); adata.obs["cell_id"] = M["cell"].values
adata.obsm["spatial"] = M[["x", "y"]].values; adata.obsm["neighbor_fractions"] = F
adata.uns["neighbor_types"] = np.array(types); adata.uns["pair_presence_threshold"] = THR; adata.uns["control_quantile"] = Q
adata.uns["spillover_top10"] = {t: np.array(v) for t, v in top10.items()}; adata.uns["spillover_full_285"] = np.array(mask285)
adata.uns["description"] = ("Myeloid cells (myeloid+microglia) with >=1 annotated Delaunay-50 neighbor, 7 sections. X = raw counts, 348 genes. obsm['neighbor_fractions'] = fractions of annotated neighbors per type (columns = uns['neighbor_types']); "
                            "pert_lowfrac / pert_avgcomp = SHERLOCK-style labels (control 'NTC', version-1 pair label A+B, or 'drop'). Spillover masks are stored in var and uns and are NOT applied.")
adata.write_h5ad(HERE / "work/spatial_input_myeloid.h5ad"); print(adata, flush=True)

# ---------- summary tables
summ = {"n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars), "cells_per_patient": M["patient"].value_counts().to_dict(), "supported_labels": sorted(supported),
        "n_supported_pair_labels": int(sum("+" in l for l in supported)), "controls": {k: int(M[k].sum()) for k in M.columns if k.startswith("ctrl_")},
        "perturbed_cells_lowfrac": int(((M["pert_lowfrac"] != "NTC") & (M["pert_lowfrac"] != "drop")).sum()), "perturbed_cells_avgcomp": int(((M["pert_avgcomp"] != "NTC") & (M["pert_avgcomp"] != "drop")).sum()),
        "SNU21": {"cells": int(sn.sum()), "holdout_frac_rep0": float(M.loc[sn, "holdout_block_rep0"].mean()), "labels": M.loc[sn & (M["pert_lowfrac"] != "drop"), "pert_lowfrac"].value_counts().to_dict()}}
json.dump(summ, open(OUT / "build_summary.json", "w"), indent=1, default=str); print(json.dumps(summ, indent=1, default=str)[:3500], flush=True); print("DONE", flush=True)
