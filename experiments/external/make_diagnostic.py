import sys; sys.path.insert(0, "../10_context")
from nbtools import build
cells = [
("md", """# Predictability diagnostic across GBM, NSCLC, brain and breast

For each dataset (focal class: myeloid in GBM, NSCLC and breast, microglia in brain): median transcript counts per focal cell (panel counts), panel size, the **fraction of panel genes that are markers of the neighbor (composition) types**, and the within-sample DM fraction of the ceiling. **Marker rule, the same everywhere** (data-driven, because no common marker list exists across panels): a gene is a marker of a neighbor type if at least 20% of that type's labelled cells have a nonzero count and its mean normalized expression (counts per 10,000 panel counts) in that type is at least 2 times its mean over all other labelled cells; the genes counted are those that are markers of at least one of the dataset's coarse neighbor types (11 GBM, 9 NSCLC, 10 brain, 9 breast), computed on up to 60,000 labelled cells per dataset pooled over its samples. Focal-cell counts are the cells that enter the DM head."""),
("code", """import sys; sys.path.insert(0, ".."); import os, json, numpy as np, pandas as pd, scipy.sparse as sp
from sections import _nsclc_coarse, _brain_coarse
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
def markers(X, code, K, genes, seed = 0, n_max = 60000, det_min = 0.20, fc_min = 2.0):
    rng = np.random.default_rng(seed); lab = np.where(code >= 0)[0]; lab = rng.choice(lab, min(n_max, len(lab)), replace = False); X = X[lab].tocsr().astype(np.float32); c = code[lab]; tot = np.asarray(X.sum(1)).ravel(); Xn = sp.diags(1e4 / np.maximum(tot, 1)) @ X; Xb = (X > 0).astype(np.float32); is_m = np.zeros(X.shape[1], bool); per = {}
    allsum = np.asarray(Xn.sum(0)).ravel(); n_all = len(c)
    for k in range(K):
        mk = c == k
        if mk.sum() < 30: continue
        mean_k = np.asarray(Xn[mk].sum(0)).ravel() / mk.sum(); rest = (allsum - mean_k * mk.sum()) / max(n_all - mk.sum(), 1); det = np.asarray(Xb[mk].sum(0)).ravel() / mk.sum(); hit = (det >= det_min) & (mean_k >= fc_min * np.maximum(rest, 1e-6)); is_m |= hit; per[k] = int(hit.sum())
    return is_m, per
rows = []
# ---- GBM
P_ = "../../notebook_data/patients/"; TF = json.load(open("../../results/type_frequencies_raw.json")); Xs, cs, med = [], [], []; within = []; r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv").groupby(["unseen", "model"]).fraction.mean()
for p in ["SNU18", "SNU21", "SNU25", "SNU33"]:
    d = P_ + p + "/step10/"; C = sp.load_npz(d + "all_counts.npz").tocsr(); tot = np.load(d + "all_total.npy"); obs = pd.read_csv(d + "all_obs.csv"); code = np.array([TF["types"].index(t) if t in TF["types"] else -1 for t in obs.major]); Xs.append(C); cs.append(code); med.append(tot[obs.is_myeloid.values == 1]); within.append(r1.loc[(p, "DM, within patient")])
X = sp.vstack(Xs).tocsr(); code = np.concatenate(cs); is_m, per = markers(X, code, len(TF["types"]), None)
rows.append(dict(dataset = "GBM (Xenium)", focal = "myeloid", panel_genes = X.shape[1], median_counts_per_focal_cell = float(np.median(np.concatenate(med))), marker_genes = int(is_m.sum()), within_sample_DM = float(np.mean(within)), n_types = len(TF["types"]), samples = 4))
# ---- NSCLC
SAMPLES = ["Lung5_Rep1", "Lung5_Rep2", "Lung5_Rep3", "Lung6", "Lung9_Rep1", "Lung9_Rep2", "Lung12", "Lung13"]; TN = ["B/plasma", "T/NK", "endothelial", "epithelial", "fibroblast", "mast", "myeloid", "neutrophil", "tumor"]; Xs, cs, med = [], [], []
for s in SAMPLES:
    o = pd.read_csv("nsclc/data/%s/obs.csv" % s); C = sp.load_npz("nsclc/data/%s/counts.npz" % s).tocsr(); Xs.append(C); cs.append(np.array([TN.index(_nsclc_coarse(t)) if t != "unlabeled" and _nsclc_coarse(t) else -1 for t in o.cell_type])); fm = o.cell_type.isin(("macrophage", "monocyte", "mDC", "pDC")).values; med.append(np.asarray(C[np.where(fm)[0]].sum(1)).ravel())
X = sp.vstack(Xs).tocsr(); code = np.concatenate(cs); is_m, per = markers(X, code, len(TN), None); w = pd.read_csv("nsclc/results_nsclc_all.csv"); w = w[(w.setting == "within sample") & (w.model == "DM head")].groupby("sample").fraction.mean()
rows.append(dict(dataset = "NSCLC (CosMx)", focal = "myeloid", panel_genes = X.shape[1], median_counts_per_focal_cell = float(np.median(np.concatenate(med))), marker_genes = int(is_m.sum()), within_sample_DM = float(w.mean()), n_types = len(TN), samples = 8))
# ---- brain
cells_b = pd.read_csv("brain/data/brain4_cells.csv"); rows_ = pd.read_csv("brain/data/brain4_count_rows.csv").cell_label.values; Xb = sp.load_npz("brain/data/brain4_counts.npz").tocsr(); cells_b = cells_b.set_index("cell_label").loc[rows_].reset_index(); coarse = [_brain_coarse(r) for r in cells_b[["class", "subclass"]].to_dict("records")]; TB = sorted(set(coarse)); code = np.array([TB.index(c) for c in coarse]); fm = cells_b.subclass.str.contains("Microglia").values
is_m, per = markers(Xb, code, len(TB), None); w = pd.read_csv("brain/results_brain_all.csv"); w = w[(w.setting == "within sample") & (w.model == "DM head")].groupby("sample").fraction.mean()
rows.append(dict(dataset = "brain (MERFISH)", focal = "microglia", panel_genes = Xb.shape[1], median_counts_per_focal_cell = float(np.median(np.asarray(Xb[np.where(fm)[0]].sum(1)).ravel())), marker_genes = int(is_m.sum()), within_sample_DM = float(w.mean()), n_types = len(TB), samples = 4))
# ---- breast
if os.path.exists("breast/results_breast_within.csv"):
    import scanpy as sc
    xa = sc.read_10x_h5("breast/data/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5", gex_only = False); xa = xa[:, xa.var.feature_types == "Gene Expression"].copy(); cl = pd.read_csv("breast/data/Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz"); lab = pd.read_csv("breast/data/GSM7780153_Xenium_R1_Fig1-5_supervised.csv.gz"); cl["cell_id"] = cl.cell_id.astype(str); lab["Barcode"] = lab.Barcode.astype(int).astype(str); cl = cl.merge(lab.rename(columns = {"Barcode": "cell_id", "Cluster": "label"}), on = "cell_id", how = "left")
    CO = {"Invasive_Tumor": "invasive tumor", "Prolif_Invasive_Tumor": "invasive tumor", "DCIS_1": "DCIS", "DCIS_2": "DCIS", "Myoepi_ACTA2+": "myoepithelial", "Myoepi_KRT15+": "myoepithelial", "Stromal": "stromal", "Perivascular-Like": "stromal", "Endothelial": "endothelial", "CD4+_T_Cells": "T cells", "CD8+_T_Cells": "T cells", "B_Cells": "B cells", "Macrophages_1": "myeloid", "Macrophages_2": "myeloid", "IRF7+_DCs": "myeloid", "LAMP3+_DCs": "myeloid", "Mast_Cells": "mast"}; TY = sorted(set(CO.values())); code = np.array([TY.index(CO[l]) if l in CO else -1 for l in cl.label]); fm = cl.label.isin(("Macrophages_1", "Macrophages_2", "IRF7+_DCs", "LAMP3+_DCs")).values
    Xx = xa.X.tocsr(); is_m, per = markers(Xx, code, len(TY), None); w = pd.read_csv("breast/results_breast_within.csv"); w = w[w.model == "DM head"].fraction.mean()
    rows.append(dict(dataset = "breast (Xenium Rep1)", focal = "myeloid", panel_genes = Xx.shape[1], median_counts_per_focal_cell = float(np.median(np.asarray(Xx[np.where(fm)[0]].sum(1)).ravel())), marker_genes = int(is_m.sum()), within_sample_DM = float(w), n_types = len(TY), samples = 1))
T = pd.DataFrame(rows); T["marker_fraction"] = T.marker_genes / T.panel_genes; T = T[["dataset", "focal", "samples", "panel_genes", "median_counts_per_focal_cell", "n_types", "marker_genes", "marker_fraction", "within_sample_DM"]]; T.to_csv("predictability_diagnostic.csv", index = False); print(T.round(3).to_string(index = False))"""),
]
build("predictability_diagnostic.ipynb", cells)
