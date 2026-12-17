"""Rebuild the per-section dictionaries of the external pipelines (identical code paths to brain/make_brain.py and nsclc/make_nsclc.py) and cache them, so the baseline notebooks and the ENVI script use the same folds, ceilings and focal cells."""
import os, pickle, numpy as np, pandas as pd, scipy.sparse as sp
from ext_lib import *
HERE = os.path.dirname(os.path.abspath(__file__))
def _brain_coarse(r):
    c, s = r["class"], r["subclass"]
    if "Glut" in c: return "Glut neuron"
    if "GABA" in c: return "GABA neuron"
    if "Dopa" in c or "Sero" in c: return "other neuron"
    if "Astro" in c: return "astrocyte-ependymal"
    if "OPC-Oligo" in c: return "OPC" if "OPC" in s else "oligodendrocyte"
    if "Vascular" in c: return "endothelial" if "Endo" in s else "mural/VLMC"
    if "Immune" in c: return "microglia" if "Microglia" in s else "other immune/OEC"
    return "other immune/OEC"
def load_brain():
    f = os.path.join(HERE, "brain", "sections.pkl")
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    D = os.path.join(HERE, "brain", "data") + "/"; cells = pd.read_csv(D + "brain4_cells.csv"); rows_ = pd.read_csv(D + "brain4_count_rows.csv").cell_label.values; X = sp.load_npz(D + "brain4_counts.npz").tocsr(); cells = cells.set_index("cell_label").loc[rows_].reset_index()
    tot = np.asarray(X.sum(1)).ravel(); Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ X).tocsr(); cells["coarse"] = [_brain_coarse(r) for r in cells[["class", "subclass"]].to_dict("records")]; TYPES = sorted(cells.coarse.unique()); K = len(TYPES)
    cells["code"] = cells.coarse.map({t: i for i, t in enumerate(TYPES)}); cells["xum"] = cells.x * 1000; cells["yum"] = cells.y * 1000; SECS = ["Zhuang-ABCA-1.078", "Zhuang-ABCA-1.092", "Zhuang-ABCA-2.036", "Zhuang-ABCA-2.044"]
    cap, _, _ = choose_cap(cells[cells.brain_section_label == SECS[0]][["xum", "yum"]].values); S, raw = {}, {}
    for s in SECS:
        m = (cells.brain_section_label == s).values; c = cells[m]; focal = (c.subclass.str.contains("Microglia")).values
        S[s] = build_section(s, c[["xum", "yum"]].values, Xn[np.where(m)[0]], c.code.values, c.cluster.values, focal, K, cap); S[s]["animal"] = int(c.animal.iloc[0]); S[s]["group"] = "animal %d" % S[s]["animal"]
        raw[s] = dict(counts = X[np.where(m)[0]], xy = c[["xum", "yum"]].values, focal = np.where(focal)[0])
    out = dict(S = S, raw = raw, TYPES = TYPES, K = K, cap = cap, names = SECS, groups = {g: [S[s] for s in SECS if S[s]["group"] == g] for g in sorted(set(S[s]["group"] for s in SECS))}, genes = pd.read_csv(D + "genes.csv").iloc[:, 0].tolist()); pickle.dump(out, open(f, "wb")); return out
def _nsclc_coarse(t):
    if t.startswith("tumor"): return "tumor"
    return {"epithelial": "epithelial", "fibroblast": "fibroblast", "endothelial": "endothelial", "macrophage": "myeloid", "monocyte": "myeloid", "mDC": "myeloid", "pDC": "myeloid", "neutrophil": "neutrophil", "mast": "mast", "B-cell": "B/plasma", "plasmablast": "B/plasma"}.get(t, "T/NK" if (t.startswith("T ") or t in ("Treg", "NK")) else None)
def load_nsclc():
    f = os.path.join(HERE, "nsclc", "sections.pkl")
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    SAMPLES = ["Lung5_Rep1", "Lung5_Rep2", "Lung5_Rep3", "Lung6", "Lung9_Rep1", "Lung9_Rep2", "Lung12", "Lung13"]; TYPES = ["B/plasma", "T/NK", "endothelial", "epithelial", "fibroblast", "mast", "myeloid", "neutrophil", "tumor"]; K = len(TYPES); FOCAL = ("macrophage", "monocyte", "mDC", "pDC"); D = os.path.join(HERE, "nsclc", "data") + "/"
    first = pd.read_csv(D + SAMPLES[0] + "/obs.csv"); cap, _, _ = choose_cap(first[["x_um", "y_um"]].values); S, raw = {}, {}
    for s in SAMPLES:
        o = pd.read_csv(D + s + "/obs.csv"); Xc = sp.load_npz(D + s + "/counts.npz").tocsr().astype(np.float32); tot = np.asarray(Xc.sum(1)).ravel(); Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ Xc).tocsr()
        code = np.array([TYPES.index(_nsclc_coarse(t)) if t != "unlabeled" and _nsclc_coarse(t) else -1 for t in o.cell_type]); focal = o.cell_type.isin(FOCAL).values
        S[s] = build_section(s, o[["x_um", "y_um"]].values, Xn, code, o.cell_type.values, focal, K, cap); S[s]["patient"] = o.patient.iloc[0]; S[s]["group"] = o.patient.iloc[0]; raw[s] = dict(counts = Xc, xy = o[["x_um", "y_um"]].values, focal = np.where(focal)[0]); print("built", s, flush = True)
    out = dict(S = S, raw = raw, TYPES = TYPES, K = K, cap = cap, names = SAMPLES, groups = {g: [S[s] for s in SAMPLES if S[s]["group"] == g] for g in sorted(set(S[s]["group"] for s in SAMPLES))}, genes = pd.read_csv(D + SAMPLES[0] + "/genes.csv").iloc[:, 0].tolist()); pickle.dump(out, open(f, "wb")); return out
