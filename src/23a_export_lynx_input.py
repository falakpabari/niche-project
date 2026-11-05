"""Export SNU21 (all 95,210 annotated cells, raw counts, all 348 genes) for LYNX (runs in the main env; the LYNX env is Python 3.9 and cannot read our h5ad). Output: data/lynx/{counts.npz,genes.txt,obs.csv}
obs: x, y, major, celltype, is_myeloid, consensus niche (k=4, myeloid only), anatomical label (AF, all cells), neoplastic neighbor fraction for myeloid cells."""
import sys, os, re, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); R0 = cfg["paths"]["root"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); S4 = cfg["step4"]; SEC = S4["baseline_section"]; MODE = cfg["reporting"]["default_unlabeled_mode"]
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad")); tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); tab = tab[tab.section == SEC].set_index("cell")
Z = np.load(P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True); types = list(Z["types"]); sel = np.where(pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")).section.values == SEC)[0]
comp = pd.DataFrame(Z[f"{MODE}__delaunay_50"][sel], index=tab.index, columns=types[:-1]) if Z[f"{MODE}__delaunay_50"].shape[1] == len(types) - 1 else pd.DataFrame(Z[f"{MODE}__delaunay_50"][sel], index=tab.index, columns=types)
# anatomical labels for every cell
meta = pd.read_csv(os.path.join(R0, cfg["paths"]["labels_csv"]), low_memory=False); meta = meta[meta["sample"] == cfg["data"]["sections"][SEC]["sample"]].set_index("bc")
b = pd.read_csv(os.path.join(R0, S4["af_dir"], S4["af_files"]["SNU21"]), usecols=lambda c: c in ("geometry", "Assigned_AF"))
xy_ = np.array([[float(v) for v in re.findall(r"-?\d+\.?\d*", g)][:6] for g in b.geometry]); b["xmin"], b["ymin"], b["xmax"], b["ymax"] = xy_[:, 0], xy_[:, 1], xy_[:, 2], xy_[:, 5]
w = np.median(b.xmax - b.xmin); x0, y0 = b.xmin.min(), b.ymin.min(); key = lambda i, j: i.astype(np.int64) * 1_000_003 + j.astype(np.int64)
t_ = dict(zip(key(np.floor((b.xmin.values - x0) / w + .5), np.floor((b.ymin.values - y0) / w + .5)), b.Assigned_AF.values))
mm = meta.loc[ad.obs_names]; cx = ((mm.x1 + mm.x2) / 2).values; cy = ((mm.y1 + mm.y2) / 2).values; af = np.array([t_.get(k, None) for k in key(np.floor((cx - x0) / w), np.floor((cy - y0) / w))], dtype=object)
o = ad.obs[["x_centroid", "y_centroid", "major", "celltype", "is_myeloid"]].copy(); o.columns = ["x", "y", "major", "celltype", "is_myeloid"]; o["af"] = af
o["niche_k4"] = tab[f"niche_{MODE}_k4"].reindex(o.index); o["neoplastic_neighbor_frac"] = comp["neoplastic"].reindex(o.index) if "neoplastic" in comp.columns else np.nan
out = os.path.join(R0, "data", "lynx"); os.makedirs(out, exist_ok=True); X = sp.csr_matrix(ad.layers["counts"]); sp.save_npz(os.path.join(out, "counts.npz"), X); open(os.path.join(out, "genes.txt"), "w").write("\n".join(ad.var_names)); o.to_csv(os.path.join(out, "obs.csv"))
print("cells", X.shape, "median counts per cell", float(np.median(np.asarray(X.sum(1)).ravel())), "AF coverage", float(o.af.notna().mean()))
nn = o[o.is_myeloid & o.niche_k4.notna()].groupby("niche_k4").neoplastic_neighbor_frac.agg(["mean", "size"]); print("myeloid niches (k=4): mean neoplastic neighbor fraction\n", nn.round(3).to_string())
