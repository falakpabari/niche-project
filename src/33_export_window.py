"""Export a 2,000-cell square window of SNU21 (all annotated cell types) for layout experiments; no model training.
The window is the qualifying candidate (all 11 types present, at least 150 um from the tissue edge, 10 to 60% myeloid) with the highest cell-type entropy; writes window_meta.csv, window_expr.npy, window_delaunay_edges.npy, window_info.json into --out.
Usage: PYTHONPATH=src python 33_export_window.py --out <dir>"""
import sys, os, json, argparse, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=2000); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = load_config(); ctx = setup(cfg); SEC = ctx["S4"]["baseline_section"]
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); N = len(pos)
types = [t for t in ctx["types"] if t != "unlabeled"]; major = ad.obs["major"].astype(str).values; tcode = np.array([types.index(t) if t in types else -1 for t in major])
print("cells", N, "types", types, "unlabeled/other cells", int((tcode < 0).sum()), flush=True)
tree = cKDTree(pos); x0, x1, y0, y1 = pos[:, 0].min(), pos[:, 0].max(), pos[:, 1].min(), pos[:, 1].max()
gx = np.arange(x0 + 300, x1 - 300, 100.0); gy = np.arange(y0 + 300, y1 - 300, 100.0); C = np.array([(x, y) for x in gx for y in gy])
dist, idx = tree.query(C, k=a.n, p=np.inf); print("candidates", len(C), flush=True)
occ_cell = 50.0; best = None
myel = ad.obs["is_myeloid"].values.astype(bool)
for ci in range(len(C)):
    ii = idx[ci]; h = dist[ci, -1]; cnt = np.bincount(tcode[ii][tcode[ii] >= 0], minlength=len(types))
    if cnt.min() < 10: continue
    mf = myel[ii].mean()
    if not (0.1 <= mf <= 0.6): continue
    cx, cy = C[ci]; H2 = h + 150.0
    if cx - H2 < x0 or cx + H2 > x1 or cy - H2 < y0 or cy + H2 > y1: continue
    jj = tree.query_ball_point([cx, cy], H2 * 1.0, p=np.inf); q = pos[jj]; bx = np.floor((q[:, 0] - (cx - H2)) / occ_cell).astype(int); by = np.floor((q[:, 1] - (cy - H2)) / occ_cell).astype(int); nb = int(np.ceil(2 * H2 / occ_cell))
    grid = np.zeros((nb, nb), bool); grid[np.clip(bx, 0, nb - 1), np.clip(by, 0, nb - 1)] = True
    if grid.mean() < 0.95: continue
    p_ = cnt / cnt.sum(); ent = float(-(p_[p_ > 0] * np.log(p_[p_ > 0])).sum())
    if best is None or ent > best[0]: best = (ent, ci, h, mf, cnt)
assert best is not None, "no window qualifies"
ent, ci, h, mf, cnt = best; ii = np.sort(idx[ci]); cx, cy = C[ci]; w = pos[ii]
print(f"window center ({cx:.0f}, {cy:.0f}) um, half side {h:.0f} um, entropy {ent:.2f}, myeloid share {mf:.2f}, type counts {dict(zip(types, cnt.tolist()))}", flush=True)
# metadata
meta = pd.DataFrame(dict(cell_id=np.array(ad.obs_names)[ii], x=w[:, 0], y=w[:, 1], cell_type=major[ii], is_myeloid=myel[ii].astype(int), subtype=ad.obs["celltype"].astype(str).values[ii]))
meta.to_csv(f"{a.out}/window_meta.csv", index=False)
# expression on the 347 shared genes in the project's order (same normalization as xenium_expr.npy)
_, _, shared = load_scrna(cfg, ["SNU21", "SNU21accutase"], list(ad.var_names)); gi = [list(ad.var_names).index(g) for g in shared]
sub = ad[ii].copy(); sub.X = sub.layers["counts"].copy(); sc.pp.normalize_total(sub, target_sum=1e4); sc.pp.log1p(sub)
X = np.asarray(sub.X.todense() if sp.issparse(sub.X) else sub.X, dtype=np.float32)[:, gi]; np.save(f"{a.out}/window_expr.npy", X)
# Delaunay-50 graph among the window's cells only
tri = Delaunay(w); E = set()
for s_ in tri.simplices:
    for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
E = np.array(sorted(E)); L = np.linalg.norm(w[E[:, 0]] - w[E[:, 1]], axis=1); E = E[L <= 50.0].astype(np.int64); np.save(f"{a.out}/window_delaunay_edges.npy", E)
deg = np.bincount(E.ravel(), minlength=len(w)); 
# degree of the same cells in the full-section graph, for comparison
trf = Delaunay(pos); Ef = set()
for s_ in trf.simplices:
    for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): Ef.add((min(u, v), max(u, v)))
Ef = np.array(sorted(Ef)); Lf = np.linalg.norm(pos[Ef[:, 0]] - pos[Ef[:, 1]], axis=1); Ef = Ef[Lf <= 50.0]; degf = np.bincount(Ef.ravel(), minlength=N)
info = dict(section=SEC, n_cells=int(len(w)), bbox_um=dict(x_min=float(w[:, 0].min()), x_max=float(w[:, 0].max()), y_min=float(w[:, 1].min()), y_max=float(w[:, 1].max())),
            width_um=float(np.ptp(w[:, 0])), height_um=float(np.ptp(w[:, 1])), n_edges=int(len(E)), mean_degree=float(deg.mean()), mean_degree_same_cells_in_full_section_graph=float(degf[ii].mean()),
            mean_degree_cells_more_than_50um_inside_window=float(deg[(np.abs(w[:, 0] - cx) < h - 50) & (np.abs(w[:, 1] - cy) < h - 50)].mean()), myeloid_share=float(mf), type_counts=dict(zip(types, map(int, cnt))), n_myeloid=int(myel[ii].sum()),
            n_genes=int(X.shape[1]), selection="see src/33_export_window.py")
json.dump(info, open(f"{a.out}/window_info.json", "w"), indent=1); print(json.dumps(info, indent=1), flush=True); print("WINDOW done")
