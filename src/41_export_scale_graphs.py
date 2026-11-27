"""STEP9 neighborhood scale test: neighbor type counts of SNU21 myeloid cells under five graphs built on all annotated cells (delaunay50, khop2, knn10, knn30, radius100).
Per graph and cell: counts of the 11 labeled types, unlabeled neighbors and degree; also degree statistics. Writes <out>/graph_counts.npz and graph_degree_stats.json; no model is trained.
Usage: PYTHONPATH=src python 41_export_scale_graphs.py --out <dir> --meta <path to patients/SNU21/xenium_meta.csv>"""
import sys, os, json, argparse, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--meta", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = load_config(); ctx = setup(cfg); types = [t for t in ctx["types"] if t != "unlabeled"]
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"SNU21_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); names = np.array(ad.obs_names); n = len(names)
tcode = np.array([types.index(t) if t in types else -1 for t in ad.obs["major"].astype(str).values])
ids = pd.read_csv(a.meta).cell_id.values; target = pd.Series(np.arange(n), index=names)[ids].values; print("cells in section", n, "| target myeloid cells", len(target), flush=True)
def delaunay50():
    tri = Delaunay(pos); E = set()
    for s_ in tri.simplices:
        for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E)); L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1); E = E[L <= 50.0]
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); return (A + A.T).tocsr()
def knn(k):
    _, idx = cKDTree(pos).query(pos, k=k + 1); rows = []; 
    for i in range(n):
        r = idx[i]; r = r[r != i][:k]; rows.append(r)
    ind = np.concatenate(rows); ptr = np.arange(0, n * k + 1, k); return sp.csr_matrix((np.ones(len(ind)), ind, ptr), shape=(n, n))      # directed: row i = the k nearest cells of i
def radius(r):
    M = cKDTree(pos).sparse_distance_matrix(cKDTree(pos), r, output_type="coo_matrix").tocsr(); M.setdiag(0); M.eliminate_zeros(); M.data[:] = 1; return M
A1 = delaunay50(); A2 = ((A1 @ A1 + A1) > 0).astype(float).tolil(); A2.setdiag(0); A2 = A2.tocsr(); A2.eliminate_zeros()
G = {"delaunay50": A1, "khop2": A2, "knn10": knn(10), "knn30": knn(30), "radius100": radius(100.0)}
out, stats = {}, {}
for name, A in G.items():
    A = A.tocsr(); A.data[:] = 1; deg_all = np.diff(A.indptr); T = np.zeros((n, len(types)), np.int32)
    lab = tcode >= 0; M = A[:, np.where(lab)[0]]; 
    for t in range(len(types)): T[:, t] = np.asarray(A[:, np.where(tcode == t)[0]].sum(1)).ravel()
    unl = deg_all - T.sum(1); out[name + "_counts"] = T[target].astype(np.int16); out[name + "_unlabeled"] = unl[target].astype(np.int16); out[name + "_degree"] = deg_all[target].astype(np.int16)
    s = dict(mean_degree_all_cells=float(deg_all.mean()), sd_degree_all_cells=float(deg_all.std()), mean_degree_target=float(deg_all[target].mean()), sd_degree_target=float(deg_all[target].std()), edges_directed=int(A.nnz))
    if name.startswith("knn"): S = A.maximum(A.T); ds = np.diff(S.tocsr().indptr); s.update(symmetrized_mean_degree=float(ds.mean()), symmetrized_sd_degree=float(ds.std()))
    r = A.tocoo(); d = np.linalg.norm(pos[r.row] - pos[r.col], axis=1); s.update(median_edge_um=float(np.median(d)), p95_edge_um=float(np.quantile(d, 0.95))); stats[name] = s
    print(name, {k: round(v, 3) for k, v in s.items()}, flush=True)
np.savez(os.path.join(a.out, "graph_counts.npz"), **out); json.dump(stats, open(os.path.join(a.out, "graph_degree_stats.json"), "w"), indent=1)
ref = np.load(os.path.join(os.path.dirname(a.meta), "xenium_neighbor_counts.npy")) if os.path.exists(os.path.join(os.path.dirname(a.meta), "xenium_neighbor_counts.npy")) else None
if ref is not None: print("delaunay50 counts equal the earlier export:", bool((ref == out["delaunay50_counts"]).all()), "| fraction of cells equal:", float((ref == out["delaunay50_counts"]).all(1).mean()))
print("EXPORT done")
