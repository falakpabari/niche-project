"""STEP9 LOPO at two scales: neighbor type counts of the myeloid cells of SNU18, SNU25 and SNU33 under Delaunay-50, 2-hop Delaunay-50 and kNN-30 (built on all annotated cells; SNU21 is done by 41_export_scale_graphs.py).
Writes <root>/notebook_data/patients/<P>/scale_counts.npz and checks the Delaunay-50 counts against xenium_neighbor_counts.npy.
Usage: PYTHONPATH=src python 42_export_scale_graphs_patients.py --patients <dir with SNU18, SNU25, SNU33>"""
import sys, os, argparse, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--patients", required=True); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); types = [t for t in ctx["types"] if t != "unlabeled"]
for pat, sec in {"SNU18": "S6", "SNU25": "S34", "SNU33": "SNU33"}.items():
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); names = np.array(ad.obs_names); n = len(names)
    tcode = np.array([types.index(t) if t in types else -1 for t in ad.obs["major"].astype(str).values]); d = os.path.join(a.patients, pat)
    ids = pd.read_csv(os.path.join(d, "xenium_meta.csv")).cell_id.values; target = pd.Series(np.arange(n), index=names)[ids].values
    tri = Delaunay(pos); E = set()
    for s_ in tri.simplices:
        for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E)); L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1); E = E[L <= 50.0]; A1 = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); A1 = (A1 + A1.T).tocsr()
    A2 = ((A1 @ A1 + A1) > 0).astype(float).tolil(); A2.setdiag(0); A2 = A2.tocsr(); A2.eliminate_zeros()
    _, idx = cKDTree(pos).query(pos, k=31); rows = [r[r != i][:30] for i, r in enumerate(idx)]; K30 = sp.csr_matrix((np.ones(n * 30), np.concatenate(rows), np.arange(0, n * 30 + 1, 30)), shape=(n, n))
    out = {}
    for name, A in {"delaunay50": A1, "khop2": A2, "knn30": K30}.items():
        A = A.tocsr(); A.data[:] = 1; deg = np.diff(A.indptr); T = np.zeros((n, len(types)), np.int32)
        for t in range(len(types)): T[:, t] = np.asarray(A[:, np.where(tcode == t)[0]].sum(1)).ravel()
        out[name + "_counts"] = T[target].astype(np.int16); out[name + "_unlabeled"] = (deg - T.sum(1))[target].astype(np.int16); out[name + "_degree"] = deg[target].astype(np.int16)
        print(pat, name, "mean degree (all cells) %.3f sd %.3f" % (deg.mean(), deg.std()), flush=True)
    ref = np.load(os.path.join(d, "xenium_neighbor_counts.npy")); print(pat, "Delaunay-50 counts equal the earlier export:", bool((ref == out["delaunay50_counts"]).all()), flush=True)
    np.savez(os.path.join(d, "scale_counts.npz"), **out)
print("EXPORT done")
