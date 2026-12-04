"""STEP10 exports for G0 (regional context) and G2 (graph autoencoder), all four patients, one pass.
Writes <out>/<patient>/step10/: all_counts.npz, all_total.npy, all_obs.csv, all_edges.npy (Delaunay-50), regional100_counts.npy, held_tiles.json; prints checks against xenium_expr.npy, xenium_neighbor_counts.npy and xenium_meta.csv.
Usage: PYTHONPATH=src python 44_export_step10.py --patients <dir with SNU18, SNU21, SNU25, SNU33>"""
import sys, os, json, argparse, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--patients", required=True); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; G = H["grid"]; types = [t for t in ctx["types"] if t != "unlabeled"]
genes = open(os.path.join(a.patients, "SNU18", "genes.txt")).read().split("\n")
for pat, sec in {"SNU18": "S6", "SNU21": "SNU21", "SNU25": "S34", "SNU33": "SNU33"}.items():
    d = os.path.join(a.patients, pat); out = os.path.join(d, "step10"); os.makedirs(out, exist_ok=True)
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); names = np.array(ad.obs_names); n = len(names)
    X = sp.csr_matrix(ad.layers["counts"] if "counts" in ad.layers else ad.X); tot = np.asarray(X.sum(1)).ravel().astype(np.float32); gi = [list(ad.var_names).index(g) for g in genes]; X347 = X[:, gi].tocsr()
    major = ad.obs["major"].astype(str).replace({"nan": "unlabeled", "": "unlabeled"}).values; tcode = np.array([types.index(t) if t in types else -1 for t in major])
    meta = pd.read_csv(os.path.join(d, "xenium_meta.csv")); mrow = pd.Series(np.arange(n), index=names)[meta.cell_id.values].values; my_xy = pos[mrow]
    # expression check on the myeloid cells
    Xm = X347[mrow].toarray().astype(np.float64); xl = np.log1p(Xm / tot[mrow, None] * 1e4).astype(np.float32); ref = np.load(os.path.join(d, "xenium_expr.npy"))
    print(pat, "cells", n, "myeloid", len(mrow), "| normalized expression max abs diff vs xenium_expr.npy: %.2e" % np.abs(xl - ref).max(), flush=True)
    # Delaunay-50 edges of all cells
    tri = Delaunay(pos); E = set()
    for s_ in tri.simplices:
        for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E)); L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1); E = E[L <= 50.0].astype(np.int32)
    cnt = np.zeros((n, len(types)), np.int32)
    for u, v in E:
        if tcode[v] >= 0: cnt[u, tcode[v]] += 1
        if tcode[u] >= 0: cnt[v, tcode[u]] += 1
    refc = np.load(os.path.join(d, "xenium_neighbor_counts.npy")); print(pat, "Delaunay-50 counts from all_edges equal xenium_neighbor_counts.npy:", bool((cnt[mrow] == refc).all()), "| edges", len(E), flush=True)
    # regional composition within 100 um, cell excluded
    tree = cKDTree(pos); nb = tree.query_ball_point(my_xy, r=100.0, workers=-1); reg = np.zeros((len(mrow), len(types)), np.int16)
    for i, (lst, me) in enumerate(zip(nb, mrow)):
        t = tcode[np.array([j for j in lst if j != me], dtype=np.int64)]; t = t[t >= 0]; reg[i] = np.bincount(t, minlength=len(types))
    print(pat, "regional-100 labeled neighbors per myeloid cell: mean %.1f, min %d, cells with none: %d" % (reg.sum(1).mean(), reg.sum(1).min(), int((reg.sum(1) == 0).sum())), flush=True)
    # tiles (grid of the myeloid cells) and held-out tiles
    lo, ptp = my_xy.min(0), np.ptp(my_xy, axis=0)
    tile = np.clip(np.floor((pos[:, 0] - lo[0]) / ptp[0] * G).astype(int), 0, G - 1) * G + np.clip(np.floor((pos[:, 1] - lo[1]) / ptp[1] * G).astype(int), 0, G - 1); assert (tile[mrow] == tile_ids(my_xy, G)).all()
    held = {}
    for rep in range(5):
        h = holdout_block(my_xy, rep, H); assert (h == (meta["block_holdout_rep%d" % rep].values == 1)).all(), "holdout differs"; held[str(rep)] = sorted(set(tile[mrow][h].tolist()))
    obs = pd.DataFrame(dict(cell_id=names, x=pos[:, 0], y=pos[:, 1], major=major, tile=tile, is_myeloid=0, myeloid_row=-1)); obs.loc[mrow, "is_myeloid"] = 1; obs.loc[mrow, "myeloid_row"] = np.arange(len(mrow))
    sp.save_npz(os.path.join(out, "all_counts.npz"), X347.astype(np.int16)); np.save(os.path.join(out, "all_total.npy"), tot); obs.to_csv(os.path.join(out, "all_obs.csv"), index=False); np.save(os.path.join(out, "all_edges.npy"), E); np.save(os.path.join(out, "regional100_counts.npy"), reg); json.dump(held, open(os.path.join(out, "held_tiles.json"), "w"))
    print(pat, "written; held-out tiles", held, flush=True)
print("EXPORT done")
