"""STEP9 E1: per-cell number of UNLABELED neighbors in the all-cell Delaunay-50 graph, for the myeloid cells of each patient section (same cells and order as 36_export_patients.py).
Writes notebook_data/patients/<patient>/xenium_unlabeled_counts.npy (int16, one value per myeloid cell) and checks that the labeled counts reproduce xenium_neighbor_counts.npy.
Usage: PYTHONPATH=src python 40_export_unlabeled_counts.py --out <dir>"""
import sys, os, argparse, numpy as np, pandas as pd, scanpy as sc
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); types = [t for t in ctx["types"] if t != "unlabeled"]
PAT = {"SNU18": "S6", "SNU21": "SNU21", "SNU25": "S34", "SNU33": "SNU33"}
for pat, sec in PAT.items():
    d = load_xenium(cfg, ctx, sec); sub = d["sub"]; ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); names = np.array(ad.obs_names)
    tri = Delaunay(pos); E = set()
    for s_ in tri.simplices:
        for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E)); L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1); E = E[L <= 50.0]
    major = pd.Series(ad.obs["major"].astype(str).values); tcode = np.array([types.index(t) if t in types else -1 for t in major]); cnt = np.zeros((len(names), len(types)), np.int16); unl = np.zeros(len(names), np.int16)
    for u, v in E:
        if tcode[v] >= 0: cnt[u, tcode[v]] += 1
        else: unl[u] += 1
        if tcode[u] >= 0: cnt[v, tcode[u]] += 1
        else: unl[v] += 1
    row = pd.Series(np.arange(len(names)), index=names)[sub.cell.values].values; out = os.path.join(a.out, pat); os.makedirs(out, exist_ok=True)
    ref = np.load(os.path.join(out, "xenium_neighbor_counts.npy")) if os.path.exists(os.path.join(out, "xenium_neighbor_counts.npy")) else None
    np.save(os.path.join(out, "xenium_unlabeled_counts.npy"), unl[row]); print(pat, "cells", len(row), "mean unlabeled neighbors %.3f" % unl[row].mean(), "labeled counts match export:", None if ref is None else bool((ref == cnt[row]).all()), flush=True)
print("EXPORT done")
