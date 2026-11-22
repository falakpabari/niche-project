"""Per-patient arrays for the leave-one-patient-out and per-patient scRNA analyses (STEP9 R1, R3); no model training.
For SNU18 (S6), SNU21, SNU25 (S34), SNU33 writes notebook_data/patients/<patient>/: xenium and scRNA expression and metadata, composition, neighbor counts, and ceiling.json.
Usage: PYTHONPATH=src python 36_export_patients.py --out <dir>"""
import sys, os, json, argparse, numpy as np, pandas as pd, scanpy as sc
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; R = os.path.join(cfg["paths"]["root"], cfg["paths"]["results"])
PAT = {"SNU18": ("S6", ["SNU18"], "noise_ceiling_afea06ee_S6.csv"), "SNU21": ("SNU21", ["SNU21", "SNU21accutase"], "noise_ceiling_afea06ee.csv"), "SNU25": ("S34", ["SNU25"], "noise_ceiling_afea06ee_S34.csv"), "SNU33": ("SNU33", ["SNU33"], "noise_ceiling_afea06ee_SNU33.csv")}
types = [t for t in ctx["types"] if t != "unlabeled"]; genes_ref = None
for pat, (sec, ids, ncf) in PAT.items():
    out = os.path.join(a.out, pat); os.makedirs(out, exist_ok=True)
    d = load_xenium(cfg, ctx, sec); sub = d["sub"]; n = len(sub); xy = d["xy"]
    Xs, meta, shared = load_scrna(cfg, ids, d["genes"]); gi = [d["genes"].index(g) for g in shared]
    if genes_ref is None: genes_ref = shared
    assert shared == genes_ref, "gene order differs between patients"
    np.save(f"{out}/xenium_expr.npy", d["X"][:, gi].astype(np.float32)); np.save(f"{out}/xenium_composition.npy", d["comp"].astype(np.float32)); open(f"{out}/genes.txt", "w").write("\n".join(shared))
    M = pd.DataFrame(dict(cell_id=sub.cell.values, x=xy[:, 0], y=xy[:, 1], subtype=sub.subtype.values, block_id=tile_ids(xy, H["grid"])))
    for rep in range(5): M[f"block_holdout_rep{rep}"] = holdout_block(xy, rep, H).astype(int)
    M.to_csv(f"{out}/xenium_meta.csv", index=False)
    # neighbor counts from the all-cell Delaunay-50 graph of the section
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); names = np.array(ad.obs_names)
    tri = Delaunay(pos); E = set()
    for s_ in tri.simplices:
        for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E)); L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1); E = E[L <= 50.0]
    major = pd.Series(ad.obs["major"].astype(str).values); tcode = np.array([types.index(t) if t in types else -1 for t in major]); cnt = np.zeros((len(names), len(types)), np.int16)
    for u, v in E:
        if tcode[v] >= 0: cnt[u, tcode[v]] += 1
        if tcode[u] >= 0: cnt[v, tcode[u]] += 1
    row = pd.Series(np.arange(len(names)), index=names)[sub.cell.values].values; counts = cnt[row]; tot = counts.sum(1, keepdims=True)
    chk = np.abs(np.where(tot > 0, counts / np.maximum(tot, 1), 0) - d["comp"]).max()
    np.save(f"{out}/xenium_neighbor_counts.npy", counts); print(pat, sec, "cells", n, "genes", len(shared), "scRNA", len(Xs), "counts vs composition max abs diff %.2e" % chk, "mean labeled neighbors %.2f" % tot.mean(), flush=True)
    np.save(f"{out}/scrna_expr.npy", Xs.astype(np.float32)); pd.DataFrame(dict(cell_id=meta.index.values, subtype=meta["celltype"].values, major_celltype=meta["Major.celltype"].values, sample=meta["ID1"].values)).to_csv(f"{out}/scrna_meta.csv", index=False)
    nc = pd.read_csv(os.path.join(R, ncf)); cj = {rg: dict(mean=float(g.splithalf_spearman_brown.mean()), sd=float(g.splithalf_spearman_brown.std()), n_repeats=int(len(g))) for rg, g in nc.groupby("holdout")}
    json.dump(dict(section=sec, composition=cj, definition="split-half Spearman-Brown, mean and s.d. over repeats"), open(f"{out}/ceiling.json", "w"), indent=1)
print("EXPORT done")
