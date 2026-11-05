"""After 10b: write SIMVI latents as parquet (index = cell id), compute the noise ceilings of the SIMVI spatial-induced latent s on the held-out SNU21 myeloid cells of every repeat and regime:
(a) split-half: s from two disjoint random halves of each cell's kNN-10 neighbors (A vs B): raw R2, pooled correlation r, Spearman-Brown 2r/(1+r);
(b) cross-graph: s from the Delaunay-50 graph as a predictor of s from the kNN-10 graph (R2).
Usage: 15_simvi_targets.py"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--latents", default="simvi_latents.npz"); ap.add_argument("--suffix", default=""); a_ = ap.parse_args()
cfg = load_config(); S4 = cfg["step4"]; HS = chash(cfg, "data", "graph", "niches", "step4"); SEC = S4["baseline_section"]; H = S4["holdout"]; G = H["grid"]; R0 = cfg["paths"]["root"]
L = np.load(os.path.join(R0, "data", "simvi", a_.latents), allow_pickle=True); cells = L["cells"].astype(str)
for k in ("s", "z"): pd.DataFrame(L[k], index=cells, columns=[f"{k}{i}" for i in range(L[k].shape[1])]).to_parquet(os.path.join(R0, "data", "simvi", f"simvi_{k}{a_.suffix}.parquet"))
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); sub = tab[tab.section == SEC].reset_index(drop=True); n = len(sub); xy = sub[["x", "y"]].to_numpy()
idx = pd.Series(np.arange(len(cells)), index=cells).reindex(sub.cell.values).to_numpy()
tile_my = np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1) * G + np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1)
def holdout(rep):
    rng = np.random.default_rng(H["seed"] + rep); held = np.zeros(n, bool)
    for t in rng.permutation(G ** 2):
        if (tile_my == t).sum() == 0: continue
        held |= tile_my == t
        if held.mean() >= H["fraction"]: break
    return held
def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
rows = []
for kind in ("s", "z"):
    full, hA, hB = L[kind][idx], L[f"{kind}_halfA"][idx], L[f"{kind}_halfB"][idx]; dl = L[f"{kind}_delaunay"][idx] if f"{kind}_delaunay" in L else None
    for regime in ("block", "random"):
        for rep in range(H["repeats"]):
            hb = holdout(rep); held = hb if regime == "block" else np.isin(np.arange(n), np.random.default_rng(500 + rep).choice(n, int(hb.sum()), replace=False))
            A, B = hA[held], hB[held]; r_hh = float(np.corrcoef((A - A.mean(0)).ravel(), (B - B.mean(0)).ravel())[0, 1])
            rows.append(dict(latent=kind, holdout=regime, repeat=rep, n=int(held.sum()), splithalf_r2=(r2(B, A) + r2(A, B)) / 2, splithalf_r=r_hh, splithalf_spearman_brown=2 * r_hh / (1 + r_hh),
                             crossgraph_r2_delaunay_to_knn=r2(full[held], dl[held]) if dl is not None else np.nan))
D = pd.DataFrame(rows); D.to_csv(P(cfg, "results", f"simvi_ceiling{a_.suffix}.csv"), index=False); print(D.groupby(["latent", "holdout"]).mean(numeric_only=True).round(3).to_string())
