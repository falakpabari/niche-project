"""Noise ceiling of the composition target on SNU21 myeloid cells, computed on the held-out cells of every repeat and holdout regime.
(a) split-half: each cell's labeled Delaunay-50 neighbors are split at random into two disjoint halves; R2 of half A as a predictor of half B (mean of 20 random splits),
    the pooled split-half correlation r, and its Spearman-Brown correction 2r/(1+r) (reliability of the full neighborhood).
(b) cross-graph: R2 of the radius-75 composition as a predictor of the Delaunay-50 composition (and the reverse).
Usage: 09_noise_ceiling.py"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--section", default=None); ap.add_argument("--tag", default=""); a_ = ap.parse_args()
cfg = load_config(); S4 = cfg["step4"]; HD = chash(cfg, "data"); HG = chash(cfg, "data", "graph"); HS = chash(cfg, "data", "graph", "niches", "step4")
SEC = a_.section or S4["baseline_section"]; H = S4["holdout"]; G = H["grid"]; LV = cfg["niches"]["label_level"]
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); sub = tab[tab.section == SEC].reset_index(drop=True); n = len(sub)
full = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad"), backed="r"); obs = full.obs; pos = obs.index.get_indexer(sub.cell.values)
types = sorted(set(obs[LV].astype(str)) - {"unlabeled"}); tix = {t: i for i, t in enumerate(types)}; lab_all = obs[LV].astype(str).map(lambda t: tix.get(t, -1)).values
xy = sub[["x", "y"]].to_numpy(); tile_my = np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1) * G + np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1)
def holdout(rep):
    rng = np.random.default_rng(H["seed"] + rep); held = np.zeros(n, bool)
    for t in rng.permutation(G ** 2):
        if (tile_my == t).sum() == 0: continue
        held |= tile_my == t
        if held.mean() >= H["fraction"]: break
    return held
def holdout_random(rep, size): rng = np.random.default_rng(500 + rep); h = np.zeros(n, bool); h[rng.choice(n, size, replace=False)] = True; return h
def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
def neighbor_lists(graph):
    A = sp.load_npz(P(cfg, "intermediate", "graphs", f"{SEC}_{graph}_{HG}.npz")).tocsr(); out = []
    for i in pos:
        nb = A.indices[A.indptr[i]:A.indptr[i + 1]]; t = lab_all[nb]; out.append(t[t >= 0])
    return out
def comp_from(lists):
    C = np.zeros((len(lists), len(types))); m = np.zeros(len(lists))
    for i, t in enumerate(lists):
        if len(t): np.add.at(C[i], t, 1); m[i] = len(t)
    return C, m
nb50 = neighbor_lists("delaunay_50"); nb75 = neighbor_lists("radius_75")
C50, m50 = comp_from(nb50); C75, m75 = comp_from(nb75); F50 = C50 / np.maximum(m50[:, None], 1); F75 = C75 / np.maximum(m75[:, None], 1)
# split-half compositions (20 random splits)
rng = np.random.default_rng(0); NS = 20; HA = np.zeros((NS, n, len(types))); HB = np.zeros_like(HA); ok = np.zeros(n, bool)
for s_ in range(NS):
    for i, t in enumerate(nb50):
        m = len(t)
        if m < 2: continue
        p = rng.permutation(m); h = m // 2; a, b = t[p[:h]], t[p[h:2 * h]]
        np.add.at(HA[s_, i], a, 1.0 / h); np.add.at(HB[s_, i], b, 1.0 / h); ok[i] = True
rows = []
for regime in ["block", "random"]:
    for rep in range(H["repeats"]):
        hb = holdout(rep); held = hb if regime == "block" else holdout_random(rep, int(hb.sum()))
        # r2 uses the held-out mean as baseline, as in steps 4 and 5
        sel = held & ok; r2s, rs = [], []
        for s_ in range(NS):
            A, B = HA[s_][sel], HB[s_][sel]; r2s.append(r2(B, A)); r2s.append(r2(A, B))
            ca, cb = (A - A.mean(0)).ravel(), (B - B.mean(0)).ravel(); rs.append(float(np.corrcoef(ca, cb)[0, 1]))
        r_hh = float(np.mean(rs)); sb = 2 * r_hh / (1 + r_hh)
        selx = held & (m50 >= 1) & (m75 >= 1)
        rows.append(dict(holdout=regime, repeat=rep, n_heldout=int(held.sum()), n_split=int(sel.sum()), splithalf_r2=float(np.mean(r2s)), splithalf_r=r_hh, splithalf_spearman_brown=sb,
                         crossgraph_r2_r75_to_d50=r2(F50[selx], F75[selx]), crossgraph_r2_d50_to_r75=r2(F75[selx], F50[selx]), n_crossgraph=int(selx.sum()), mean_labeled_neighbors_d50=float(m50[held].mean()), mean_labeled_neighbors_r75=float(m75[held].mean())))
R = pd.DataFrame(rows); R.to_csv(P(cfg, "results", f"noise_ceiling_{HS}{a_.tag}.csv"), index=False); print(R.round(3).to_string(index=False)); print(R.groupby("holdout").mean(numeric_only=True).round(3).T.to_string())
