"""Step 4b: oracle and floor baselines on one section (default SNU21), spatial-block holdout (5x5 grid tiles, ~20% of myeloid cells), 5 repeats.
Expression only. Methods: (a) permuted assignment, (b) cell-type-only, (c) nearest centroid after Harmony, (d) extra: kNN regression in Harmony space.
Primary metrics (continuous): neighbor hit rate, cosine and R2 of predicted vs true composition. Secondary: niche accuracy and macro-F1 for consensus niches k=3,4,5.
Usage: 06_baselines.py"""
import sys, os, numpy as np, pandas as pd, scanpy as sc, harmonypy as hm
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--section", default=None); ap.add_argument("--tag", default=""); a_ = ap.parse_args()
cfg = load_config(); S4 = cfg["step4"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); GR = S4["consensus_graphs"]; MODES = S4["unlabeled_modes"]; KS = S4["fixed_k"]
H = S4["holdout"]; SEC = a_.section or S4["baseline_section"]; HK = S4["hit_k"]
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); Z = np.load(P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True)
sel = np.where(tab.section.values == SEC)[0]; sub = tab.iloc[sel].reset_index(drop=True)
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad")); ad = ad[sub.cell.values].copy(); ad.X = ad.layers["counts"].copy()
sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad); X = np.asarray(ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32)
xy = sub[["x", "y"]].to_numpy(); n = len(sub); print(SEC, "myeloid cells", n, flush=True)
comp = {(m, g): Z[f"{m}__{g}"][sel] for m in MODES for g in GR}; niche = {(m, k): sub[f"niche_{m}_k{k}"].values for m in MODES for k in KS}
gx = np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * H["grid"]).astype(int), H["grid"] - 1); gy = np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * H["grid"]).astype(int), H["grid"] - 1); tile = gx * H["grid"] + gy

def holdout(rep):
    rng = np.random.default_rng(H["seed"] + rep); held = np.zeros(n, bool); tiles = []
    for t in rng.permutation(H["grid"] ** 2):
        if (tile == t).sum() == 0: continue
        held |= tile == t; tiles.append(int(t))
        if held.mean() >= H["fraction"]: break
    return held, tiles

def hit_rate(true_xy, pred_xy, rng):
    if len(true_xy) <= HK + 1: return np.nan
    a = cKDTree(true_xy).query(true_xy, k=HK + 1)[1][:, 1:]
    pred_xy = pred_xy + rng.normal(0, 1e-6, pred_xy.shape)           # break exact ties (identical predicted locations)
    b = cKDTree(pred_xy).query(pred_xy, k=HK + 1)[1][:, 1:]
    return float(np.mean([len(set(a[i]) & set(b[i])) / HK for i in range(len(a))]))

def cosine(Y, Yh):
    num = (Y * Yh).sum(1); den = np.linalg.norm(Y, axis=1) * np.linalg.norm(Yh, axis=1); return float(np.mean(num / np.maximum(den, 1e-12)))
def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

rows = []
def rec(rep, method, mode, graph, k, metric, v): rows.append(dict(repeat=rep, method=method, mode=mode, graph=graph, k=k, metric=metric, value=v))
for rep in range(H["repeats"]):
    held, tiles = holdout(rep); tr = np.where(~held)[0]; te = np.where(held)[0]; rng = np.random.default_rng(100 + rep)
    print(f"repeat {rep}: tiles {tiles}, held-out {len(te)} ({len(te)/n:.1%}), train {len(tr)}", flush=True)
    # expression space: PCA fit on training cells, Harmony aligns held-out to training
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xs = np.clip((X - mu) / sd, -10, 10); pca = PCA(S4["n_pcs"], random_state=0).fit(Xs[tr]); pcs = pca.transform(Xs)
    ho = hm.run_harmony(pcs, pd.DataFrame({"batch": np.where(held, "heldout", "train")}), "batch", max_iter_harmony=10, verbose=False)
    E = np.asarray(ho.Z_corr); E = E.T if E.shape[0] == pcs.shape[1] and E.shape[1] == n else E
    nn = NearestNeighbors(n_neighbors=max(S4["knn_regression_k"], HK)).fit(E[tr]); dist, nbr = nn.kneighbors(E[te]); nbr = tr[nbr]
    loc_knn = xy[nbr[:, :HK]].mean(1)
    for mode in MODES:
        # predictions: composition per graph, niche per k, location
        P_ = {}
        perm = rng.choice(tr, len(te)); ct_mean = {}
        for g in GR:
            C = comp[(mode, g)]; sub_tr = sub.subtype.values[tr]; mean_by = pd.DataFrame(C[tr]).groupby(sub_tr).mean()
            P_[("permuted", g)] = C[perm]; P_[("cell-type-only", g)] = mean_by.reindex(sub.subtype.values[te]).fillna(pd.DataFrame(C[tr]).mean()).values
            # nearest centroid after harmony (composition = mean composition of the predicted niche at the finest k)
            kf = max(KS); lab_tr = niche[(mode, kf)][tr]; cents = np.stack([E[tr][lab_tr == c].mean(0) for c in sorted(set(lab_tr))]); cl = np.array(sorted(set(lab_tr)))
            pred = cl[((E[te][:, None, :] - cents[None]) ** 2).sum(-1).argmin(1)]; mean_niche = {c: C[tr][lab_tr == c].mean(0) for c in cl}
            P_[("nearest-centroid", g)] = np.stack([mean_niche[c] for c in pred]); P_[("knn-regression", g)] = C[nbr[:, :S4["knn_regression_k"]]].mean(1)
        loc = {"permuted": xy[perm], "cell-type-only": pd.DataFrame(xy[tr]).groupby(sub.subtype.values[tr]).mean().reindex(sub.subtype.values[te]).fillna(pd.DataFrame(xy[tr]).mean()).values,
               "nearest-centroid": loc_knn, "knn-regression": loc_knn}
        nich = {}
        for k in KS:
            lab_tr = niche[(mode, k)][tr]; cl = np.array(sorted(set(lab_tr))); cents = np.stack([E[tr][lab_tr == c].mean(0) for c in cl])
            nich[("permuted", k)] = niche[(mode, k)][perm]
            top = pd.crosstab(sub.subtype.values[tr], lab_tr).idxmax(axis=1); nich[("cell-type-only", k)] = top.reindex(sub.subtype.values[te]).fillna(pd.Series(lab_tr).mode()[0]).values.astype(int)
            nich[("nearest-centroid", k)] = cl[((E[te][:, None, :] - cents[None]) ** 2).sum(-1).argmin(1)]
            nich[("knn-regression", k)] = np.array([np.bincount(lab_tr_[~np.isnan(lab_tr_)].astype(int)).argmax() for lab_tr_ in niche[(mode, k)][nbr[:, :S4["knn_regression_k"]]].astype(float)])
        for meth in ["permuted", "cell-type-only", "nearest-centroid", "knn-regression"]:
            hr = hit_rate(xy[te], loc[meth], rng); rec(rep, meth, mode, "all", "", "neighbor_hit_rate", hr)
            for g in GR:
                Y = comp[(mode, g)][te]; Yh = P_[(meth, g)]; rec(rep, meth, mode, g, "", "cosine", cosine(Y, Yh)); rec(rep, meth, mode, g, "", "r2", r2(Y, Yh))
            for k in KS:
                yt = niche[(mode, k)][te]; yp = nich[(meth, k)]; rec(rep, meth, mode, "all", k, "niche_accuracy", accuracy_score(yt, yp)); rec(rep, meth, mode, "all", k, "niche_macro_f1", f1_score(yt, yp, average="macro"))
        rec(rep, "chance-hit-rate", mode, "all", "", "neighbor_hit_rate", HK / (len(te) - 1))
        rec(rep, "oracle", mode, "all", "", "neighbor_hit_rate", 1.0)
        for g in GR: rec(rep, "oracle", mode, g, "", "cosine", 1.0); rec(rep, "oracle", mode, g, "", "r2", 1.0)
        for k in KS: rec(rep, "oracle", mode, "all", k, "niche_accuracy", 1.0); rec(rep, "oracle", mode, "all", k, "niche_macro_f1", 1.0)
    rec(rep, "split", "", "all", "", "n_heldout", len(te)); rec(rep, "split", "", "all", "", "n_train", len(tr)); rec(rep, "split", "", "all", "", "n_tiles_heldout", len(tiles))
R = pd.DataFrame(rows); R.to_csv(P(cfg, "results", f"step4_baselines_{HS}{a_.tag}.csv"), index=False)
log_runs(cfg, [dict(step="06_baselines", config_hash=HS, section=SEC, setting=f"{r.method}|{r.mode}|{r.graph}|k{r.k}|rep{r.repeat}", metric=r.metric, value=r.value) for r in R.itertuples()])
# figure: default mode, delaunay_50
dm = cfg["reporting"]["default_unlabeled_mode"]; d = R[(R["mode"] == dm)]; meths = ["permuted", "cell-type-only", "nearest-centroid", "knn-regression"]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (met, gr, title) in zip(axs, [("cosine", GR[0], f"composition cosine ({GR[0]})"), ("r2", GR[0], f"composition R2 ({GR[0]})"), ("neighbor_hit_rate", "all", "neighbor hit rate")]):
    v = [d[(d.method == m) & (d.metric == met) & (d.graph == gr)].value for m in meths]; ax.bar(range(len(meths)), [x.mean() for x in v], yerr=[x.std() for x in v], color="#12306b", width=.6)
    if met == "neighbor_hit_rate": ax.axhline(d[(d.method == "chance-hit-rate")].value.mean(), color="#999999", ls="--", lw=1)
    ax.set_xticks(range(len(meths))); ax.set_xticklabels(meths, rotation=25, ha="right"); ax.set_title(title, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); save_fig(fig, cfg, f"step4_baselines{a_.tag}"); plt.close(fig); print("STEP4b done")
