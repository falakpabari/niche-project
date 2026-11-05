"""Evaluate the LYNX run on SNU21: (1) Spearman of pseudotime with the distance to the nearest tumor-dominated niche and association with the authors' anatomical labels,
(2) slide plot (pseudotime and zones in tissue coordinates), (3) lynx_pseudotime and lynx_zone as targets: split-half / cross-graph ceilings and kNN recovery on both holdouts (5 repeats), as for the SIMVI shift.
Usage: 23c_lynx_eval.py [lynx_snu21]"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, kruskal
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
name = sys.argv[1] if len(sys.argv) > 1 else "lynx_snu21"; cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; R0 = cfg["paths"]["root"]; D = os.path.join(R0, "data", "lynx"); BLUE = "#12306b"
obs = pd.read_csv(f"{D}/obs.csv", index_col=0); L = pd.read_csv(f"{D}/{name}_cells.csv", index_col=0).reindex(obs.index); log = json.load(open(f"{D}/{name}_log.json")); t = L["t"].values; xy = obs[["x", "y"]].to_numpy()
rows = []
def cramers_v(a, b):
    ct = pd.crosstab(a, b).to_numpy(); chi2 = ((ct - ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / ct.sum()) ** 2 / (ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / ct.sum())).sum(); return float(np.sqrt(chi2 / (ct.sum() * (min(ct.shape) - 1))))
# ---- (1) tumor-dominated niche and anatomical labels
nn_ = obs[obs.is_myeloid & obs.niche_k4.notna()].groupby("niche_k4").neoplastic_neighbor_frac.mean(); tumor_niche = nn_.idxmax(); tcells = obs[(obs.niche_k4 == tumor_niche)]
dist = cKDTree(tcells[["x", "y"]].to_numpy()).query(xy)[0]; my = obs.is_myeloid.values; out_niche = my & (obs.niche_k4.values != tumor_niche)
for nm, m in [("all cells", np.ones(len(obs), bool)), ("myeloid cells", my), ("myeloid cells outside the tumor-dominated niche", out_niche)]:
    r, p = spearmanr(t[m], dist[m]); rows.append(dict(analysis="spearman pseudotime vs distance to nearest tumor-dominated niche cell", subset=nm, n=int(m.sum()), value=r, extra=f"p={p:.1e}; tumor-dominated niche = consensus niche {int(tumor_niche)} (mean neoplastic neighbor fraction {nn_.max():.2f}, {len(tcells)} myeloid cells)"))
af = obs.af.notna().values
for nm, m in [("all cells with an anatomical label", af), ("myeloid cells with an anatomical label", af & my)]:
    g = [t[m & (obs.af.values == a)] for a in sorted(obs.af[m].unique()) if (m & (obs.af.values == a)).sum() >= 20]; H_, p = kruskal(*g); tot = ((t[m] - t[m].mean()) ** 2).sum(); btw = sum(len(x) * (x.mean() - t[m].mean()) ** 2 for x in g)
    rows.append(dict(analysis="association of pseudotime with anatomical label", subset=nm, n=int(m.sum()), value=btw / tot, extra=f"eta^2 (share of pseudotime variance explained by the label); Kruskal-Wallis H={H_:.0f}, p={p:.1e}; {len(g)} labels with at least 20 cells"))
med = obs[af].assign(t=t[af], d=dist[af]).groupby("af").agg(n=("t", "size"), median_t=("t", "median"), median_dist_to_tumor_niche=("d", "median")); med = med[med.n >= 20].sort_values("median_t")
r, p = spearmanr(med.median_t, med.median_dist_to_tumor_niche); rows.append(dict(analysis="label-level Spearman: median pseudotime vs median distance to tumor niche across anatomical labels", subset=f"{len(med)} labels", n=len(med), value=r, extra=f"p={p:.1e}"))
rows.append(dict(analysis="association of zone with consensus niche (Cramer's V)", subset="myeloid cells", n=int(my.sum()), value=cramers_v(L["zone"].values[my], obs.niche_k4.values[my]), extra=""))
rows.append(dict(analysis="association of zone with anatomical label (Cramer's V)", subset="cells with a label", n=int(af.sum()), value=cramers_v(L["zone"].values[af], obs.af.values[af]), extra=""))
med.to_csv(P(cfg, "results", f"{name}_af_pseudotime.csv")); ct = pd.crosstab(L["zone"].values[my], obs.niche_k4.values[my], normalize="columns"); ct.to_csv(P(cfg, "results", f"{name}_zone_by_niche.csv"))
# ---- (2) slide plot
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.4)); o = np.argsort(xy[:, 1]); s = 0.25
im = axs[0].scatter(xy[:, 0], xy[:, 1], c=t, s=s, cmap="Blues", rasterized=True, vmin=0, vmax=1); axs[0].set_title("LYNX pseudotime (Xenium only)", fontsize=12)
zc = {0: "#bdd0ee", 1: "#5d86c7", 2: "#12306b"}; axs[1].scatter(xy[:, 0], xy[:, 1], c=[zc[int(z)] for z in L["zone"].values], s=s, rasterized=True); axs[1].set_title("LYNX zones (Jenks, 3 zones)", fontsize=12)
for ax in axs: ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]
cb = fig.colorbar(im, ax=axs[0], fraction=0.035, pad=0.02); cb.set_label("pseudotime (0 = neoplastic-enriched end)")
for z, c in zc.items(): axs[1].scatter([], [], c=c, s=25, label=f"zone {z}")
axs[1].legend(frameon=False, loc="lower right", fontsize=9); fig.tight_layout(); os.makedirs("figures", exist_ok=True); fig.savefig(f"figures/{name}_slide.png", dpi=170); fig.savefig(f"figures/{name}_slide.pdf"); plt.close(fig)
# ---- (3) targets on the myeloid cells: ceilings and kNN recovery, same holdouts as SIMVI
d = load_xenium(cfg, ctx, ctx["S4"]["baseline_section"]); cells = d["sub"].cell.values; Lm = L.reindex(cells); tm = Lm["t"].values; zm = Lm["zone"].values.astype(int); n = len(cells)
cols = {k: Lm[k].values for k in ("t_halfA", "t_halfB", "t_knn8", "zone_halfA", "zone_halfB", "zone_knn8") if k in Lm}
pd.DataFrame({"t": tm}, index=cells).to_parquet(P(cfg, "results", f"{name}_t.parquet")); pd.DataFrame({f"z{k}": (zm == k).astype(np.float32) for k in range(3)}, index=cells).to_parquet(P(cfg, "results", f"{name}_zone_onehot.parquet"))
tcr = []; X = d["X"]
for regime in ("block", "random"):
    for rep in range(H["repeats"]):
        held = holdout_block(d["xy"], rep, H) if regime == "block" else holdout_random(d["xy"], rep, H); tr_, te = np.where(~held)[0], np.where(held)[0]; rec = dict(regime=regime, repeat=rep, n_test=len(te))
        if "t_halfA" in cols:
            A, B = cols["t_halfA"][te], cols["t_halfB"][te]; r_ = float(np.corrcoef(A, B)[0, 1]); rec.update(t_splithalf_r2=(r2(B[:, None], A[:, None]) + r2(A[:, None], B[:, None])) / 2, t_splithalf_r=r_, t_ceiling_sb=2 * r_ / (1 + r_), zone_splithalf_agreement=float(np.mean(cols["zone_halfA"][te] == cols["zone_halfB"][te])))
        if "t_knn8" in cols: rec.update(t_crossgraph_r2_knn8_to_radius=r2(tm[te][:, None], cols["t_knn8"][te][:, None]), zone_crossgraph_agreement=float(np.mean(cols["zone_knn8"][te] == zm[te])))
        mu, sd = X[tr_].mean(0), X[tr_].std(0) + 1e-6; z = lambda A_: np.clip((A_ - mu) / sd, -10, 10); pca = PCA(30, random_state=0).fit(z(X[tr_])); nb = NearestNeighbors(n_neighbors=15).fit(pca.transform(z(X[tr_]))).kneighbors(pca.transform(z(X[te])))[1]
        pt = tm[tr_][nb].mean(1); rec["t_knn_r2"] = r2(tm[te][:, None], pt[:, None]); rec["t_knn_spearman"] = float(spearmanr(tm[te], pt)[0])
        zp = np.array([np.bincount(zm[tr_][r_nb], minlength=3).argmax() for r_nb in nb]); rec["zone_knn_accuracy"] = float(np.mean(zp == zm[te])); rec["zone_majority_baseline"] = float(np.mean(zm[te] == np.bincount(zm[tr_]).argmax()))
        tcr.append(rec)
T = pd.DataFrame(tcr); T.to_csv(P(cfg, "results", f"{name}_targets.csv"), index=False); S = pd.DataFrame(rows); S.to_csv(P(cfg, "results", f"{name}_stats.csv"), index=False)
pd.set_option("display.width", 250); print(S[["analysis", "subset", "n", "value"]].round(3).to_string(index=False)); print(T.groupby("regime").mean(numeric_only=True).round(3).T.to_string()); print(log.get("single_modality_native"), "|", log.get("orientation"), "| fit seconds", round(log.get("fit_seconds", 0)))
