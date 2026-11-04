"""Step 4a: composition under 'count' vs 'exclude' treatment of unannotated neighbors, consensus coarse niches at fixed k (KMeans on composition
averaged over Delaunay-50, kNN-10, radius-50), ARI across graphs / patients / treatments, and the authors' anatomical labels (AF) as an external level.
Saves composition arrays for step 4b. Usage: 05_consensus_niches.py"""
import sys, os, re, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI, silhouette_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); S4 = cfg["step4"]; N = cfg["niches"]; HD = chash(cfg, "data"); HG = chash(cfg, "data", "graph"); HS = chash(cfg, "data", "graph", "niches", "step4")
secs = list(cfg["data"]["sections"]); LV = N["label_level"]; GR = S4["consensus_graphs"]; MODES = S4["unlabeled_modes"]; KS = S4["fixed_k"]; seed = N["seed"]
pat = {s: cfg["data"]["sections"][s]["patient"] for s in secs}
OBS = {s: sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{s}_{HD}.h5ad"), backed="r").obs[["x_centroid", "y_centroid", LV, "celltype", "is_myeloid"]].copy() for s in secs}
types = sorted(set(pd.concat(OBS.values())[LV].astype(str)) - {"unlabeled"}) + ["unlabeled"]; tix = {t: i for i, t in enumerate(types)}

# ---------- composition
ids, comp, nnb = [], {(m, g): [] for m in MODES for g in GR}, {(m, g): [] for m in MODES for g in GR}
for s in secs:
    o = OBS[s]; my = np.where(o["is_myeloid"].values)[0]
    T = sp.csr_matrix((np.ones(len(o)), (np.arange(len(o)), o[LV].astype(str).map(tix).values)), shape=(len(o), len(types)))
    ids += [(s, o.index[i]) for i in my]
    for g in GR:
        G = sp.load_npz(P(cfg, "intermediate", "graphs", f"{s}_{g}_{HG}.npz")).tocsr(); C = (G[my] @ T).toarray()
        with np.errstate(invalid="ignore", divide="ignore"):
            comp[("count", g)].append(C / C.sum(1, keepdims=True)); nnb[("count", g)].append(C.sum(1))
            Cl = C[:, :-1]; comp[("exclude", g)].append(Cl / Cl.sum(1, keepdims=True)); nnb[("exclude", g)].append(Cl.sum(1))
ids = pd.MultiIndex.from_tuples(ids, names=["section", "cell"])
comp = {k: np.vstack(v) for k, v in comp.items()}; nnb = {k: np.concatenate(v) for k, v in nnb.items()}
valid = np.all([nnb[k] >= 1 for k in nnb], axis=0); print("myeloid cells", len(ids), "valid in all graphs and modes", valid.sum(), flush=True)
ids = ids[valid]; comp = {k: v[valid] for k, v in comp.items()}
tab = pd.DataFrame(index=ids).reset_index(); tab["patient"] = tab.section.map(pat)
sub = pd.concat([OBS[s].loc[tab.cell[tab.section == s], ["celltype", "x_centroid", "y_centroid"]].assign(section=s) for s in secs]); tab["subtype"] = sub["celltype"].values
tab["x"] = sub["x_centroid"].values; tab["y"] = sub["y_centroid"].values
tab["unlabeled_frac"] = comp[("count", GR[0])][:, -1]
types_ex = types[:-1]

# ---------- anatomical labels (AF)
meta = pd.read_csv(os.path.join(cfg["paths"]["root"], cfg["paths"]["labels_csv"]), low_memory=False).set_index("bc", drop=False)
def load_bins(f):
    d = pd.read_csv(os.path.join(cfg["paths"]["root"], S4["af_dir"], f), usecols=lambda c: c in ("geometry", "Assigned_AF", "sample"))
    xy = np.array([[float(v) for v in re.findall(r"-?\d+\.?\d*", g)][:6] for g in d.geometry]); d["xmin"] = xy[:, 0]; d["ymin"] = xy[:, 1]; d["xmax"] = xy[:, 2]; d["ymax"] = xy[:, 5]; return d
def af_lookup(b, x, y):
    w = np.median(b.xmax - b.xmin); x0, y0 = b.xmin.min(), b.ymin.min(); key = lambda i, j: i.astype(np.int64) * 1_000_003 + j.astype(np.int64)
    t = dict(zip(key(np.floor((b.xmin.values - x0) / w + .5), np.floor((b.ymin.values - y0) / w + .5)), b.Assigned_AF.values))
    return np.array([t.get(k, None) for k in key(np.floor((x - x0) / w), np.floor((y - y0) / w))], dtype=object)
af = pd.Series(index=range(len(tab)), dtype=object); bins = {f: load_bins(f) for f in set(S4["af_files"].values())}
for s in secs:
    p = pat[s]; b = bins[S4["af_files"][p]]
    if p in ("SNU18", "SNU25"): b = b[b["sample"] == ("SNU18" if s == "S6" else s)]
    m = tab.section == s; mm = meta[meta["sample"] == cfg["data"]["sections"][s]["sample"]].loc[tab.cell[m]]; cx = ((mm.x1 + mm.x2) / 2).values; cy = ((mm.y1 + mm.y2) / 2).values
    af[m.values] = af_lookup(b, cx, cy)
tab["af"] = af.values; print("AF coverage per section:", tab.groupby("section")["af"].apply(lambda v: round(v.notna().mean(), 3)).to_dict(), flush=True)

# ---------- consensus + fixed-k clustering
def km(X, k): return KMeans(k, n_init=S4["kmeans_n_init"], random_state=seed).fit(X)
cons = {m: np.mean([comp[(m, g)] for g in GR], axis=0) for m in MODES}
lab = {}; rows_g, rows_p, rows_m, rows_af, rows_sum = [], [], [], [], []
for m in MODES:
    for k in KS:
        L = km(cons[m], k).labels_; lab[(m, "consensus", k)] = L
        for g in GR: lab[(m, g, k)] = km(comp[(m, g)], k).labels_
        # across graphs (fixed k)
        for i, g1 in enumerate(GR):
            rows_g.append(dict(mode=m, k=k, a=g1, b="consensus", ari=ARI(lab[(m, g1, k)], L)))
            for g2 in GR[i + 1:]: rows_g.append(dict(mode=m, k=k, a=g1, b=g2, ari=ARI(lab[(m, g1, k)], lab[(m, g2, k)])))
        # across patients: fit on A (consensus composition), assign B by nearest centroid, vs independent clustering of B
        pats = sorted(tab.patient.unique()); idx = {p: np.where(tab.patient.values == p)[0] for p in pats}
        ind = {p: km(cons[m][idx[p]], k) for p in pats}
        for a in pats:
            for b in pats:
                if a != b: rows_p.append(dict(mode=m, k=k, fit_on=a, assigned_to=b, ari=ARI(ind[b].labels_, ind[a].predict(cons[m][idx[b]]))))
        # external: authors' anatomical labels
        ok = tab.af.notna().values
        for p in pats + ["all"]:
            sel = ok if p == "all" else ok & (tab.patient.values == p)
            rows_af.append(dict(mode=m, k=k, patient=p, n=int(sel.sum()), ari=ARI(tab.af.values[sel], L[sel]), nmi=NMI(tab.af.values[sel], L[sel])))
        rows_sum.append(dict(mode=m, k=k, silhouette=silhouette_score(cons[m], L, sample_size=20000, random_state=seed)))
        print(m, "k", k, "done", flush=True)
# across unannotated treatments, and the tissue-edge niche
rows_t, rows_e = [], []
for k in KS:
    Lc, Le = lab[("count", "consensus", k)], lab[("exclude", "consensus", k)]; rows_t.append(dict(k=k, ari_count_vs_exclude=ARI(Lc, Le)))
    mean_unl = pd.Series(tab.unlabeled_frac.values).groupby(Lc).mean(); e = int(mean_unl.idxmax()); sel = Lc == e
    ct = pd.crosstab(Lc[sel], Le[sel]).iloc[0] / sel.sum()
    rows_e.append(dict(k=k, edge_niche=e, n_cells=int(sel.sum()), share_of_all=sel.mean(), mean_unlabeled_frac_edge=mean_unl[e], mean_unlabeled_frac_other=float(tab.unlabeled_frac.values[~sel].mean()),
                       largest_exclude_niche_share=float(ct.max()), exclude_niche_of_largest=int(ct.idxmax()), cells_with_unl_ge_0_3=float((tab.unlabeled_frac.values >= .3).mean()), edge_niche_ge_0_3_share=float((tab.unlabeled_frac.values[sel] >= .3).mean())))
res = {n: pd.DataFrame(r) for n, r in [("ari_across_graphs_fixed_k", rows_g), ("ari_across_patients_fixed_k", rows_p), ("ari_vs_anatomical_labels", rows_af), ("consensus_silhouette", rows_sum),
                                        ("ari_count_vs_exclude", rows_t), ("edge_niche_dependence", rows_e)]}
for n, d in res.items(): d.to_csv(P(cfg, "results", f"{n}_{HS}.csv"), index=False)
# save for step 4b
out = tab.copy()
for m in MODES:
    for k in KS: out[f"niche_{m}_k{k}"] = lab[(m, "consensus", k)]
out.to_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet"))
np.savez_compressed(P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), types=np.array(types), **{f"{m}__{g}": comp[(m, g)] for m in MODES for g in GR})
log_runs(cfg, [dict(step="05_consensus", config_hash=HS, section="pooled", setting=f"{r.mode}_k{r.k}_{r.a}_vs_{r.b}", metric="ari", value=r.ari) for r in res["ari_across_graphs_fixed_k"].itertuples()])

# ---------- figures (default mode)
dm = cfg["reporting"]["default_unlabeled_mode"]; cm = plt.get_cmap("tab10")
fig, axs = plt.subplots(1, len(KS), figsize=(5.2 * len(KS), 4.6))
for ax, k in zip(np.atleast_1d(axs), KS):
    L = lab[(dm, "consensus", k)]; mu = pd.DataFrame(comp[(dm, GR[0])], columns=types if dm == "count" else types_ex).groupby(L).mean(); cn = pd.Series(L).value_counts().sort_index()
    im = ax.imshow(mu.values, cmap="Blues", aspect="auto", vmin=0, vmax=.5); ax.set_xticks(range(mu.shape[1])); ax.set_xticklabels(mu.columns, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(k)); ax.set_yticklabels([f"{i} (n={cn[i]:,})" for i in mu.index], fontsize=8); ax.set_title(f"consensus niches, k={k} ({dm})", fontsize=10)
    for i in range(mu.shape[0]):
        for j in range(mu.shape[1]): ax.text(j, i, f"{mu.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if mu.values[i, j] > .3 else "black")
fig.tight_layout(); save_fig(fig, cfg, "consensus_niche_composition"); plt.close(fig)
k = 4; ok = tab.af.notna().values; ct = pd.crosstab(lab[(dm, "consensus", k)][ok], tab.af.values[ok], normalize="index")
fig, ax = plt.subplots(figsize=(8, 3.4)); im = ax.imshow(ct.values, cmap="Blues", aspect="auto"); ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(k)); ax.set_yticklabels([f"niche {i}" for i in ct.index])
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]): ax.text(j, i, f"{ct.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if ct.values[i, j] > .4 else "black")
ax.set_title("consensus niches (k=4) vs authors' anatomical labels (row-normalized)"); fig.tight_layout(); save_fig(fig, cfg, "consensus_niches_vs_anatomical"); plt.close(fig)
for s in secs:
    o = OBS[s]; fig, axs = plt.subplots(1, len(KS), figsize=(5.5 * len(KS), 5 * np.ptp(o.y_centroid) / max(np.ptp(o.x_centroid), 1) + .5))
    for ax, kk in zip(np.atleast_1d(axs), KS):
        ax.scatter(o.x_centroid, o.y_centroid, s=.2, c="#dddddd", rasterized=True); m_ = (tab.section == s).values; L = lab[(dm, "consensus", kk)][m_]
        ax.scatter(tab.x[m_], tab.y[m_], s=1.2, c=[cm(int(i) % 10) for i in L], rasterized=True); ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{s}: consensus niches k={kk}")
    fig.tight_layout(); save_fig(fig, cfg, f"consensus_niches_{s}"); plt.close(fig)
print("STEP4a done")
