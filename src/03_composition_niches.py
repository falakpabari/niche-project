"""Step 3: neighbor-type composition for myeloid cells under every graph setting, composition-based niches (Leiden),
threshold tables, niche stability across graph settings and across patients, plots.
Resumable per setting (parquet with config hash). Usage: 03_composition_niches.py [section ...]"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, anndata as ad_
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); N = cfg["niches"]; HD = chash(cfg, "data"); HG = chash(cfg, "data", "graph"); HN = chash(cfg, "data", "graph", "niches")
secs = sys.argv[1:] or list(cfg["data"]["sections"]); names = setting_names(cfg); LV = N["label_level"]
sc.settings.verbosity = 0

# ---- load sections and graphs
A = {}; OBS = {}
for s in secs:
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{s}_{HD}.h5ad"), backed="r"); o = ad.obs[["x_centroid", "y_centroid", LV, "is_myeloid", "patient", "section", "celltype"]].copy(); OBS[s] = o
types = sorted(set(pd.concat(OBS.values())[LV].astype(str)) - {"unlabeled"}) + ["unlabeled"]
tix = {t: i for i, t in enumerate(types)}
def composition(s, nm):
    """counts of neighbor types for myeloid cells: returns (frac matrix [n_my x types], degree, myeloid index)"""
    G = sp.load_npz(P(cfg, "intermediate", "graphs", f"{s}_{nm}_{HG}.npz")).tocsr()
    o = OBS[s]; my = np.where(o["is_myeloid"].values)[0]
    T = sp.csr_matrix((np.ones(len(o)), (np.arange(len(o)), o[LV].astype(str).map(tix).values)), shape=(len(o), len(types)))
    C = (G[my] @ T).toarray(); deg = C.sum(1)
    return C, deg, my

def leiden_labels(X, res, seed):
    """Leiden on a kNN graph of the *unique* composition vectors (small neighborhoods repeat vectors exactly, and a kNN graph
    on duplicates fragments into isolated groups); labels are mapped back to every cell."""
    Xu, inv = np.unique(np.round(X, 6), axis=0, return_inverse=True); inv = inv.ravel()
    a = ad_.AnnData(Xu.astype(np.float32)); sc.pp.neighbors(a, n_neighbors=min(N["composition_knn"], len(Xu) - 1), use_rep="X", random_state=seed)
    sc.tl.leiden(a, resolution=res, random_state=seed, flavor="igraph", n_iterations=2, directed=False)
    return a.obs["leiden"].astype(int).values[inv]

out_lab = P(cfg, "intermediate", "niches", f"niche_labels_{HN}.parquet")
thr_rows, res_rows, labels, XS = [], [], {}, {}
cache = P(cfg, "intermediate", "niches", f"setting_results_{HN}.pkl")
cached = pd.read_pickle(cache) if os.path.exists(cache) else {}
for nm in names:
    if nm in cached and set(cached[nm]["sections"]) == set(secs):
        thr_rows += cached[nm]["thr"]; res_rows += cached[nm]["res"]; labels[nm] = cached[nm]["labels"]; XS[nm] = cached[nm]["X"]; continue
    t0 = time.time(); Fs, ids = [], []
    for s in secs:
        C, deg, my = composition(s, nm); keep = deg >= N["min_neighbors"]
        F = C[keep] / deg[keep, None]; Fs.append(F); ids += [(s, OBS[s].index[my[k]]) for k in np.where(keep)[0]]
        nt = (C[keep][:, :-1] / deg[keep, None] )   # exclude 'unlabeled' when counting types
        for th in N["presence_thresholds"]:
            n = (nt >= th).sum(1); n_drop = int((~keep).sum())
            thr_rows.append(dict(setting=nm, section=s, threshold=th, n_myeloid=len(my), n_no_neighbors=n_drop, n_1=int((n == 1).sum()), n_2=int((n == 2).sum()), n_3=int((n == 3).sum()), n_4plus=int((n >= 4).sum()), n_0=int((n == 0).sum())))
    X = np.vstack(Fs); best = None; pooled = []
    for r in N["leiden_resolutions"]:
        lab = leiden_labels(X, r, N["seed"]); k = len(set(lab))
        sil = silhouette_score(X, lab, sample_size=min(N["silhouette_sample"], len(X)), random_state=N["seed"]) if k > 1 else np.nan
        res_rows.append(dict(setting=nm, resolution=r, n_clusters=k, silhouette=sil)); pooled.append((r, lab, k, sil))
    r, lab, k, sil = max(pooled, key=lambda t: (-1 if np.isnan(t[3]) else t[3]))
    labels[nm] = pd.DataFrame({"section": [i[0] for i in ids], "cell": [i[1] for i in ids], "niche": lab, "resolution": r}); XS[nm] = X
    cached[nm] = dict(sections=secs, thr=[t for t in thr_rows if t["setting"] == nm], res=[t for t in res_rows if t["setting"] == nm], labels=labels[nm], X=X)
    pd.to_pickle(cached, cache); print(nm, "best res", r, "k", k, f"silhouette {sil:.3f}", f"{time.time()-t0:.0f}s", flush=True)
thr = pd.DataFrame(thr_rows); res = pd.DataFrame(res_rows)
thr.to_csv(P(cfg, "results", f"threshold_types_{HN}.csv"), index=False); res.to_csv(P(cfg, "results", f"leiden_silhouette_{HN}.csv"), index=False)

# ---- ARI across graph settings (pooled labels, aligned on cells)
base = labels[N["default_setting"]].set_index(["section", "cell"])["niche"]
rows = []
for ref in [N["default_setting"], "radius_50"]:
    b = labels[ref].set_index(["section", "cell"])["niche"]
    for nm in names:
        o = labels[nm].set_index(["section", "cell"])["niche"]; idx = b.index.intersection(o.index)
        rows.append(dict(reference=ref, setting=nm, n_cells=len(idx), ari=adjusted_rand_score(b.loc[idx], o.loc[idx]),
                         k_ref=b.nunique(), k_setting=o.nunique()))
ari = pd.DataFrame(rows); ari.to_csv(P(cfg, "results", f"niche_ari_across_graphs_{HN}.csv"), index=False)
dl = labels[N["default_setting"]]; dl.to_parquet(out_lab)
# ---- across patients (default graph): fit on one patient, assign to others by nearest centroid, ARI vs independent clustering
X = XS[N["default_setting"]]
dl = dl.copy(); dl["patient"] = dl["section"].map({s: cfg["data"]["sections"][s]["patient"] for s in secs}); pats = sorted(dl["patient"].unique())
rstar = float(dl["resolution"].iloc[0]); sub = {p: np.where(dl["patient"].values == p)[0] for p in pats}
ind = {p: leiden_labels(X[sub[p]], rstar, N["seed"]) for p in pats}
mat = pd.DataFrame(index=pats, columns=pats, dtype=float)
for a in pats:
    cent = {c: X[sub[a]][ind[a] == c].mean(0) for c in set(ind[a])}; C = np.stack(list(cent.values())); ck = np.array(list(cent.keys()))
    for b in pats:
        if a == b: mat.loc[a, b] = np.nan; continue
        d = ((X[sub[b]][:, None, :] - C[None]) ** 2).sum(-1); pred = ck[d.argmin(1)]
        mat.loc[a, b] = adjusted_rand_score(ind[b], pred)
mat.index.name = "fit_on"; mat.to_csv(P(cfg, "results", f"niche_ari_across_patients_{HN}.csv"))
log_runs(cfg, [dict(step="03_niches", config_hash=HN, section="pooled", setting=r.setting, metric="best_silhouette", value=r.silhouette) for r in res.sort_values("silhouette").groupby("setting").tail(1).itertuples()] +
              [dict(step="03_niches", config_hash=HN, section="pooled", setting=r.setting, metric=f"ari_vs_{r.reference}", value=r.ari) for r in ari.itertuples()])

# ---- figures: composition heatmap (default), threshold bars, niches on slides
mu = pd.DataFrame(X, columns=types).groupby(dl["niche"].values).mean(); cnt = dl["niche"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 0.55 * len(mu) + 2)); im = ax.imshow(mu.values, cmap="Blues", aspect="auto"); ax.set_xticks(range(len(types))); ax.set_xticklabels(types, rotation=60, ha="right")
ax.set_yticks(range(len(mu))); ax.set_yticklabels([f"niche {i} (n={cnt[i]:,})" for i in mu.index]); plt.colorbar(im, label="mean neighbor fraction")
for i in range(mu.shape[0]):
    for j in range(mu.shape[1]): ax.text(j, i, f"{mu.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if mu.values[i, j] > .5 else "black")
ax.set_title(f"Niche composition, {N['default_setting']}, resolution {rstar}, {len(mu)} niches"); save_fig(fig, cfg, "niche_composition_heatmap"); plt.close(fig)
cm = plt.get_cmap("tab10"); 
for s in secs:
    o = OBS[s]; d = dl[dl.section == s].set_index("cell"); fig, ax = plt.subplots(figsize=(8, 8 * np.ptp(o.y_centroid) / max(np.ptp(o.x_centroid), 1)))
    ax.scatter(o.x_centroid, o.y_centroid, s=0.3, c="#dddddd", rasterized=True)
    m = o.loc[d.index]; ax.scatter(m.x_centroid, m.y_centroid, s=1.5, c=[cm(int(i) % 10) for i in d["niche"]], rasterized=True)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_title(f"{s}: myeloid-cell niches ({N['default_setting']})"); ax.set_xticks([]); ax.set_yticks([])
    for i in sorted(set(d["niche"])): ax.scatter([], [], c=[cm(int(i) % 10)], s=20, label=f"niche {i}")
    ax.legend(frameon=False, fontsize=8, markerscale=1.5); save_fig(fig, cfg, f"niches_{s}"); plt.close(fig)
print("STEP3 composition/niches done")
