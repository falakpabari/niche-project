"""Step 3 (alternative niche definitions): BANKSY and CellCharter at their default settings, per section, evaluated on myeloid cells
against the composition-based niches (default graph). Failures are recorded, not fatal. Usage: 04_alt_niches.py [section ...]"""
import sys, os, traceback, numpy as np, pandas as pd, scanpy as sc, squidpy as sq
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); N = cfg["niches"]; HD = chash(cfg, "data"); HN = chash(cfg, "data", "graph", "niches")
secs = sys.argv[1:] or list(cfg["data"]["sections"]); sc.settings.verbosity = 0
lab = pd.read_parquet(P(cfg, "intermediate", "niches", f"niche_labels_{HN}.parquet")); K = lab["niche"].nunique()
out = []; labs_out = []

def banksy_labels(ad):
    from banksy.initialize_banksy import initialize_banksy
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.main import banksy_matrix_to_adata
    ad = ad.copy(); ad.obs["xcoord"] = ad.obsm["spatial"][:, 0]; ad.obs["ycoord"] = ad.obsm["spatial"][:, 1]
    keys = ("xcoord", "ycoord", "coord_xy"); ad.obsm["coord_xy"] = ad.obsm["spatial"]
    d = initialize_banksy(ad, keys, num_neighbours=15, nbr_weight_decay="scaled_gaussian", max_m=1, plt_edge_hist=False, plt_nbr_weights=False, plt_theta=False)
    d, _ = generate_banksy_matrix(ad, d, lambda_list=[0.8], max_m=1, verbose=False)   # BANKSY default for domain segmentation: lambda 0.8
    b = banksy_matrix_to_adata(ad, d)  if False else None
    # locate the BANKSY-matrix AnnData in the returned dict
    def find(o):
        import anndata
        if isinstance(o, anndata.AnnData): return o
        if isinstance(o, dict):
            for v in o.values():
                r = find(v)
                if r is not None: return r
    b = find(d["scaled_gaussian"]) if "scaled_gaussian" in d else find(d)
    sc.pp.pca(b, n_comps=20, random_state=0); sc.pp.neighbors(b, n_neighbors=50, use_rep="X_pca", random_state=0)
    sc.tl.leiden(b, resolution=0.7, random_state=0, flavor="igraph", n_iterations=2, directed=False)   # default resolution 0.7
    return pd.Series(b.obs["leiden"].astype(int).values, index=b.obs_names)

def cellcharter_labels(ad):
    import cellcharter as cc
    ad = ad.copy(); sc.pp.pca(ad, n_comps=20, random_state=0)
    sq.gr.spatial_neighbors(ad, coord_type="generic", delaunay=True, spatial_key="spatial")
    cc.gr.remove_long_links(ad)                                     # default percentile 99
    cc.gr.aggregate_neighbors(ad, n_layers=3, use_rep="X_pca", out_key="X_cellcharter")   # default 3 layers, mean aggregation
    g = cc.tl.Cluster(n_clusters=K, random_state=0, trainer_params=dict(accelerator="cpu", enable_progress_bar=False, enable_model_summary=False, logger=False))
    g.fit(ad, use_rep="X_cellcharter"); return pd.Series(g.predict(ad, use_rep="X_cellcharter").astype(int), index=ad.obs_names)

for s in secs:
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{s}_{HD}.h5ad"))
    ad.X = ad.layers["counts"].copy(); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    ref = lab[lab.section == s].set_index("cell")["niche"]
    for method, fn in [("banksy", banksy_labels), ("cellcharter", cellcharter_labels)]:
        t0 = time.time()
        try:
            y = fn(ad); idx = ref.index.intersection(y.index)
            ari = adjusted_rand_score(ref.loc[idx], y.loc[idx]); nmi = normalized_mutual_info_score(ref.loc[idx], y.loc[idx])
            out.append(dict(section=s, method=method, n_myeloid=len(idx), n_clusters_all_cells=y.nunique(), n_clusters_myeloid=y.loc[idx].nunique(), n_composition_niches=ref.loc[idx].nunique(), ari=ari, nmi=nmi, seconds=round(time.time() - t0), status="ok"))
            labs_out.append(pd.DataFrame({"section": s, "method": method, "cell": y.index, "label": y.values}))
            print(s, method, f"ARI {ari:.3f} NMI {nmi:.3f} k_all={y.nunique()}", f"{time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            out.append(dict(section=s, method=method, status="FAILED: " + repr(e)[:200])); print(s, method, "FAILED", repr(e)[:300]); traceback.print_exc()
r = pd.DataFrame(out); r.to_csv(P(cfg, "results", f"alt_niches_ari_{HN}.csv"), index=False)
if labs_out: pd.concat(labs_out).to_parquet(P(cfg, "intermediate", "niches", f"alt_niche_labels_{HN}.parquet"))
log_runs(cfg, [dict(step="04_alt_niches", config_hash=HN, section=x["section"], setting=x["method"], metric="ari_vs_composition", value=x.get("ari", np.nan)) for x in out])
print("STEP3 alt niches done")
