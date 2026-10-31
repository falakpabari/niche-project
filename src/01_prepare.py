"""Build one AnnData per section: raw counts for the 348 genes, centroids (um), the authors' labels, patient.
Output: intermediate/h5ad/{section}_{hash}.h5ad (skipped if it exists). Usage: 01_prepare.py [section ...]"""
import sys, os, numpy as np, pandas as pd, scanpy as sc
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); H = chash(cfg, "data")
lab = pd.read_csv(os.path.join(cfg["paths"]["root"], cfg["paths"]["labels_csv"]), low_memory=False)
want = sys.argv[1:] or list(cfg["data"]["sections"])
for sec in want:
    sp = cfg["data"]["sections"][sec]
    out = P(cfg, "intermediate", "h5ad", f"{sec}_{H}.h5ad")
    if os.path.exists(out): print("skip", out); continue
    t0 = time.time(); d = os.path.join(cfg["paths"]["root"], cfg["paths"]["xenium_extracted"], sp["dir"])
    ad = sc.read_10x_h5(os.path.join(d, "cell_feature_matrix.h5"), gex_only=True); ad.var_names_make_unique()
    cells = pd.read_csv(os.path.join(d, "cells.csv.gz")).set_index("cell_id").loc[ad.obs_names]
    ad.obs = cells[["x_centroid", "y_centroid", "transcript_counts", "cell_area", "nucleus_area"]].copy()
    ad.obsm["spatial"] = ad.obs[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
    L = lab[lab["sample"] == sp["sample"]].set_index("bc")[["celltype", "major", "combine"]]
    ad.obs = ad.obs.join(L); ad.obs["annotated"] = ad.obs_names.isin(L.index)
    for c_ in ["celltype", "major", "combine"]: ad.obs.loc[ad.obs["annotated"], c_] = ad.obs.loc[ad.obs["annotated"], c_].fillna(cfg["data"]["fill_missing_label"])
    n_all = ad.n_obs
    if cfg["data"]["keep_only_annotated"]: ad = ad[ad.obs["annotated"]].copy()
    if cfg["data"]["qc_filter"]: ad = ad[ad.obs["transcript_counts"] >= cfg["data"]["min_total_counts"]].copy()
    ad.obs["section"] = sec; ad.obs["patient"] = sp["patient"]
    ad.obs["is_myeloid"] = ad.obs["major"].isin(cfg["data"]["myeloid_major"])
    ad.layers["counts"] = ad.X.copy()
    ad.write_h5ad(out, compression="gzip")
    n_my = int(ad.obs["is_myeloid"].sum())
    log_runs(cfg, [dict(step="01_prepare", config_hash=H, section=sec, setting="", metric=m, value=v)
                   for m, v in [("n_cells_file", n_all), ("n_cells_kept", ad.n_obs), ("n_genes", ad.n_vars), ("n_myeloid", n_my), ("seconds", round(time.time() - t0, 1))]])
    print(sec, "cells", ad.n_obs, "of", n_all, "myeloid", n_my, "->", out)
