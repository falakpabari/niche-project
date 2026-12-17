"""ENVI baseline on SNU21 (run with the isolated environment: <isolated env>/bin/python make_baseline_envi.py [folds]).
Writes results_baseline_envi.csv and results_baseline_envi_predictions fold by fold (so a partial run is usable). Not a notebook builder: the notebook experiments/09_transfer_lopo/baseline_envi.ipynb is built from this script's log and CSV by make_baseline_envi_nb.py."""
import sys, os, time, json, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import scenvi
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
FOLDS = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]
EN = "../../notebook_data/snu21_envi/"; SN = "../../notebook_data/snu21/"
X = sp.load_npz(EN + "envi_counts.npz").tocsr().astype(np.float32); obs = pd.read_csv(EN + "envi_obs.csv"); held = json.load(open(EN + "envi_heldout_tiles.json")); genes = open(SN + "genes.txt").read().split("\n")
scX = np.load(SN + "scrna_expr.npy"); scM = pd.read_csv(SN + "scrna_meta.csv"); Y = np.load(SN + "xenium_composition.npy"); ceil = json.load(open(SN + "ceiling.json"))["composition"]["block"]["mean"]
types = json.load(open(SN + "composition_columns.json"))["columns"]
print("cells", X.shape, "scRNA", scX.shape, "ceiling (block)", round(ceil, 3), "types", types, flush=True)
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
from scipy.stats import spearmanr
def spm(p, y): return float(np.nanmean([spearmanr(p[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))
# scRNA: the repository holds only log1p(CPM 10,000) of the SNU21 scRNA (log2 CPM in the atlas), so expm1 gives CPM-scale pseudo-counts; ENVI is given these rounded values
sc_counts = np.round(np.expm1(scX)).astype(np.float32); sc_ad = ad.AnnData(sc_counts); sc_ad.var_names = genes; sc_ad.obs["batch"] = "scrna"
mrow = obs.myeloid_row.values; is_m = obs.is_myeloid.values == 1; order_m = np.argsort(mrow[is_m]); myel_idx = np.where(is_m)[0][order_m]       # row of the i-th myeloid cell of xenium_meta in the all-cell table
rows = []
for fold in FOLDS:
    t_fold = time.time(); te_all = np.isin(obs.tile.values, held[str(fold)]); tr_all = ~te_all
    te_my = te_all[myel_idx]; tr_my = ~te_my; y = Y[te_my]
    spat = ad.AnnData(np.asarray(X[tr_all].todense(), dtype=np.float32)); spat.var_names = genes; spat.obsm["spatial"] = obs.loc[tr_all, ["x", "y"]].values; spat.obs["cell_type"] = obs.major.values[tr_all]; spat.obs["batch"] = "xenium"; spat.obs_names = obs.cell_id.values[tr_all]
    t0 = time.time(); envi = scenvi.ENVI(spatial_data=spat, sc_data=sc_ad.copy()); t_init = time.time() - t0
    t0 = time.time(); envi.train(training_steps=int(os.environ.get('ENVI_STEPS', 10000)) if os.environ.get('ENVI_STEPS') else 10000); t_train = time.time() - t0
    t0 = time.time(); envi.latent_rep(); envi.infer_niche_covet(); envi.infer_niche_celltype(cell_type_key="cell_type"); t_post = time.time() - t0
    # held-out myeloid cells: spatial-encoder latent -> decoded COVET (as ENVI does for scRNA) -> kNN-5 regression on the training spatial cells' COVET (ENVI's niche reconstruction)
    te_cells = myel_idx[te_my]; tr_cells = myel_idx[tr_my]; Xte = np.asarray(X[te_cells].todense())
    lat_te = np.asarray(envi.encode(Xte, mode="spatial")); cov_te = np.asarray(envi.decode_cov(lat_te)); cov_te = cov_te.reshape(len(cov_te), -1)
    niche_tr = envi.spatial_data.obsm["cell_type_niche"]; cols = list(niche_tr.columns); reg = KNeighborsRegressor(n_neighbors=5).fit(envi.spatial_data.obsm["COVET_SQRT"].reshape(envi.spatial_data.shape[0], -1), niche_tr.values)
    p_env = reg.predict(cov_te); keep = [cols.index(t) for t in types]; p_env = p_env[:, keep]; p_env = p_env / np.maximum(p_env.sum(1, keepdims=True), 1e-9)       # drop the 'unlabeled' column and renormalize, as for the other targets
    # ridge head on the latent, trained on the paired (training-block) myeloid cells with their measured Delaunay-50 composition
    pos_tr = pd.Series(np.arange(spat.shape[0]), index=spat.obs_names)[obs.cell_id.values[tr_cells]].values; lat_tr = envi.spatial_data.obsm["envi_latent"][pos_tr]
    rg = RidgeCV(alphas=np.logspace(-1, 4, 11), cv=5, scoring="neg_mean_squared_error").fit(lat_tr, Y[tr_my]); p_rg = np.clip(rg.predict(lat_te), 0, 1)
    # ENVI's own target: composition of the 8 nearest cells (all types, unlabeled dropped) of each held-out myeloid cell, computed on the full section
    from scipy.spatial import cKDTree
    xy_all = obs[["x", "y"]].values; nb = cKDTree(xy_all).query(xy_all[te_cells], k=9)[1][:, 1:]; lab = obs.major.values; K8 = np.zeros((len(te_cells), len(types)))
    for j, t in enumerate(types): K8[:, j] = (lab[nb] == t).sum(1)
    K8 = K8 / np.maximum(K8.sum(1, keepdims=True), 1)
    rows.append(dict(fold=fold, n_train_spatial=int(tr_all.sum()), n_test_myeloid=int(te_my.sum()), seconds_init=t_init, seconds_train=t_train, seconds_post=t_post, seconds_total=time.time() - t_fold, ridge_alpha=float(rg.alpha_),
                     niche_r2=r2(y, p_env), niche_fraction=r2(y, p_env) / ceil, niche_spearman=spm(p_env, y), niche_r2_vs_knn8=r2(K8, p_env), head_r2=r2(y, p_rg), head_fraction=r2(y, p_rg) / ceil, head_spearman=spm(p_rg, y), knn8_r2_vs_delaunay=r2(y, K8)))
    pd.DataFrame(rows).to_csv(os.environ.get("ENVI_OUT", "results_baseline_envi.csv"), index=False); print(fold, {k: round(v, 3) for k, v in rows[-1].items()}, flush=True)
