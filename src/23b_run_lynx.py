"""LYNX on SNU21 with Xenium as the only real modality (runs in lynx_env, Python 3.9, CPU).
1) the documented single-modality call (HeteroDataset with no query modality) is tried and its failure recorded;
2) workaround: a 'null' query modality (one constant feature per cell at the cell's own coordinates), which adds no information;
3) HeteroDataset -> HeteroAttnVGAE.fit / evaluate -> get_curve -> compute_pseudotime -> get_zonations.
Usage: 23b_run_lynx.py --epochs 100 --subgraphs 16 [--max-cells 8000] [--out lynx_snu21]"""
import os, sys, time, argparse, json, traceback, warnings, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, torch, torch.nn as nn
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--subgraphs", type=int, default=16); ap.add_argument("--max-cells", type=int, default=0); ap.add_argument("--out", default="lynx_snu21")
ap.add_argument("--latent", type=int, default=6); ap.add_argument("--hidden", type=int, default=32); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--query", default="null", choices=["null", "he"]); ap.add_argument("--interaction", action="store_true"); ap.add_argument("--legacy-null-graph", action="store_true"); a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
import lynx
print("lynx from", lynx.__file__, flush=True)
D = "/mnt/disks/gse311112/niche_transfer/data/lynx"; log = {"started": time.strftime("%F %T"), "args": vars(a)}
X = sp.load_npz(f"{D}/counts.npz").astype(np.float32); obs = pd.read_csv(f"{D}/obs.csv", index_col=0); genes = open(f"{D}/genes.txt").read().split("\n")
if a.max_cells and a.max_cells < X.shape[0]:
    keep = np.argsort(obs.x.values)[: a.max_cells]; keep = np.sort(keep); X = X[keep]; obs = obs.iloc[keep]
adata = sc.AnnData(X=X, obs=obs.copy(), var=pd.DataFrame(index=genes)); adata.obsm["spatial"] = obs[["x", "y"]].to_numpy(np.float32); adata.obs["major"] = adata.obs["major"].astype(str); n = adata.n_obs
print("cells", n, "genes", adata.n_vars, flush=True)
# ---- 1) documented single-modality call
try:
    lynx.dataset.HeteroDataset(adatas_ref=adata, adatas_query=None, n_subgraphs=2, k=8, r=50, cluster_key="major", is_weighted=True, query="NULL", query_proj_key="spatial", ref="Xenium", ref_proj_key="spatial", verbose=False)
    log["single_modality_native"] = "ran"
except Exception as e:
    log["single_modality_native"] = f"failed: {type(e).__name__}: {str(e)[:300]}"; print("native single-modality call failed:", log["single_modality_native"], flush=True)
# ---- 2) query modality: 'he' = 32 x 32 H&E patch per cell (paper recipe), 'null' = constant placeholder (ablation)
if a.query == "he":
    pat = np.load(f"{D}/he_patches_P32.npy", mmap_mode="r"); idx = np.where(np.isin(pd.read_csv(f"{D}/obs.csv", index_col=0).index.values, obs.index.values))[0]
    q = sc.AnnData(X=np.asarray(pat[idx], dtype=np.float32), obs=pd.DataFrame(index=adata.obs_names)); qname, patch_size = "HE", 32
else:
    q = sc.AnnData(X=np.ones((n, 1), np.float32), obs=pd.DataFrame(index=adata.obs_names)); qname, patch_size = "NULL", None
q.obsm["spatial"] = adata.obsm["spatial"].copy()
ds_kwargs = dict(n_subgraphs=a.subgraphs, k=8, r=50, is_weighted=True, cluster_key="major", alpha=0.5, query=qname, query_proj_key="spatial", ref="Xenium", ref_proj_key="spatial")
if a.query == "null" and a.legacy_null_graph: ds_kwargs.update(r_bigraph=5.0, is_query_grid=False)       # first (earlier) null run only; tutorial defaults otherwise
t0 = time.time(); graph_data = lynx.dataset.HeteroDataset(adatas_ref=adata, adatas_query=q, **ds_kwargs)
log["dataset_seconds"] = time.time() - t0; log["query"] = a.query; log["lynx_path"] = lynx.__file__; print(f"dataset built in {log['dataset_seconds']:.0f}s; clusters {graph_data.num_clusters}", flush=True)
dev = torch.device("cpu"); tc = lynx.config.set_train_configs(n_epochs=a.epochs, lr=1e-3, patience=20, device=dev); mc_kw = dict(graph_data=graph_data, c_hidden=a.hidden, c_latent=a.latent, act=nn.SiLU(), infer_cell_interaction=bool(a.interaction))
if patch_size: mc_kw["patch_size"] = patch_size
mc = lynx.config.set_model_configs(**mc_kw)
import pyro; pyro.clear_param_store(); model = lynx.model.HeteroAttnVGAE(mc, device=dev)
t0 = time.time(); model.fit(graph_data, tc, DEBUG=False); log["fit_seconds"] = time.time() - t0; print(f"fit {log['fit_seconds']:.0f}s", flush=True)
t0 = time.time(); res = model.evaluate(adata, q, graph_data=graph_data, device=dev); log["evaluate_seconds"] = time.time() - t0; print(f"evaluate {log['evaluate_seconds']:.0f}s; X_z {adata.obsm['X_z'].shape}", flush=True)
# ---- 3) trajectory
curve = lynx.trajectory.get_curve(adata); g = adata.uns["graph"]; tips = g["tips"]; print("principal curve: nodes", len(g["F"]), "tips", tips, flush=True)
lynx.trajectory.compute_pseudotime(adata, curve, source=int(tips[0])); t = adata.obs["t"].values.copy()
neo = (adata.obs["major"].values == "neoplastic").astype(float)
if neo.std() > 0 and np.corrcoef(t, neo)[0, 1] > 0: adata.obs["t"] = 1 - t; log["orientation"] = "flipped so that t = 0 at the neoplastic-enriched end"
else: log["orientation"] = "kept (neoplastic cells already at low t)"
lynx.utils.get_zonations(adata, n_zones=3); print("zones", adata.obs["zone"].value_counts().sort_index().to_dict(), flush=True)
flip = log["orientation"].startswith("flipped"); from jenkspy import jenks_breaks
cut = jenks_breaks(np.sort(adata.obs["t"].values), 3); zone_of = lambda tt: np.digitize(tt, cut[:-1]) - 1
out = pd.DataFrame({"t": adata.obs["t"].values, "zone": adata.obs["zone"].astype(int).values}, index=adata.obs_names)
# ---- ceilings: inference with the same trained model on (a) two disjoint random halves of each cell's radius-50 neighbors and (b) a kNN-8 graph; pseudotime from the same principal curve
from dataset import XeniumDataset
orig = XeniumDataset.__dict__["get_neighbors"].__func__ if isinstance(XeniumDataset.__dict__["get_neighbors"], staticmethod) else XeniumDataset.get_neighbors
def halved(part):
    def f(ref_coords, query_coords, is_grid=False, k=8, r=50):
        d, idx = orig(ref_coords, query_coords, is_grid=is_grid, k=k, r=r)
        if is_grid or r != 50: return d, idx
        nd, ni = [], []
        for i, (dd, ii) in enumerate(zip(d, idx)):
            others = np.where(ii != i)[0]; others = others[np.random.default_rng(1000 + i).permutation(len(others))]; sel = np.sort(np.r_[np.where(ii == i)[0], others[part::2]]); nd.append(dd[sel]); ni.append(ii[sel])
        a_d = np.empty(len(nd), dtype=object); a_i = np.empty(len(ni), dtype=object)
        for i in range(len(nd)): a_d[i] = nd[i]; a_i[i] = ni[i]
        return a_d, a_i
    return staticmethod(f)
def infer_variant(tag):
    ad2 = adata.copy(); q2 = q.copy(); model.evaluate(ad2, q2, graph_data=graph_data, device=dev); tt = ad2.obsm["X_z"]; tmp = adata.copy(); tmp.obsm["X_z"] = tt
    lynx.trajectory.compute_pseudotime(tmp, curve, source=int(tips[0])); v = tmp.obs["t"].values; v = 1 - v if flip else v
    out[f"t_{tag}"] = v; out[f"zone_{tag}"] = zone_of(v)
    for i in range(tt.shape[1]): out[f"z{i}_{tag}"] = tt[:, i]
    print("variant", tag, "done", flush=True)
for tag, part in [("halfA", 0), ("halfB", 1)]:
    XeniumDataset.get_neighbors = halved(part); infer_variant(tag)
XeniumDataset.get_neighbors = staticmethod(orig)
graph_data.is_ref_grid = True; infer_variant("knn8"); graph_data.is_ref_grid = False
for i in range(adata.obsm["X_z"].shape[1]): out[f"z{i}"] = adata.obsm["X_z"][:, i]
log["jenks_cutoffs"] = [float(c) for c in cut]; out.to_csv(f"{D}/{a.out}_cells.csv"); json.dump(log, open(f"{D}/{a.out}_log.json", "w"), indent=1, default=str); print("LYNX done", flush=True)
