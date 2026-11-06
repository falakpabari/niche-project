"""SIMVI on SNU21 (runs in the separate simvi_env). Input from 10a. Output: data/simvi/simvi_latents.npz (z intrinsic, s spatial-induced, plus latents on half-neighbor graphs and on a Delaunay-50 graph for ceilings).
Usage: 10b_run_simvi.py --epochs 50 --mae-epochs 15 [--time-test]"""
import sys, os, time, argparse, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, torch
from pytorch_lightning.utilities.seed import seed_everything
from simvi.model import SimVI
ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--mae-epochs", type=int, default=15); ap.add_argument("--time-test", action="store_true"); ap.add_argument("--max-cells", type=int, default=0); ap.add_argument("--out", default="simvi_latents.npz"); ap.add_argument("--dir", default="simvi", help="data subfolder written by 10a (simvi, simvi_<tag>)"); ap.add_argument("--no-delaunay", action="store_true"); a = ap.parse_args()
D = f"/mnt/disks/gse311112/niche_transfer/data/{a.dir}"; torch.set_num_threads(int(os.environ.get("NT_THREADS", "16")))
X = sp.load_npz(f"{D}/counts.npz").astype(np.float32); obs = pd.read_csv(f"{D}/obs.csv", index_col=0); genes = open(f"{D}/genes.txt").read().split("\n")
if a.max_cells and a.max_cells < X.shape[0]:
    keep = np.sort(np.random.default_rng(0).choice(X.shape[0], a.max_cells, replace=False)); X = X[keep]; obs = obs.iloc[keep]
adata = ad.AnnData(X=X, obs=obs.copy(), var=pd.DataFrame(index=genes)); adata.obs["batch"] = adata.obs["batch"].astype(str) if "batch" in adata.obs else "SNU21"; adata.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy(np.float32)
print("cells", adata.n_obs, "genes", adata.n_vars, flush=True)
SimVI.setup_anndata(adata, batch_key="batch"); edge_index = SimVI.extract_edge_index(adata, n_neighbors=10, batch_key="batch"); print("edge_index", tuple(edge_index.shape), flush=True)
seed_everything(0); model = SimVI(adata, kl_weight=1, kl_gatweight=0.01, lam_mi=1000, permutation_rate=0.5, n_spatial=20, n_intrinsic=20)
t0 = time.time(); model.train(edge_index, max_epochs=1 if a.time_test else a.epochs, batch_size=500, use_gpu=False, mae_epochs=1 if a.time_test else a.mae_epochs)
print(f"training {time.time()-t0:.0f}s for {1 if a.time_test else a.epochs} epochs", flush=True)
if a.time_test: sys.exit(0)
out = {}
def lat(ei, kind): return model.get_latent_representation(ei, representation_kind=kind, give_mean=True)
out["z"] = lat(edge_index, "intrinsic"); out["s"] = lat(edge_index, "interaction"); print("latents", out["z"].shape, out["s"].shape, flush=True)
# ceilings: halve every cell's neighbor set at random (disjoint halves A and B), and a Delaunay-50 graph
ei = edge_index.numpy(); center = 1 if len(np.unique(ei[1])) >= len(np.unique(ei[0])) * 0.99 else 0
rng = np.random.default_rng(0); order = rng.permutation(ei.shape[1]); ei_s = ei[:, order]; srt = np.argsort(ei_s[center], kind="stable"); ei_s = ei_s[:, srt]
cnt = np.bincount(ei_s[center], minlength=adata.n_obs); starts = np.concatenate([[0], np.cumsum(cnt)[:-1]]); rank = np.arange(ei_s.shape[1]) - np.repeat(starts, cnt); half = np.repeat(cnt // 2, cnt)
A = ei_s[:, rank < half]; B = ei_s[:, (rank >= half) & (rank < 2 * half)]
out["s_halfA"] = lat(torch.tensor(A, dtype=edge_index.dtype), "interaction"); out["s_halfB"] = lat(torch.tensor(B, dtype=edge_index.dtype), "interaction")
out["z_halfA"] = lat(torch.tensor(A, dtype=edge_index.dtype), "intrinsic"); out["z_halfB"] = lat(torch.tensor(B, dtype=edge_index.dtype), "intrinsic")
if not a.max_cells and not a.no_delaunay:
    e = np.load(f"{D}/delaunay50_edges.npz"); m = e["row"] != e["col"]; dl = np.stack([e["row"][m], e["col"][m]]) if center == 0 else np.stack([e["col"][m], e["row"][m]])
    out["s_delaunay"] = lat(torch.tensor(dl, dtype=edge_index.dtype), "interaction"); out["z_delaunay"] = lat(torch.tensor(dl, dtype=edge_index.dtype), "intrinsic")
out["cells"] = np.array(adata.obs_names); np.savez(f"{D}/{a.out}", **out); print("SIMVI done", flush=True)
