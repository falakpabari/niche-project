"""STEP9 ENVI baseline input: all annotated SNU21 cells with raw counts for the 347 shared genes, coordinates, the authors' major label and block tile (5 x 5 grid of the myeloid cells).
Writes <out>/envi_counts.npz, envi_obs.csv, envi_heldout_tiles.json and checks the recomputed myeloid holdouts against xenium_meta.csv.
Usage: PYTHONPATH=src python 43_export_envi_input.py --out <dir> --patients <dir with SNU21/xenium_meta.csv and SNU18/genes.txt>"""
import sys, os, json, argparse, numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--patients", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; G = H["grid"]
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"SNU21_{ctx['HD']}.h5ad")); names = np.array(ad.obs_names); n = len(names)
genes = open(os.path.join(a.patients, "SNU18", "genes.txt")).read().split("\n"); gi = [list(ad.var_names).index(g) for g in genes]
X = ad.layers["counts"] if "counts" in ad.layers else ad.X; X = sp.csr_matrix(X)[:, gi]; print("cells", n, "genes", len(genes), "nnz", X.nnz, "max count", X.max(), flush=True)
xy = ad.obsm["spatial"].astype(np.float64); major = ad.obs["major"].astype(str).replace({"nan": "unlabeled", "": "unlabeled"}).values
meta = pd.read_csv(os.path.join(a.patients, "SNU21", "xenium_meta.csv")); mrow = pd.Series(np.arange(n), index=names)[meta.cell_id.values].values; myel_xy = xy[mrow]
lo, ptp = myel_xy.min(0), np.ptp(myel_xy, axis=0)
def tiles(p): return np.clip(np.floor((p[:, 0] - lo[0]) / ptp[0] * G).astype(int), 0, G - 1) * G + np.clip(np.floor((p[:, 1] - lo[1]) / ptp[1] * G).astype(int), 0, G - 1)
t_all = tiles(xy); t_my = tile_ids(myel_xy, G); assert (t_my == t_all[mrow]).all(), "tile definitions differ"
held = {}
for rep in range(5):
    h = holdout_block(myel_xy, rep, H); assert (h == (meta["block_holdout_rep%d" % rep].values == 1)).all(), "holdout differs from xenium_meta"; held[rep] = sorted(set(t_my[h].tolist()))
    print("rep", rep, "held tiles", held[rep], "| fraction of ALL cells in held tiles %.3f" % np.isin(t_all, held[rep]).mean(), flush=True)
sp.save_npz(os.path.join(a.out, "envi_counts.npz"), X.tocsr()); obs = pd.DataFrame(dict(cell_id=names, x=xy[:, 0], y=xy[:, 1], major=major, tile=t_all, is_myeloid=0, myeloid_row=-1)); obs.loc[mrow, "is_myeloid"] = 1; obs.loc[mrow, "myeloid_row"] = np.arange(len(mrow))
obs.to_csv(os.path.join(a.out, "envi_obs.csv"), index=False); json.dump({str(k): v for k, v in held.items()}, open(os.path.join(a.out, "envi_heldout_tiles.json"), "w"))
print("labels:", obs.major.value_counts().to_dict()); print("EXPORT done")
