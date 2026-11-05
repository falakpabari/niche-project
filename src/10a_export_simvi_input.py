"""Export SNU21 counts for SIMVI (runs in the main env; SIMVI needs its own old-scvi env that cannot read the h5ad).
Genes: the 348-gene panel minus every gene assigned to a non-myeloid, non-microglia major type in the authors' panel table (TSKGA Fig5/scRef_xeniumPanel.csv),
i.e. all neighbor-type marker (spillover) genes are excluded. Cells: all annotated SNU21 cells (95,210). Output: data/simvi/{counts.npz, obs.csv, genes.txt}"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); HD = chash(cfg, "data"); SEC = cfg["step4"]["baseline_section"]
panel = pd.read_csv(os.path.join(cfg["paths"]["root"], "TSKGA", "Fig5", "scRef_xeniumPanel.csv"), index_col=0)
keep_major = {"Myeloid", "Microglia"}; genes_keep = [g for g in panel.index if panel.loc[g, "major_celltype"] in keep_major]
print("panel genes", len(panel), "kept (myeloid + microglia markers)", len(genes_keep), "excluded", len(panel) - len(genes_keep)); print(panel.major_celltype.value_counts().to_dict())
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad")); missing = [g for g in genes_keep if g not in ad.var_names]; print("missing in h5ad:", missing)
genes_keep = [g for g in genes_keep if g in ad.var_names]; X = ad[:, genes_keep].layers["counts"]; X = sp.csr_matrix(X)
out = os.path.join(cfg["paths"]["root"], "data", "simvi"); os.makedirs(out, exist_ok=True)
sp.save_npz(os.path.join(out, "counts.npz"), X); open(os.path.join(out, "genes.txt"), "w").write("\n".join(genes_keep))
o = ad.obs[["x_centroid", "y_centroid", "major", "celltype", "is_myeloid"]].copy(); o.to_csv(os.path.join(out, "obs.csv"))
Gm = sp.load_npz(P(cfg, "intermediate", "graphs", f"{SEC}_delaunay_50_{chash(cfg,'data','graph')}.npz")).tocoo(); np.savez(os.path.join(out, "delaunay50_edges.npz"), row=Gm.row, col=Gm.col)
print("cells", X.shape[0], "genes", X.shape[1], "counts per cell median", float(np.median(np.asarray(X.sum(1)).ravel())), "myeloid cells", int(o.is_myeloid.sum()))
