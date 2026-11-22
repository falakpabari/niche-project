"""Full-transcriptome expression of the SNU18, SNU21, SNU25, SNU33 scRNA myeloid cells (STEP9 R2: genes outside the 347-gene panel).
Same cell selection and order as load_scrna (ID1 in the patient's ids and Major.celltype in the myeloid set, in the row order of data/scrna/meta.csv). The UCSC matrix is log2(CPM) for non-zero
entries, all 29,662 genes kept. Output: data/scrna_full/scrna_myeloid_full.npz (cells x genes, raw log2CPM, CSR), cells.csv (cell_id, patient, subtype), genes.txt."""
import sys, os, gzip, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); R = cfg["paths"]["root"]; D = os.path.join(R, "data", "ucsc_scrna"); OUT = os.path.join(R, "data", "scrna_full"); os.makedirs(OUT, exist_ok=True)
feat = pd.read_csv(os.path.join(D, "features.tsv.gz"), sep="\t", header=None)[0]; nG = len(feat)
meta_all = pd.read_csv(os.path.join(D, "meta.tsv"), sep="\t", low_memory=False, index_col=0)
sub = pd.read_csv(os.path.join(R, "data", "scrna", "meta.csv"), index_col=0)
myel = {"microglia", "macrophage", "monocyte", "DC", "granulocyte"}; ids = {"SNU18": ["SNU18"], "SNU21": ["SNU21", "SNU21accutase"], "SNU25": ["SNU25"], "SNU33": ["SNU33"]}
keep = sub.index[sub["Major.celltype"].isin(myel) & sub.ID1.isin(sum(ids.values(), []))]; pat = sub.loc[keep, "ID1"].map(lambda v: [k for k, vs in ids.items() if v in vs][0])
pos = meta_all.index.get_indexer(keep); assert (pos >= 0).all(); cpos = {int(p) + 1: j for j, p in enumerate(pos)}       # matrix column (1-based) -> output row
print("cells", len(keep), "genes", nG, flush=True)
rows, cols, vals = [], [], []; cmask = np.zeros(len(meta_all) + 1, bool); cmask[list(cpos)] = True; n = 0
with gzip.open(os.path.join(D, "matrix.mtx.gz"), "rt") as f:
    for _ in range(2): next(f)
    for ch in pd.read_csv(f, sep=" ", header=None, names=["g", "c", "v"], dtype={"g": np.int32, "c": np.int32, "v": np.float32}, chunksize=20_000_000):
        sel = ch[cmask[ch.c.values]]; rows.append(np.array([cpos[c] for c in sel.c.values], np.int32)); cols.append((sel.g.values - 1).astype(np.int32)); vals.append(sel.v.values); n += len(ch); print(f"  parsed {n/1e6:.0f}M entries", flush=True)
M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(keep), nG)); sp.save_npz(os.path.join(OUT, "scrna_myeloid_full.npz"), M)
pd.DataFrame(dict(cell_id=keep, patient=pat.values, subtype=sub.loc[keep, "celltype"].astype(str).str.strip().values)).to_csv(os.path.join(OUT, "cells.csv"), index=False); open(os.path.join(OUT, "genes.txt"), "w").write("\n".join(feat.astype(str)))
print("saved", M.shape, "nnz", M.nnz, "median detected genes per cell", float(np.median(np.diff(M.indptr))))
