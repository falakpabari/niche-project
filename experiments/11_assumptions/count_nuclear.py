"""Per-cell, per-gene transcript counts of the SNU21 myeloid cells, all transcripts and nucleus-overlapping only (qv >= 20). Reads transcripts.csv.gz from stdin."""
import sys, gzip, numpy as np, pandas as pd
genes = open("../../notebook_data/patients/SNU21/genes.txt").read().split(); cells = pd.read_csv("../../notebook_data/patients/SNU21/xenium_meta.csv").cell_id.astype(str).values
gi = pd.Index(genes); ci = pd.Index(cells); ALL = np.zeros((len(cells), len(genes)), np.int32); NUC = np.zeros_like(ALL); n = 0
for ch in pd.read_csv(gzip.GzipFile(fileobj = sys.stdin.buffer), usecols = ["cell_id", "overlaps_nucleus", "feature_name", "qv"], chunksize = 2_000_000):
    if n == 0: print("first rows:", ch.head(3).to_dict("records"), flush = True)
    n += len(ch); ch = ch[ch.qv >= 20]; r = ci.get_indexer(ch.cell_id.astype(str)); c = gi.get_indexer(ch.feature_name.astype(str)); k = (r >= 0) & (c >= 0)
    np.add.at(ALL, (r[k], c[k]), 1); m = k & (ch.overlaps_nucleus.values == 1); np.add.at(NUC, (r[m], c[m]), 1)
np.savez_compressed("../external/snu21raw/data/snu21_myeloid_counts.npz", all = ALL, nuc = NUC)
print("transcripts read", n, "| myeloid cells", len(cells), "| all counts", int(ALL.sum()), "nuclear", int(NUC.sum()), "(%.1f%%)" % (100 * NUC.sum() / ALL.sum()))
