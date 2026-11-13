"""EDA figure for the COMS 4762 interim report, built from the AnnData (work/spatial_input_myeloid.h5ad, raw counts, 163,469 myeloid and microglia cells) and results/eda/cells_per_type_per_patient.csv.
Panels: (a) cells per major type and patient; (b) distribution of the non-myeloid neighbor fraction per patient; (c, d) PCA of log2(CP10K+1) expression (348 genes, 30 components, PC1 vs PC2) colored by patient and by dominant non-myeloid neighbor type (none if the cell has no non-myeloid neighbor).
Usage: python3 make_eda_figure.py <h5ad> <cells_per_type_per_patient.csv>"""
import sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
h5, csv = sys.argv[1], sys.argv[2]
a = ad.read_h5ad(h5); X = sp.csr_matrix(a.X, dtype=np.float32); lib = np.asarray(X.sum(1)).ravel(); X = sp.diags(1e4 / np.maximum(lib, 1)) @ X; X.data = np.log2(X.data + 1)
pca = PCA(n_components=30, svd_solver="randomized", random_state=0); Z = pca.fit_transform(X.toarray()); ve = pca.explained_variance_ratio_
msg = "variance explained PC1, PC2: %.3f %.3f (first 10: %.3f); cells %d" % (ve[0], ve[1], ve[:10].sum(), len(Z)); print(msg); open("eda_pca_log.txt", "w").write(msg + "\n")
o = a.obs; ftypes = [c for c in o.columns if c.startswith("f_")]; F = o[ftypes].to_numpy(); dom = np.where(F.sum(1) > 0, np.array([c[2:] for c in ftypes])[F.argmax(1)], "none")
pc = pd.DataFrame({"pc1": Z[:, 0], "pc2": Z[:, 1], "patient": o.patient.values, "dominant": dom}); pc.to_csv("pca_pc1_pc2.csv.gz", index=False)
pcol = {"SNU18": "#8fa6d1", "SNU21": "#555555", "SNU25": "#bbbbbb", "SNU33": "#12306b"}
tab = pd.read_csv(csv).set_index("major"); order = ["myeloid", "microglia", "neoplastic", "oligodendrocyte", "fibroblast", "lymphoid", "endothelial", "pericytes", "astrocyte", "neurons", "OPC", "unlabeled"]
fig = plt.figure(figsize=(7.2, 4.0)); gs = fig.add_gridspec(2, 2, hspace=0.85, wspace=0.28)
ax = fig.add_subplot(gs[0, 0]); x = np.arange(len(order)); w = 0.2
for k, p in enumerate(pcol): ax.bar(x + (k - 1.5) * w, tab.loc[order, p], w, color=pcol[p], label=p)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(order, rotation=40, ha="right", fontsize=7); ax.set_ylabel("cells (log scale)"); ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper right"); ax.set_title("(a) cells per type and patient", fontsize=8.5, loc="left")
ax = fig.add_subplot(gs[0, 1]); bins = np.arange(-0.05, 1.06, 0.1)   # centered on 0, 0.1, ..., 1 because fractions are k/degree with degree around 6
for p in pcol: ax.hist(o.nonmy_frac[o.patient == p], bins=bins, histtype="step", color=pcol[p], lw=1.4, density=True, label=p)
ax.set_xlabel("non-myeloid fraction of a myeloid cell's neighbors"); ax.set_ylabel("density"); ax.set_title("(b) neighbor fractions", fontsize=8.5, loc="left")
rng = np.random.default_rng(0); idx = rng.permutation(len(pc))
ax = fig.add_subplot(gs[1, 0]); ax.scatter(pc.pc1[idx], pc.pc2[idx], s=0.6, c=pc.patient[idx].map(pcol), linewidths=0, rasterized=True)
ax.set_xlabel("PC1 (%.1f%% of variance)" % (100 * ve[0])); ax.set_ylabel("PC2 (%.1f%%)" % (100 * ve[1])); ax.set_title("(c) PCA, colored by patient", fontsize=8.5, loc="left")
for p in pcol: ax.scatter([], [], s=12, c=pcol[p], label=p)
ax.legend(frameon=False, fontsize=7, markerscale=1.3, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=4, handletextpad=0.2, columnspacing=0.8)
types = ["neoplastic", "oligodendrocyte", "astrocyte", "endothelial", "fibroblast", "lymphoid", "neurons", "pericytes", "OPC", "none"]
tc = dict(zip(types, ["#c0392b", "#12306b", "#2e8b57", "#e08e0b", "#8e44ad", "#16a0a8", "#7a7a7a", "#d4a5a5", "#a0c4ff", "#dddddd"]))
ax = fig.add_subplot(gs[1, 1]); ax.scatter(pc.pc1[idx], pc.pc2[idx], s=0.6, c=pc.dominant[idx].map(tc), linewidths=0, rasterized=True)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("(d) PCA, colored by dominant neighbor type", fontsize=8.5, loc="left")
for t in types: ax.scatter([], [], s=12, c=tc[t], label=t)
ax.legend(frameon=False, fontsize=6.5, markerscale=1.3, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=5, handletextpad=0.2, columnspacing=0.6)
fig.savefig("figures/fig_eda.pdf", bbox_inches="tight", dpi=200); fig.savefig("figures/fig_eda.png", bbox_inches="tight", dpi=200); print("saved")
