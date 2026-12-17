from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 9: neighborhood scale test (SNU21, block holdout, five repeats, DM head)

**Graphs**, all built on **all 95,210 annotated cells** of the SNU21 section (`src/41_export_scale_graphs.py`, run on the VM; its Delaunay-50 counts equal the earlier export for every cell), with composition computed for the same 34,321 myeloid cells in the same order: **Delaunay-50** (the default; edges up to 50 um); **2-hop Delaunay-50** (all cells within two Delaunay-50 hops, the cell excluded); **kNN-10** and **kNN-30** (each cell's own 10 or 30 nearest cells; directed, so the degree is exactly 10 or 30, and the symmetrized degree is given too); **radius-100** (all cells within 100 um). Neighbor counts are over all 11 labeled types; unlabeled neighbors are excluded (the default), so each composition sums to 1 and its denominator is the number of labeled neighbors.

**Per graph:** mean degree and s.d. over the section's cells; composition ceiling by split-half with Spearman-Brown (the neighbors of each held-out cell are split at random into two equal halves, the halves' compositions are correlated, centered and flattened, mean of 6 splits; same method as in E1, which reproduces the stored ceilings to within 0.002); the subtype-mean floor; kNN regression (PCA-30 of the standardized expression, k = 15, the R1 within-patient setting); the DM head (R1 within-patient recipe: training blocks, 1,000 validation cells for early stopping). Block holdout folds `block_holdout_rep0..4` of `xenium_meta.csv`. Recovery is R2 divided by that graph's own ceiling."""),
("code", lib),
("code", """import json
SC = "../../notebook_data/snu21_scale/"; Z_ = np.load(SC + "graph_counts.npz"); ST = json.load(open(SC + "graph_degree_stats.json"))
GRAPHS = [("delaunay50", "Delaunay-50 (default)"), ("khop2", "2-hop Delaunay-50"), ("knn10", "kNN-10"), ("knn30", "kNN-30"), ("radius100", "radius-100 um")]
U = P["SNU21"]; sub = U["sub"]; Xall = U["X"]
chk = Z_["delaunay50_counts"].astype(np.float32); print("Delaunay-50 counts equal the patient export:", bool((chk == U["counts"]).all()))
def ceiling_counts(counts, rng, nperm=6):
    m = counts.sum(1).astype(int); ok = np.where(m >= 2)[0]; rs = []; K = counts.shape[1]
    for _ in range(nperm):
        A = np.zeros((len(ok), K)); Bm = np.zeros_like(A)
        for k, i in enumerate(ok):
            h = m[i] // 2; a = rng.multivariate_hypergeometric(counts[i].astype(int), h); b = rng.multivariate_hypergeometric(counts[i].astype(int) - a, h); A[k] = a / h; Bm[k] = b / h
        rs.append(np.corrcoef((A - A.mean(0)).ravel(), (Bm - Bm.mean(0)).ravel())[0, 1])
    r = float(np.mean(rs)); return 2 * r / (1 + r)
rows = []
for g, label in GRAPHS:
    counts = Z_[g + "_counts"].astype(np.float32); tot = counts.sum(1); okc = tot > 0; comp = np.where(okc[:, None], counts / np.maximum(tot, 1)[:, None], 0).astype(np.float32)
    for rep in range(5):
        t0 = time.time(); hold = U["hold"][:, rep]; test = np.where(hold & okc)[0]; train = np.where(~hold & okc)[0]; y = comp[test]
        ceil = ceiling_counts(counts[test], np.random.default_rng(55 + rep))
        sm = {s: comp[train][sub[train] == s].mean(0) for s in np.unique(sub[train])}; gm = comp[train].mean(0); pf = np.stack([sm.get(s, gm) for s in sub[test]])
        mu, sd = stats(Xall[train]); pk = knn_predict(zs(Xall[train], mu, sd), comp[train], zs(Xall[test], mu, sd))
        o = np.random.default_rng(1000 + rep).permutation(train); val, fit = o[:1000], o[1000:]
        net = train_dm(torch.tensor(zs(Xall, mu, sd)), torch.tensor(counts), torch.tensor(tot), fit, val, rep); pdm = predict_dm(net, zs(Xall[test], mu, sd))
        rows.append(dict(graph=g, label=label, repeat=rep, n_test=len(test), n_train=len(train), cells_without_labeled_neighbors=int((~okc).sum()), mean_labeled_neighbors=float(tot[okc].mean()), ceiling=ceil,
                         floor_r2=r2(y, pf), floor_fraction=r2(y, pf) / ceil, knn_r2=r2(y, pk), knn_fraction=r2(y, pk) / ceil, dm_r2=r2(y, pdm), dm_fraction=r2(y, pdm) / ceil, dm_spearman=spearman_mean(pdm, y), knn_spearman=spearman_mean(pk, y), floor_spearman=spearman_mean(pf, y)))
        print(g, rep, "ceiling %.3f | floor %.3f | kNN %.3f | DM R2 %.3f fraction %.3f | %.0fs" % (ceil, rows[-1]["floor_fraction"], rows[-1]["knn_fraction"], rows[-1]["dm_r2"], rows[-1]["dm_fraction"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_scale_test.csv", index=False)"""),
("code", """pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
agg = res.groupby("graph").agg(ceiling=("ceiling", "mean"), ceiling_sd=("ceiling", "std"), floor_fraction=("floor_fraction", "mean"), floor_sd=("floor_fraction", "std"), knn_fraction=("knn_fraction", "mean"), knn_sd=("knn_fraction", "std"), dm_r2=("dm_r2", "mean"), dm_r2_sd=("dm_r2", "std"), dm_fraction=("dm_fraction", "mean"), dm_fraction_sd=("dm_fraction", "std"), dm_spearman=("dm_spearman", "mean"), mean_labeled_neighbors=("mean_labeled_neighbors", "first"), cells_without_labeled_neighbors=("cells_without_labeled_neighbors", "first")).loc[[g for g, _ in GRAPHS]]
agg["label"] = [l for _, l in GRAPHS]; agg["mean_degree"] = [ST[g]["mean_degree_all_cells"] for g, _ in GRAPHS]; agg["sd_degree"] = [ST[g]["sd_degree_all_cells"] for g, _ in GRAPHS]; agg["symmetrized_mean_degree"] = [ST[g].get("symmetrized_mean_degree", np.nan) for g, _ in GRAPHS]; agg["median_edge_um"] = [ST[g]["median_edge_um"] for g, _ in GRAPHS]
agg.to_csv("results_scale_test_table.csv"); print(agg.round(3).T.to_string())
# ranking of the methods within each graph
for g, _ in GRAPHS:
    r = agg.loc[g]; print("%-11s order by fraction of ceiling: %s" % (g, " > ".join(n for n, v in sorted([("DM", r.dm_fraction), ("kNN", r.knn_fraction), ("floor", r.floor_fraction)], key=lambda t: -t[1]))))"""),
("code", """# mean degree of the two candidate graphs in the four patients, from the existing graph exports (results/graph_metrics_64426e85.csv, written by src/02_graphs.py)
gm = pd.read_csv("../../results/graph_metrics_64426e85.csv"); gm = gm[gm.setting.isin(["delaunay_50", "knn_10"])]
SEC = {"SNU18": ["S6"], "SNU21": ["SNU21"], "SNU25": ["S34", "S1", "S2", "S5"], "SNU33": ["SNU33"]}
pr = []
for p, secs in SEC.items():
    for s in secs:
        d = gm[gm.section == s].set_index("setting"); pr.append(dict(patient=p, section=s, delaunay50_mean_degree=d.loc["delaunay_50", "deg_mean"], delaunay50_sd_degree=d.loc["delaunay_50", "deg_sd"], knn10_mean_degree=d.loc["knn_10", "deg_mean"], knn10_sd_degree=d.loc["knn_10", "deg_sd"], knn10_share_edges_over_long_threshold=d.loc["knn_10", "frac_edges_gt_long"]))
pr = pd.DataFrame(pr); pr.to_csv("results_scale_test_patient_degree.csv", index=False); print(pr.round(3).to_string(index=False))"""),
("code", """fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.38)); xs = agg.mean_degree.values; lab = ["Delaunay-50", "2-hop\\nDelaunay-50", "kNN-10", "kNN-30", "radius-100"]
a = ax[0]; a.errorbar(xs, agg.ceiling, yerr=agg.ceiling_sd, fmt="o", color="k", ms=4, capsize=2, lw=0.8)
for x, y, l, (dx, dy) in zip(xs, agg.ceiling, lab, [(10, -14), (22, -14), (-6, 9), (-6, 9), (-12, -14)]): a.annotate(l.replace("\\n", " "), (x, y), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=6.5)
a.set_xscale("log"); a.set_xlabel("mean degree of the graph (log scale)"); a.set_ylabel("composition ceiling"); a.set_title("a  Ceiling against neighborhood size", loc="left", fontsize=8, fontweight="bold"); a.set_ylim(0, 1.05)
b = ax[1]
for col, sdc, name, c_, al in [("floor_fraction", "floor_sd", "subtype-mean floor", "tab:gray", 0.55), ("knn_fraction", "knn_sd", "kNN regression", "tab:orange", 0.6), ("dm_fraction", "dm_fraction_sd", "DM head", "tab:blue", 1.0)]:
    o = np.argsort(xs); b.errorbar(xs[o], agg[col].values[o], yerr=agg[sdc].values[o], marker="o", ms=3.5, lw=1.2 if col == "dm_fraction" else 0.8, capsize=2, color=c_, alpha=al, label=name)
for x, l in zip(xs, lab): b.axvline(x, color="0.9", lw=0.6, zorder=0)
b.axhline(1.0, color="k", ls="--", lw=0.6); b.set_xscale("log"); b.set_xlabel("mean degree of the graph (log scale)"); b.set_ylabel("recovery (fraction of ceiling)"); b.legend(fontsize=6.5, frameon=False, loc="lower right"); b.set_title("b  Recovery against neighborhood size", loc="left", fontsize=8, fontweight="bold")
fig.savefig("fig_scale_test.png", dpi=200, bbox_inches="tight"); plt.close(fig); print("saved fig_scale_test.png")"""),
]
build("scale_test.ipynb", cells)
