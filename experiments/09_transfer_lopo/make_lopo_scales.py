from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 9: leave-one-patient-out at three neighborhood scales

R1 repeated (DM head; three patients train, the fourth is scored on its held-out blocks; also the within-patient DM; five repeats, same cells, seeds and block folds, pooled-training scaling of expression) with the composition target built from three graphs on all annotated cells of each section: **Delaunay-50** (the default), **2-hop Delaunay-50** (all cells within two Delaunay-50 hops, the cell excluded) and **kNN-30** (each cell's own 30 nearest cells). Neighbor counts are over the 11 labeled types, unlabeled neighbors excluded, as before. Each unseen patient is scored against **its own ceiling at that scale**: the neighbors of every held-out cell are split at random into two equal halves, the halves' compositions are correlated (centered, flattened), Spearman-Brown corrected, mean of 6 splits (the method of E1 and of the scale test). The fraction is R2 over that ceiling. Counts come from `src/41_export_scale_graphs.py` (SNU21) and `src/42_export_scale_graphs_patients.py` (SNU18, SNU25, SNU33), run on the VM; in both, the Delaunay-50 counts equal the earlier exports."""),
("code", lib),
("code", """def load_counts(p):
    z = np.load("../../notebook_data/snu21_scale/graph_counts.npz") if p == "SNU21" else np.load(ROOT + p + "/scale_counts.npz")
    return {g: z[g + "_counts"].astype(np.float32) for g in ["delaunay50", "khop2", "knn30"]}
GC = {p: load_counts(p) for p in PATS}
for p in PATS: print(p, "Delaunay-50 counts equal the patient export:", bool((GC[p]["delaunay50"] == P[p]["counts"]).all()), "| mean labeled neighbors:", {g: round(float(c.sum(1).mean()), 1) for g, c in GC[p].items()}, "| cells with no labeled neighbor:", {g: int((c.sum(1) == 0).sum()) for g, c in GC[p].items()})
def ceiling_counts(counts, rng, nperm=6):
    m = counts.sum(1).astype(int); ok = np.where(m >= 2)[0]; rs = []; K = counts.shape[1]
    for _ in range(nperm):
        A = np.zeros((len(ok), K)); Bm = np.zeros_like(A)
        for k, i in enumerate(ok):
            h = m[i] // 2; a = rng.multivariate_hypergeometric(counts[i].astype(int), h); b = rng.multivariate_hypergeometric(counts[i].astype(int) - a, h); A[k] = a / h; Bm[k] = b / h
        rs.append(np.corrcoef((A - A.mean(0)).ravel(), (Bm - Bm.mean(0)).ravel())[0, 1])
    r = float(np.mean(rs)); return 2 * r / (1 + r)
SCALES = [("delaunay50", "Delaunay-50"), ("khop2", "2-hop Delaunay-50"), ("knn30", "kNN-30")]
rows = []
for g, label in SCALES:
    for q in PATS:
        c = GC[q][g]; tot = c.sum(1); assert (tot > 0).all(); P[q]["counts"] = c; P[q]["total"] = tot.astype(np.float32); P[q]["comp"] = (c / tot[:, None]).astype(np.float32)
    for unseen in PATS:
        others = [q for q in PATS if q != unseen]; U = P[unseen]
        Xo = np.vstack([P[q]["X"] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; train_u = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]; ceil = ceiling_counts(U["counts"][test], np.random.default_rng(55 + rep))
            rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Xo[fit]); net = train_dm(torch.tensor(zs(Xo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); p = predict_dm(net, zs(U["X"][test], mu, sd))
            o = np.random.default_rng(1000 + rep).permutation(train_u); wval, wfit = o[:1000], o[1000:]; mu_w, sd_w = stats(U["X"][train_u])
            netw = train_dm(torch.tensor(zs(U["X"], mu_w, sd_w)), torch.tensor(U["counts"]), torch.tensor(U["total"]), wfit, wval, rep); pw = predict_dm(netw, zs(U["X"][test], mu_w, sd_w))
            rows.append(dict(scale=g, label=label, unseen=unseen, repeat=rep, ceiling=ceil, within=r2(y, pw) / ceil, lopo=r2(y, p) / ceil, within_r2=r2(y, pw), lopo_r2=r2(y, p), sp_within=spearman_mean(pw, y), sp_lopo=spearman_mean(p, y)))
            print(g, unseen, rep, "ceiling %.3f | within %.3f | LOPO %.3f | %.0fs" % (ceil, rows[-1]["within"], rows[-1]["lopo"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_lopo_scales.csv", index=False)"""),
("code", """pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
agg = res.groupby(["scale", "unseen"])[["ceiling", "within", "lopo", "sp_within", "sp_lopo"]].mean(); agg["loss"] = agg.within - agg.lopo; sdv = res.groupby(["scale", "unseen"])[["within", "lopo"]].std().add_suffix("_sd"); agg = agg.join(sdv)
agg.to_csv("results_lopo_scales_table.csv"); print(agg.round(3).to_string())
w = agg.loss.unstack("scale")[["delaunay50", "khop2", "knn30"]]; print("\\ncross-patient loss (within minus LOPO, fraction of ceiling):"); print(w.round(3).to_string()); print("mean over patients:", w.mean().round(3).to_dict())
l = agg.lopo.unstack("scale")[["delaunay50", "khop2", "knn30"]]; print("\\nLOPO fraction:"); print(l.round(3).to_string()); print("\\nLOPO R2 (absolute):"); print(res.groupby(["scale", "unseen"]).lopo_r2.mean().unstack("scale")[["delaunay50", "khop2", "knn30"]].round(3).to_string())"""),
]
build("lopo_scales.ipynb", cells)
