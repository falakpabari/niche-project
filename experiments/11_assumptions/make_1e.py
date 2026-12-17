import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 1e. Nucleus-only counts: does the contact signal survive without cytoplasm and boundary transcripts? (SNU21, within patient, held-out tiles)

Transcripts with `overlaps_nucleus = 1` (qv >= 20) are counted for the same myeloid cells and genes (`count_nuclear.py`, from `transcripts.csv.gz` of Zenodo 17622242). Nuclei hold only a fifth of the transcripts, so a drop could come from lost depth alone. The control thins each cell's whole-cell counts at random to that cell's nuclear total. All inputs are log1p(counts / cell total * 10,000) with the total over these 347 genes; folds, validation draws, early stopping and ceiling are those of 1a."""),
("code", open("common11.py").read()),
("code", """U = load("SNU21"); z = np.load("../external/snu21raw/data/snu21_myeloid_counts.npz"); ALL, NUC = z["all"].astype(np.float64), z["nuc"].astype(np.float64)
norm_ = lambda M: np.log1p(M / np.maximum(M.sum(1, keepdims = True), 1) * 1e4).astype(np.float32)
obs = pd.read_csv(ROOT + "SNU21/step10/all_obs.csv"); R = sp.load_npz(ROOT + "SNU21/step10/all_counts.npz").tocsr(); mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; stored = np.asarray(R[mrow].todense(), dtype = np.float64)
print("recounted whole-cell matrix equals the stored one on %.4f of entries; total counts %d vs %d" % ((ALL == stored).mean(), ALL.sum(), stored.sum()))
n_all, n_nuc = ALL.sum(1), NUC.sum(1); print("median counts per cell: whole %d, nuclear %d | cells with no nuclear count: %d | median nuclear share %.3f" % (np.median(n_all), np.median(n_nuc), int((n_nuc == 0).sum()), np.median(n_nuc / np.maximum(n_all, 1))))
rng = np.random.default_rng(0); THIN = np.stack([rng.multivariate_hypergeometric(a.astype(np.int64), int(k)) for a, k in zip(ALL, n_nuc)]).astype(np.float64); assert np.allclose(THIN.sum(1), n_nuc)"""),
("code", """sets = json.load(open("gene_sets.json")); genes = open(ROOT + "SNU21/genes.txt").read().split(); IDX = {"all 347 genes": list(range(len(genes))), "284 neighbor-marker genes": [genes.index(g) for g in sets["neighbor_markers"]], "63 state genes": [genes.index(g) for g in sets["state63"]]}
rows = []
for cname, M in [("whole cell", ALL), ("whole cell thinned to nuclear depth", THIN), ("nucleus only", NUC)]:
    X = norm_(M)
    for gname, idx in IDX.items():
        for rep in range(5):
            te, pred, r, s = fit_within(U, X[:, idx], rep); rows.append(dict(counts = cname, genes = gname, repeat = rep, R2 = r, spearman = s, fraction = r / U["ceil"]["mean"]))
        print(cname, gname, round(np.mean([q["fraction"] for q in rows[-5:]]), 3), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_1e.csv", index = False); T = res.groupby(["genes", "counts"], sort = False).fraction.agg(["mean", "std"]); T.to_csv("results_1e_table.csv"); print(T.round(3).to_string())"""),
]
build("step11_1e_nuclear.ipynb", cells)
