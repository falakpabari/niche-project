import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 1a. Does expression carry information about neighbors without neighbor-marker genes? (SNU21, within patient, block holdout)

The DM head is retrained on restricted gene sets; folds, validation draw, early stopping and ceiling are the same for all. Panel genes are typed by the authors' table (`TSKGA/Fig5/scRef_xeniumPanel.csv`): 44 Myeloid and 19 Microglia genes are the **63 state genes**; every other gene is a marker of some other cell type (a possible leak of a neighbor's transcripts).

Response programs (hypoxia, interferon, TGF-beta, antigen presentation) are hand-picked from the Hallmark and GO program names, intersected with the panel. Because the table gives every gene a cell type, the program genes that are **not** markers of another type are only those inside the 63; the full program lists are shown next to that strict set. The expression values were normalized by each cell's total over the whole panel, which contains neighbor transcripts, so the 63-gene set is also run renormalized on its own counts."""),
("code", open("common11.py").read()),
("code", """U = load("SNU21"); genes = open(ROOT + "SNU21/genes.txt").read().split(); assert len(genes) == U["X"].shape[1], (len(genes), U["X"].shape)
panel = pd.read_csv("../../../TSKGA/Fig5/scRef_xeniumPanel.csv", index_col = 0); major = panel.major_celltype.reindex(genes)
state = [g for g in genes if major[g] in ("Myeloid", "Microglia")]; other = [g for g in genes if g not in state]
PROG = {"hypoxia": "VEGFA BNIP3 HILPDA ALDOA ALDOC SLC2A1 NDRG1 CA9 PLOD2 STC1 LOX PDK1 PGK1 ENO1 LDHA SLC2A3 DDIT4 ADM", "interferon": "STAT1 STAT2 IRF1 IRF7 ISG15 ISG20 MX1 OAS1 IFIT1 IFIT3 IFI6 IFITM2 IFITM3 GBP1 CXCL10 CD274 PIM1 CCL2 CCL5 CCL8",
        "TGF-beta": "TGFB1 TGFBI TGFBR1 TGFBR2 SMAD3 SMAD7 SKIL SERPINE1 THBS1 LTBP2 ID1 ID2 ID3 ENG", "antigen presentation": "HLA-A HLA-DRA HLA-DRB1 HLA-DPA1 HLA-DQA1 CD74 CIITA B2M TAP1 CD80 CD86 CD83"}
PROG = {k: [g for g in v.split() if g in genes] for k, v in PROG.items()}; union = sorted(set(sum(PROG.values(), []))); strict = [g for g in union if g in state]
print("genes", len(genes), "| 63-set found", len(state), "| neighbor-type markers", len(other))
for k, v in PROG.items(): print(k, len(v), "in panel; of the 63:", len([g for g in v if g in state]), v)
print("union", len(union), "| strict (inside the 63):", len(strict), strict)
json.dump(dict(state63 = state, neighbor_markers = other, programs = PROG, programs_union = union, programs_strict = strict), open("gene_sets.json", "w"), indent = 1)"""),
("code", """# raw counts, to renormalize the 63 genes on their own total (check that the stored expression is reproduced first)
obs = pd.read_csv(ROOT + "SNU21/step10/all_obs.csv"); R = sp.load_npz(ROOT + "SNU21/step10/all_counts.npz").tocsr(); tot = np.load(ROOT + "SNU21/step10/all_total.npy")
mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; M = np.asarray(R[mrow].todense(), dtype = np.float64)
rebuilt = np.log1p(M / np.maximum(tot[mrow], 1)[:, None] * 1e4); idx63 = [genes.index(g) for g in state]
assert M.shape[1] == len(genes) and np.allclose(rebuilt, U["X"], atol = 1e-3), (M.shape, np.abs(rebuilt - U["X"]).max())
X63r = np.log1p(M[:, idx63] / np.maximum(M[:, idx63].sum(1), 1)[:, None] * 1e4).astype(np.float32); print("stored expression reproduced from raw counts; median 63-gene counts per cell", np.median(M[:, idx63].sum(1)))"""),
("code", """col = lambda gl: U["X"][:, [genes.index(g) for g in gl]]
SETS = [("all genes", len(genes), U["X"]), ("63 state genes", len(state), col(state)), ("63 state genes, renormalized on themselves", len(state), X63r), ("neighbor-type marker genes only", len(other), col(other)),
        ("response programs, all panel genes", len(union), col(union)), ("response programs, not another type's marker", len(strict), col(strict))] + [("program: " + k, len(v), col(v)) for k, v in PROG.items() if v]
rows = []
for name, ng, X in SETS:
    t0 = time.time()
    for rep in range(5):
        te, pred, r, s = fit_within(U, X, rep); rows.append(dict(gene_set = name, genes = ng, repeat = rep, R2 = r, spearman = s, ceiling = U["ceil"]["per_repeat"][rep] if "per_repeat" in U["ceil"] else U["ceil"]["mean"]))
    print(name, "%.0fs" % (time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_1a.csv", index = False)
T = res.groupby("gene_set", sort = False).agg(genes = ("genes", "first"), R2 = ("R2", "mean"), R2_sd = ("R2", "std"), spearman = ("spearman", "mean"), ceiling = ("ceiling", "mean")); T["fraction_of_ceiling"] = T.R2 / T.ceiling; T["share_of_all_gene"] = T.fraction_of_ceiling / T.fraction_of_ceiling["all genes"]
T.to_csv("results_1a_table.csv"); print(T.round(3).to_string())"""),
]
build("step11_1a_gene_sets.ipynb", cells)
