import sys; sys.path.insert(0, "../../10_context"); sys.path.insert(0, "..")
from nbtools import build
cells = [
("md", """# External dataset 3: Janesick et al. 2023 breast cancer (10x Xenium Rep1 and scFFPE-seq)

**Data (all public).** Xenium FFPE Human Breast Cancer Rep1 (167,780 cells, 313-gene panel; `cell_feature_matrix.h5` and `cells.csv.gz` from the 10x CDN), the authors' supervised cell labels (`GSM7780153_Xenium_R1_Fig1-5_supervised.csv.gz`, GEO GSE243280, 20 labels), and the scFFPE-seq sample of the same block (GSM7782698, GEO GSE243275, `count_raw_feature_bc_matrix.h5`, a raw barcode matrix: cells are called here as barcodes with at least 2,000 UMIs, 17,983 barcodes; no per-cell labels are public for it, see below). All 313 panel genes are in the scFFPE-seq matrix. Single section, so within-sample block holdout only (no leave-one-sample-out).

**Choices (stated before the results).** Focal class: **myeloid** = Macrophages_1, Macrophages_2, IRF7+_DCs, LAMP3+_DCs. Coarse neighbor types (9): invasive tumor (Invasive_Tumor, Prolif_Invasive_Tumor), DCIS (DCIS_1, DCIS_2), myoepithelial (Myoepi_ACTA2+, Myoepi_KRT15+), stromal (Stromal, Perivascular-Like), endothelial, T cells (CD4+, CD8+), B cells, myeloid, mast; the two hybrid labels (Stromal_&_T_Cell_Hybrid, T_Cell_&_Tumor_Hybrid) and Unlabeled stay in the graph as unlabeled. Floor: mean composition of training cells of the same fine label. Graph, ceiling, holdout, models as in `ext_lib.py` (same definitions as GBM). **Transfer to scFFPE-seq:** the scFFPE barcodes carry no public labels, so the myeloid cells are picked by **label transfer from the Xenium cells** (kNN, k = 15, in 30 principal components of the 313 standardized genes, Xenium training statistics; a cell is taken as myeloid when at least 60% of its neighbors are myeloid Xenium cells, and its subtype is the majority fine label among the myeloid neighbors). This is circular for any claim about cell types and is used only to choose the cells to which the transferred model is applied. Model: DM head with the STEP6 MMD term (lambda = 1, multi-scale RBF on the 128-d hidden layer) between the Xenium focal training cells and the scFFPE myeloid cells, five folds (the five block repeats), predictions averaged over the folds as in R3; a lambda = 0 head is the unaligned control. Scores: Wasserstein-1 distance (sd units of the measured Xenium composition) between predicted scFFPE and measured Xenium compositions, within matched subtypes and over all cells; DM own-prediction flag (log DM likelihood at the model's own expected counts, N0 = 6) with the threshold that flags 10% of the 15% validation cells."""),
("code", "import sys; sys.path.insert(0, '..'); " + "exec(open('../ext_lib.py').read())"),
("code", """import scanpy as sc, os
from scipy.stats import wasserstein_distance
D = "data/"; xa = sc.read_10x_h5(D + "Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5", gex_only = False); xa = xa[:, xa.var.feature_types == "Gene Expression"].copy(); cells = pd.read_csv(D + "Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz"); lab = pd.read_csv(D + "GSM7780153_Xenium_R1_Fig1-5_supervised.csv.gz")
assert (xa.obs_names.astype(str) == cells.cell_id.astype(str)).all(); lab["Barcode"] = lab.Barcode.astype(int).astype(str); cells["cell_id"] = cells.cell_id.astype(str); cells = cells.merge(lab.rename(columns = {"Barcode": "cell_id", "Cluster": "label"}), on = "cell_id", how = "left"); cells["label"] = cells.label.fillna("Unlabeled"); assert len(cells) == xa.n_obs
CO = {"Invasive_Tumor": "invasive tumor", "Prolif_Invasive_Tumor": "invasive tumor", "DCIS_1": "DCIS", "DCIS_2": "DCIS", "Myoepi_ACTA2+": "myoepithelial", "Myoepi_KRT15+": "myoepithelial", "Stromal": "stromal", "Perivascular-Like": "stromal", "Endothelial": "endothelial", "CD4+_T_Cells": "T cells", "CD8+_T_Cells": "T cells", "B_Cells": "B cells", "Macrophages_1": "myeloid", "Macrophages_2": "myeloid", "IRF7+_DCs": "myeloid", "LAMP3+_DCs": "myeloid", "Mast_Cells": "mast"}
FOCAL = ("Macrophages_1", "Macrophages_2", "IRF7+_DCs", "LAMP3+_DCs"); TYPES = sorted(set(CO.values())); K = len(TYPES); cells["coarse"] = cells.label.map(CO); code = np.array([TYPES.index(c) if isinstance(c, str) else -1 for c in cells.coarse]); focal = cells.label.isin(FOCAL).values
pd.DataFrame([dict(author_label = k, coarse = v) for k, v in CO.items()] + [dict(author_label = k, coarse = "unlabeled (kept in graph, not counted)") for k in ("Stromal_&_T_Cell_Hybrid", "T_Cell_&_Tumor_Hybrid", "Unlabeled")]).to_csv("breast_label_mapping.csv", index = False)
print(cells.label.value_counts().to_string()); print(K, "coarse types:", TYPES, "| focal cells", int(focal.sum()), "| median transcripts per focal cell %.0f (all cells %.0f)" % (np.median(cells.transcript_counts[focal]), np.median(cells.transcript_counts)))
X = xa.X.tocsr().astype(np.float32); tot = np.asarray(X.sum(1)).ravel(); Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ X).tocsr(); xy = cells[["x_centroid", "y_centroid"]].values
cap, gridtab, deg_all = choose_cap(xy); print("edge cap grid (mean degree of the uncapped Delaunay graph %.2f):" % deg_all); print(gridtab.round(3).to_string(index = False)); print("chosen cap: %d um" % cap)
S = build_section("Xenium Rep1", xy, Xn, code, cells.label.values, focal, K, cap); info = {k: v for k, v in S.items() if not isinstance(v, (np.ndarray, list))}; info["ceiling_mean"] = float(np.mean(S["ceil"])); info["ceilings"] = ", ".join("%.3f" % c for c in S["ceil"]); pd.DataFrame([info]).to_csv("breast_section_info.csv", index = False); print(pd.Series({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}).to_string())"""),
("code", """within = pd.DataFrame(run_within(S)); within.to_csv("results_breast_within.csv", index = False); print(within.groupby("model")[["fraction", "spearman"]].agg(["mean", "std"]).round(3).to_string())"""),
("code", """# ---- scFFPE-seq cells and label transfer from Xenium
sa = sc.read_10x_h5(D + "GSM7782698_count_raw_feature_bc_matrix.h5"); sa.var_names_make_unique(); utot = np.asarray(sa.X.sum(1)).ravel(); sa = sa[utot >= 2000].copy(); genes = list(xa.var_names); Xs = sa[:, genes].X.tocsr().astype(np.float32); st = np.asarray(Xs.sum(1)).ravel(); Xsn = np.log1p(sp.diags(1e4 / np.maximum(st, 1)) @ Xs).toarray().astype(np.float32)
print("scFFPE cells (>= 2,000 UMI): %d; median UMI on the 313 panel genes %.0f (all genes %.0f)" % (sa.n_obs, np.median(st), np.median(utot[utot >= 2000])))
Xd = Xn.toarray().astype(np.float32); mu, sd = stats(Xd[np.random.default_rng(0).choice(len(Xd), 50000, replace = False)]); pca = PCA(30, random_state = 0).fit(zs(Xd[np.random.default_rng(1).choice(len(Xd), 50000, replace = False)], mu, sd)); Pd = pca.transform(zs(Xd, mu, sd)); Ps = pca.transform(zs(Xsn, mu, sd))
nbr = NearestNeighbors(n_neighbors = 15).fit(Pd).kneighbors(Ps)[1]; cnames = np.array(TYPES + ["unlabeled"]); cd_ = np.where(code >= 0, code, K); votes = np.stack([(cd_[nbr] == k).mean(1) for k in range(K + 1)], 1); tr_type = cnames[votes.argmax(1)]
print("transferred coarse type of the scFFPE cells (majority of 15 neighbors):"); print(pd.Series(tr_type).value_counts().to_string())
is_my = votes[:, TYPES.index("myeloid")] >= 0.6; fine_nb = cells.label.values[nbr]; sub_s = np.array([pd.Series([l for l in row if l in FOCAL]).mode().iloc[0] if is_my[i] else "" for i, row in enumerate(fine_nb)])
print("scFFPE myeloid cells selected (>= 60%% myeloid neighbors): %d; subtypes:" % is_my.sum(), pd.Series(sub_s[is_my]).value_counts().to_dict())
Xm = Xsn[is_my]; sub_m = sub_s[is_my]; np.savez("scffpe_myeloid_selected.npz", idx = np.where(is_my)[0], sub = sub_m)"""),
("code", """def mmd_features(a, b, scales = (0.5, 1.0, 2.0, 4.0)):
    d = a.shape[1]; a = a / d ** 0.5; b = b / d ** 0.5; x = torch.cat([a, b]); D2 = torch.cdist(x, x) ** 2; Kk = sum(torch.exp(-D2 / (2 * s * s)) for s in scales); n = len(a)
    return Kk[:n, :n].mean() + Kk[n:, n:].mean() - 2 * Kk[:n, n:].mean()
def train_dm_mmd(Z, C, N, fit, val, Zs, seed, lam, max_steps = 4000, lr = 5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(Z.shape[1], C.shape[1]); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean()
        if lam > 0: bs = torch.tensor(rng.integers(0, len(Zs), 128)); loss = loss + lam * mmd_features(net[:5](Z[b]), net[:5](Zs[bs]))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
def own_score(alpha, N0 = 6.0):
    ph = alpha / alpha.sum(1, keepdim = True); return dm_logpmf(alpha, N0 * ph, torch.full((len(alpha),), N0)).numpy()
def agree(pred, ref, sub_p, sub_r):
    sd_ = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd_[j] > 1e-6]; all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd_[j] for j in dims])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]; w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd_[j] for j in dims] for t in ts]); return float(all_cells), float((w[:, None] * per).sum(0).mean())
ok = S["N"] >= 1; Ref = S["Y"][ok]; sub_x = S["sub"][ok]; rows, preds = [], {0.0: [], 1.0: []}; flags = []
for rep in range(5):
    tr = np.where(~S["hold"][:, rep] & ok)[0]; te = np.where(S["hold"][:, rep] & ok)[0]; o = np.random.default_rng(1000 + rep).permutation(tr); nv = n_val(len(tr)); val, fit = o[:nv], o[nv:]; mu_t, sd_t = stats(S["X"][tr]); Z = torch.tensor(zs(S["X"], mu_t, sd_t)); Zs = torch.tensor(zs(Xm, mu_t, sd_t)); C, N = torch.tensor(S["C"]), torch.tensor(S["N"])
    for lam in (0.0, 1.0):
        t0 = time.time(); net = train_dm_mmd(Z, C, N, fit, val, Zs, rep, lam)
        with torch.no_grad(): a_s = alpha_of(net(Zs)); a_v = alpha_of(net(Z[torch.tensor(val)])); a_t = alpha_of(net(Z[torch.tensor(te)]))
        preds[lam].append((a_s / a_s.sum(1, keepdim = True)).numpy()); thr = np.percentile(own_score(a_v), 10); flags.append(dict(repeat = rep, lam = lam, flag_heldout_xenium = float((own_score(a_t) < thr).mean()), flag_scffpe = float((own_score(a_s) < thr).mean()), fraction_heldout = r2(S["Y"][te], (a_t / a_t.sum(1, keepdim = True)).numpy()) / S["ceil"][rep]))
        print(rep, lam, {k: round(v, 3) for k, v in flags[-1].items() if k not in ("repeat", "lam")}, "%.0fs" % (time.time() - t0), flush = True)
FL = pd.DataFrame(flags); FL.to_csv("results_breast_scffpe_flags.csv", index = False); dist = []
for lam in (0.0, 1.0): a_, w_ = agree(np.mean(preds[lam], 0), Ref, sub_m, sub_x); dist.append(dict(model = "DM head, MMD lambda = %g" % lam, w1_all_cells = a_, w1_within_matched_subtypes = w_))
DI = pd.DataFrame(dist); DI.to_csv("results_breast_scffpe_distance.csv", index = False); print(DI.round(3).to_string(index = False)); print(FL.groupby("lam")[["flag_heldout_xenium", "flag_scffpe", "fraction_heldout"]].mean().round(3).to_string())"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
w = within.groupby("model").fraction.agg(["mean", "std"]).reindex(["DM head", "ridge", "kNN regression", "subtype-mean floor"]); fl = FL.groupby("lam")[["flag_heldout_xenium", "flag_scffpe"]].mean()
fig, axes = plt.subplots(1, 3, figsize = (13, 3.8)); axes[0].bar(range(4), w["mean"], yerr = w["std"], color = ["#08519c", "#6baed6", "#9ecae1", "#999999"], capsize = 3); axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["DM", "ridge", "kNN", "floor"]); axes[0].set_ylabel("fraction of the block ceiling"); axes[0].set_title("Within sample, block holdout (5 repeats)", fontsize = 9)
axes[1].bar([0, 1], DI.w1_within_matched_subtypes, color = ["#b5651d", "#2a9d5c"]); axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["no MMD", "MMD"]); axes[1].set_ylabel("W1 within matched subtypes (sd units, lower is better)"); axes[1].set_title("scFFPE-seq myeloid cells vs Xenium", fontsize = 9)
axes[2].bar([0, 1, 2, 3], [fl.loc[0.0, "flag_heldout_xenium"], fl.loc[0.0, "flag_scffpe"], fl.loc[1.0, "flag_heldout_xenium"], fl.loc[1.0, "flag_scffpe"]], color = ["#b5651d", "#b5651d", "#2a9d5c", "#2a9d5c"]); axes[2].set_xticks([0, 1, 2, 3]); axes[2].set_xticklabels(["Xenium\\nno MMD", "scFFPE\\nno MMD", "Xenium\\nMMD", "scFFPE\\nMMD"], fontsize = 8); axes[2].axhline(0.10, color = "k", linestyle = "--", linewidth = 0.8); axes[2].set_ylabel("share flagged (10% on validation)"); axes[2].set_title("DM flag", fontsize = 9)
for a in axes: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("breast_summary.png", dpi = 160); plt.show()"""),
]
build("breast_pipeline.ipynb", cells)
