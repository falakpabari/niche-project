from nbtools import build
cells = [
("md", """# STEP 9 R2f: R2 rerun with the correlation computed within subtype

R2 (`step9_r2e_enrichment.ipynb`) did **not** partial out subtype in the statistic: the component-gene correlations were taken across all unflagged cells, so subtype-level differences (a subtype with more predicted vascular niche and more vascular-looking expression) entered the observed correlations; only the null kept the subtype structure. This rerun makes the statistic within-subtype as well: expression and predicted components are rank-standardized **inside each subtype** (subtypes with fewer than 30 unflagged cells dropped), so the correlation is the cell-count-weighted mean of within-subtype Spearman correlations. The null shuffles predictions within subtype as before. Everything else is unchanged. Original text of R2 follows.

# STEP 9 R2: does the transferred niche carry spatial information into genes Xenium never measured?

**Input.** For each patient, the scRNA myeloid cells that are **not flagged** by the aligned DM model of R3 (flagged in at least 3 of its 5 fold models counts as flagged), with the model's predicted composition (mean of the 5 fold models) and the **full-transcriptome** expression (log2 CPM as served by UCSC, 29,661 genes).

**Components.** Each of the 11 predicted composition types plus four groups: tumor (neoplastic), vascular (endothelial, pericytes, fibroblast), immune (lymphoid, myeloid, microglia), neural (astrocyte, neurons, oligodendrocyte, OPC). Components with almost no variance are dropped.

**Correlation.** Spearman correlation across cells between each component and each gene **outside the 347-gene panel**, restricted to genes detected in at least 10 percent of the cells.

**Gene sets.** The Ivy GAP anatomical-feature marker sets curated in Sonpatki et al. 2026 (Supplementary Data 7, file `41467_2026_69716_MOESM11_ESM.xlsx`): cellular tumor (CT), CT control, hyperplastic blood vessels (HBV_ccGSC), leading edge gray matter (LE_GM), leading edge white matter (LE_WM), microvascular proliferation (MVP), pseudopalisading cells around necrosis (PAN), perinecrotic zone (PNZ_ccGSC). Genes inside the panel are removed. **Not available:** the Greenwald et al. 2024 layer gene lists could not be obtained (Cell paywall, bioRxiv rate limit), so there is no Greenwald test; Sonpatki's AF marker sets are the Ivy GAP signatures and the only niche markers used.

**Statistic.** For a component and a gene set, the AUC of the set genes' correlations against all other genes' correlations (0.5 = no association; above 0.5 = the set genes correlate more positively with the component than other genes do). **Null:** the predicted compositions are shuffled across cells **within subtype** (so the subtype-level structure is kept and only the within-subtype link between composition and expression is broken), 300 permutations; two-sided p from the null AUC distribution; Benjamini-Hochberg FDR over the component x set tests of a patient. Because subtype markers correlate with composition through the subtype alone, only the excess over this null counts as evidence."""),
("code", """import sys, time, json
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
ROOT = "../../notebook_data/"; PATS = ["SNU21", "SNU18", "SNU25", "SNU33"]
TYPES = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
GROUPS = {"tumor": ["neoplastic"], "vascular": ["endothelial", "pericytes", "fibroblast"], "immune": ["lymphoid", "myeloid", "microglia"], "neural": ["astrocyte", "neurons", "oligodendrocyte", "OPC"]}
B = 300

M = sp.load_npz(ROOT + "scrna_full/scrna_myeloid_full.npz").tocsr(); cells = pd.read_csv(ROOT + "scrna_full/cells.csv"); genes = np.array(open(ROOT + "scrna_full/genes.txt").read().split("\\n"))
panel = set(open(ROOT + "snu21/genes.txt").read().split("\\n")); print("full matrix", M.shape, "panel genes", len(panel))
gs = pd.read_csv("ivy_gap_sets_sonpatki.csv"); SETS = {k: g.gene.tolist() for k, g in gs.groupby("gene_set")}       # copied from Sonpatki et al. Supplementary Data 7
print({k: len(v) for k, v in SETS.items()})
"""),
("code", """def run_patient(p, rng_seed=0):
    c = np.load("cache_r3_%s.npz" % p, allow_pickle=True); ids = c["cell_id"]; keep = ~c["flagged_aligned"]; pred = c["pred_aligned"]; sub = c["subtype"]
    pos = pd.Series(np.arange(len(cells)), index=cells.cell_id)[ids].values                                 # rows of the full matrix for the cache's cells
    sel = np.where(keep)[0]; Xc = M[pos[sel]]; pr = pred[sel]; su = sub[sel]
    comp_names = TYPES + list(GROUPS); comp = np.column_stack([pr[:, j] for j in range(11)] + [sum(pr[:, TYPES.index(t)] for t in v) for v in GROUPS.values()])
    ok = comp.std(0) > 1e-4; comp = comp[:, ok]; names = [n for n, k in zip(comp_names, ok) if k]
    det = np.asarray((Xc > 0).mean(0)).ravel(); gmask = (det >= 0.10) & ~np.isin(genes, list(panel)); gi = np.where(gmask)[0]
    E = Xc[:, gi].toarray().astype(np.float32); n = len(E)
    big = [s_ for s_ in set(su) if (su == s_).sum() >= 30]; kk = np.where(np.isin(su, big))[0]; E, comp, su = E[kk], comp[kk], su[kk]; n = len(E)           # drop subtypes with fewer than 30 unflagged cells
    Er = np.zeros(E.shape, np.float32); Cr = np.zeros(comp.shape, np.float32)
    for s_ in big:                                                                                              # rank-standardize inside each subtype
        ix = np.where(su == s_)[0]
        for A_, B_ in ((E, Er), (comp, Cr)):
            R_ = np.apply_along_axis(rankdata, 0, A_[ix]).astype(np.float32); B_[ix] = (R_ - R_.mean(0)) / (R_.std(0) + 1e-9)
    corr = Cr.T @ Er / n                                                                                         # components x genes Spearman
    gname = genes[gi]; sets = {k: np.where(np.isin(gname, [g for g in v if g not in panel]))[0] for k, v in SETS.items()}; sets = {k: v for k, v in sets.items() if len(v) >= 5}
    def auc(cm, idx):
        # AUC of the set genes' correlations against all other genes, per component (Mann-Whitney via ranks)
        out = np.empty(cm.shape[0]); mask = np.zeros(cm.shape[1], bool); mask[idx] = True
        for j in range(cm.shape[0]):
            r = rankdata(cm[j]); out[j] = (r[mask].sum() - mask.sum() * (mask.sum() + 1) / 2) / (mask.sum() * (~mask).sum())
        return out
    obs = {k: auc(corr, v) for k, v in sets.items()}
    groups = [np.where(su == s)[0] for s in set(su)]; rng = np.random.default_rng(rng_seed); null = {k: np.empty((B, len(names))) for k in sets}
    for b in range(B):
        perm = np.arange(n)
        for g in groups: perm[g] = rng.permutation(g)                                                           # shuffle predicted compositions within subtype
        cb = Cr[perm].T @ Er / n
        for k, v in sets.items(): null[k][b] = auc(cb, v)
    res = []
    for k in sets:
        for j, nm in enumerate(names):
            d = np.abs(null[k][:, j] - 0.5); pval = (1 + (d >= abs(obs[k][j] - 0.5)).sum()) / (B + 1)
            res.append(dict(patient=p, component=nm, gene_set=k, genes_in_set=len(sets[k]), auc_observed=obs[k][j], auc_null_mean=null[k][:, j].mean(), auc_null_sd=null[k][:, j].std(), p_two_sided=pval))
    df = pd.DataFrame(res); order = np.argsort(df.p_two_sided.values); q = np.empty(len(df)); ranked = df.p_two_sided.values[order] * len(df) / (np.arange(len(df)) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]; df["fdr"] = np.minimum(q, 1.0)
    info = dict(patient=p, cells_total=len(ids), cells_unflagged=len(sel), genes_tested=len(gi), sets_used=",".join("%s(%d)" % (k, len(v)) for k, v in sets.items()), components=",".join(names))
    return df, info

allres, infos = [], []
for p in PATS:
    t0 = time.time(); df, info = run_patient(p); allres.append(df); infos.append(info); print(p, info["cells_unflagged"], "of", info["cells_total"], "cells,", info["genes_tested"], "genes, sets", info["sets_used"], "| %.0fs" % (time.time() - t0), flush=True)
res = pd.concat(allres); res.to_csv("results_r2f_enrichment.csv", index=False); pd.DataFrame(infos).to_csv("results_r2f_info.csv", index=False)"""),
("code", """pd.set_option("display.width", 220)
print(pd.DataFrame(infos).to_string(index=False)); print()
for p in PATS:
    r = res[res.patient == p]; print("=====", p, ": tests", len(r), "| FDR < 0.05:", int((r.fdr < 0.05).sum()), "| nominal p < 0.05:", int((r.p_two_sided < 0.05).sum()), "(expected by chance about %.0f)" % (0.05 * len(r)))
    top = r.sort_values("p_two_sided").head(8)[["component", "gene_set", "genes_in_set", "auc_observed", "auc_null_mean", "auc_null_sd", "p_two_sided", "fdr"]]; print(top.round(4).to_string(index=False)); print()"""),
("md", """## Reading

A hit needs an AUC clearly away from the within-subtype null (and an FDR below 0.05). A pattern of nominal p-values at about the chance rate means the predicted composition carries no detectable within-subtype link to these gene sets. The sets are Ivy GAP anatomical signatures, which are bulk and tumor-centred, so a myeloid cell's response to a niche may not be captured by them even when the transferred niche is real; a negative here does not prove the niche is wrong, it shows that this test does not find evidence that it carries information into the transcriptome beyond the panel."""),
]
build("step9_r2f_enrichment_within_subtype.ipynb", cells)
