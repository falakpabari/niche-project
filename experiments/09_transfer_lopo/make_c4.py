from nbtools import build
cells = [
("md", """# STEP 9 C4: three-hypothesis biology test on scRNA

**Question.** Within a myeloid subtype, do unflagged scRNA cells with a higher predicted niche component score higher on the matching myeloid program, in genes outside the 347-gene panel? Three pre-stated hypotheses, each with a **positive** expected sign: H1 hypoxia TAM program against the predicted **neoplastic** fraction (the 11 types have no necrosis class; necrotic and perinecrotic regions are tumor-cell dense, so the tumor-cell share is the stand-in, and this is an assumption); H2 perivascular TAM program against the predicted **vascular** fraction (endothelial + pericytes + fibroblast); H3 homeostatic microglia program against the predicted **non-neoplastic brain** fraction (astrocyte + neurons + oligodendrocyte + OPC).

**Gene programs, after literature verification** (Sattiraju 2023 Immunity; Kloosterman 2024 Cell; Antunes 2021 Nat Neurosci; Hara 2021 Cancer Cell; Greenwald 2024 Cell; Liu 2024 Acta Neuropathol Commun). Verification was by reading the papers' text where open (full text of Sattiraju, Kloosterman first 200k characters, Hara main text, the Greenwald **preprint**, Liu only partly; Antunes only abstract and a secondary review, supplementary gene tables not read). Status: C confirmed with a named source, W weak (source names the state but the gene is not myeloid-specific or only a secondary source), N not found in any of the six, X contradicted or contested.

| program | gene | status | note |
|---|---|---|---|
| hypoxia TAM | VEGFA, SLC2A1 | C | Sattiraju: hypoxic TAM cluster markers |
| hypoxia TAM | BNIP3 | W | Antunes (via review) hypoxic Mo-TAMs |
| hypoxia TAM | HILPDA | W | Liu: palisading necrosis niche, spatial not myeloid |
| hypoxia TAM | NDRG1, CA9 | W | Greenwald preprint hypoxia markers, tumor and spatial |
| hypoxia TAM | ADM | N | **dropped** |
| lipid-laden macrophage | GPNMB | C | Kloosterman (GPNMB-high lipid-laden macrophages) |
| lipid-laden macrophage | APOE, APOC1 | C | Kloosterman cholesterol-efflux genes (APOE also hypoxic-MES-contested in Liu-derived reviews) |
| lipid-laden macrophage | FABP5 | W | Antunes (via review) |
| lipid-laden macrophage | LGALS3, TREM2 | X | pan-macrophage module in Kloosterman, **dropped** |
| lipid-laden macrophage | SPP1 | X | tumor ligand in Sattiraju, perinecrotic hypoxic-MES in Liu, **dropped** |
| perivascular TAM | LYVE1, CD163 | C (weak) | Sattiraju mentions both, with no overt expression among TAMs |
| perivascular TAM | MRC1 | X | hypoxic TAM gene in Sattiraju, **dropped** |
| perivascular TAM | F13A1, FOLR2, SELENOP | N | not found in the six papers, **dropped** |
| homeostatic microglia | P2RY12 | C | Kloosterman, Hara |
| homeostatic microglia | TMEM119 | C | Sattiraju |
| homeostatic microglia | SALL1 | C (weak) | Kloosterman (microglia-specific accessibility) |
| homeostatic microglia | CX3CR1 | W | Hara (macrophage receptor, not a homeostatic marker there) |
| homeostatic microglia | CSF1R | X | lower in MES macrophages, not a state marker, **dropped** |
| homeostatic microglia | SLC2A5 | N | **dropped** |

**Panel overlap removes most of the verified genes.** VEGFA, BNIP3, HILPDA (H1), CD163 (H2), P2RY12, TMEM119, CX3CR1 (H3) and GPNMB (lipid) are among the 347 panel genes and are removed, as instructed (outside the panel only). The tested lists are therefore H1 SLC2A1, NDRG1, CA9; **H2 LYVE1 alone; H3 SALL1 alone**. H2 and H3 are single-gene tests and should be read as such. No replacement outside the panel could be confirmed in the six papers, so none was added. The perivascular program is also **under-supported by these six papers**, so H2 is the weakest test. The originally proposed gene lists (minus panel genes) are run as a sensitivity analysis and reported separately; the criterion is applied to the verified lists.

**Statistic.** Per patient, unflagged scRNA myeloid cells (aligned DM + MMD model of R3, flagged when at least 3 of 5 fold models flag), program score per cell with `scanpy.tl.score_genes` on the full-transcriptome log2 CPM (25 expression bins, 50 control genes per gene, seed 0). Within each subtype with at least 50 cells, cells are put in quintiles of the predicted component, and the statistic is the Spearman correlation between quintile index and program score; the patient value is the cell-count-weighted mean over subtypes. **Null:** predictions shuffled within subtype (B = 500). **Criterion for support:** the same sign and outside the null (two-sided p < 0.05) in all four patients."""),
("code", """import json, time
import numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, anndata as ad
from scipy.stats import rankdata
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "../../notebook_data/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]; B = 500
TYPES = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
COMP = {"H1 hypoxia TAM": ["neoplastic"], "H2 perivascular TAM": ["endothelial", "pericytes", "fibroblast"], "H3 homeostatic microglia": ["astrocyte", "neurons", "oligodendrocyte", "OPC"]}
VERIFIED = {"H1 hypoxia TAM": ["VEGFA", "SLC2A1", "BNIP3", "HILPDA", "NDRG1", "CA9"], "H2 perivascular TAM": ["LYVE1", "CD163"], "H3 homeostatic microglia": ["P2RY12", "TMEM119", "SALL1", "CX3CR1"]}
ORIGINAL = {"H1 hypoxia TAM": ["VEGFA", "ADM", "SLC2A1", "HILPDA", "BNIP3", "NDRG1", "CA9"], "H2 perivascular TAM": ["LYVE1", "CD163", "MRC1", "F13A1", "FOLR2", "SELENOP"], "H3 homeostatic microglia": ["P2RY12", "CX3CR1", "TMEM119", "SALL1", "CSF1R", "SLC2A5"]}
LIPID = ["GPNMB", "APOE", "APOC1", "FABP5"]                      # lipid-laden program, scored and reported but not one of the three hypotheses tested (no matching niche component)
M = sp.load_npz(ROOT + "scrna_full/scrna_myeloid_full.npz").tocsr(); cells_df = pd.read_csv(ROOT + "scrna_full/cells.csv"); genes = np.array(open(ROOT + "scrna_full/genes.txt").read().split("\\n"))[:M.shape[1]]
panel = set(open(ROOT + "snu21/genes.txt").read().split("\\n")); gset = set(genes)
def clean(d):
    out = {}
    for k, v in d.items():
        inpanel = [g for g in v if g in panel]; missing = [g for g in v if g not in gset]; keep = [g for g in v if g not in panel and g in gset]; out[k] = keep
        print("%-26s keep %-48s in panel (removed): %s | not in matrix: %s" % (k, ",".join(keep), ",".join(inpanel) or "-", ",".join(missing) or "-"))
    return out
print("VERIFIED lists:"); VER = clean(VERIFIED); print("\\nORIGINAL lists (sensitivity):"); ORI = clean(ORIGINAL); print("\\nlipid program:"); LIP = clean({"lipid-laden macrophage": LIPID})"""),
("code", """def comp_of(pred, names): return sum(pred[:, TYPES.index(t)] for t in names)
def quint(x):
    r = rankdata(x, method="ordinal"); return np.minimum(((r - 1) * 5 // len(x)).astype(int), 4)
def trend(score, comp, groups, rng=None):
    # weighted mean over subtypes of Spearman(quintile index, score); also the quintile profile of the within-subtype centered score
    num, w, prof = 0.0, 0.0, np.zeros(5); pw = np.zeros(5)
    for g in groups:
        c = comp[g] if rng is None else comp[rng.permutation(g)]
        q = quint(c); s = score[g]
        if s.std() < 1e-12: continue
        rq, rs = rankdata(q), rankdata(s); num += len(g) * np.corrcoef(rq, rs)[0, 1]; w += len(g)
        sc_ = s - s.mean()
        for k in range(5): prof[k] += sc_[q == k].sum(); pw[k] += (q == k).sum()
    return num / w, prof / np.maximum(pw, 1)
out_rows, prof_store = [], {}
for p in PATS:
    t0 = time.time(); c = np.load("cache_r3_%s.npz" % p, allow_pickle=True); keep = ~c["flagged_aligned"]; pred = c["pred_aligned"][keep]; su = c["subtype"][keep]
    pos = pd.Series(np.arange(len(cells_df)), index=cells_df.cell_id)[c["cell_id"][keep]].values
    A = ad.AnnData(M[pos]); A.var_names = pd.Index(genes); A.var_names_make_unique(); A.obs["subtype"] = su
    scores = {}
    for tag, lists in [("verified", VER), ("original", ORI)]:
        for k, gl in lists.items():
            if len(gl) >= 1: sc.tl.score_genes(A, gl, score_name="s", random_state=0, ctrl_size=min(50, len(gl) * 50)); scores[(tag, k)] = A.obs["s"].values.copy()
    for k, gl in LIP.items(): sc.tl.score_genes(A, gl, score_name="s", random_state=0); scores[("verified", k)] = A.obs["s"].values.copy()
    groups = [np.where(su == s)[0] for s in sorted(set(su)) if (su == s).sum() >= 50]
    for hyp, names in COMP.items():
        comp = comp_of(pred, names)
        for tag in ["verified", "original"]:
            if (tag, hyp) not in scores: continue
            obs, prof = trend(scores[(tag, hyp)], comp, groups); rng = np.random.default_rng(0); nul = np.empty(B); nprof = np.empty((B, 5))
            for b in range(B): nul[b], nprof[b] = trend(scores[(tag, hyp)], comp, groups, rng)
            pv = (1 + (np.abs(nul) >= abs(obs)).sum()) / (B + 1)
            out_rows.append(dict(patient=p, hypothesis=hyp, genes=tag, n_genes=len((VER if tag == "verified" else ORI)[hyp]), n_cells=int(sum(len(g) for g in groups)), subtypes=len(groups), spearman=obs, null_mean=nul.mean(), null_lo=np.quantile(nul, 0.025), null_hi=np.quantile(nul, 0.975), p_two_sided=pv, sign="+" if obs > 0 else "-"))
            if tag == "verified": prof_store[(p, hyp)] = (prof, np.quantile(nprof, 0.025, axis=0), np.quantile(nprof, 0.975, axis=0))
    comp_ = comp_of(pred, COMP["H1 hypoxia TAM"])
    print(p, "cells", int(sum(len(g) for g in groups)), "of", len(su), "subtypes used", len(groups), "| %.0fs" % (time.time() - t0), flush=True)
res = pd.DataFrame(out_rows); res.to_csv("results_c4_trends.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
v = res[res.genes == "verified"]; print("VERIFIED gene lists:"); print(v[["patient", "hypothesis", "n_genes", "n_cells", "spearman", "null_lo", "null_hi", "p_two_sided", "sign"]].round(3).to_string(index=False))
print("\\ncriterion (same sign in all four patients and p < 0.05 in all four), verified lists:")
for h in COMP:
    r = v[v.hypothesis == h]; same = r.sign.nunique() == 1; out = (r.p_two_sided < 0.05).all(); print("%-26s signs %s | p<0.05 in %d of 4 | same sign: %s | outside null in all four: %s | SUPPORTED: %s" % (h, "".join(r.sign), int((r.p_two_sided < 0.05).sum()), same, out, same and out and r.sign.iloc[0] == "+"))
o = res[res.genes == "original"]; print("\\nSENSITIVITY: original gene lists (panel genes removed):"); print(o[["patient", "hypothesis", "n_genes", "spearman", "null_lo", "null_hi", "p_two_sided", "sign"]].round(3).to_string(index=False))"""),
("code", """fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), sharex=True)
for i, hyp in enumerate(COMP):
    for j, p in enumerate(PATS):
        ax = axes[i, j]; prof, lo, hi = prof_store[(p, hyp)]; r = v[(v.patient == p) & (v.hypothesis == hyp)].iloc[0]
        ax.fill_between(range(1, 6), lo, hi, color="0.85", label="shuffled within subtype (2.5 to 97.5%)"); ax.plot(range(1, 6), prof, "o-", color="tab:red" if r.p_two_sided < 0.05 else "tab:blue")
        ax.axhline(0, color="k", lw=0.4); ax.set_title("%s, %s\\nSpearman %+.2f, p %.3f" % (hyp.split(" ", 1)[0], p, r.spearman, r.p_two_sided), fontsize=8)
        if j == 0: ax.set_ylabel(hyp.split(" ", 1)[1] + "\\nscore (centered in subtype)", fontsize=7)
        if i == 2: ax.set_xlabel("quintile of predicted component", fontsize=7)
axes[0, 0].legend(fontsize=6, frameon=False, loc="best")
fig.tight_layout(); fig.savefig("fig_c4_programs.png", dpi=150); plt.close(fig); print("saved fig_c4_programs.png")"""),
]
build("step9_c4_programs.ipynb", cells)
