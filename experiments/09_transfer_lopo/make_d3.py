from nbtools import build
cells = [
("md", """# STEP 9 D3: within-panel replication

Does the relation between a panel gene and the niche composition, measured in Xenium, reappear in scRNA when the composition is the DM model's prediction?

**Xenium side.** For each patient, all Xenium myeloid cells (the R1 cells), each of the 347 genes, the **measured** neighbor composition (11 types plus the four groups of R2: tumor, vascular, immune, neural): Spearman correlation **within each subtype**, then averaged over subtypes weighted by the patient's unflagged scRNA cell count in that subtype. **scRNA side.** The same patient's unflagged scRNA myeloid cells (aligned DM + MMD model of R3, flagged when at least 3 of 5 fold models flag), the same 347 genes, the **predicted** composition (mean of the five fold models), Spearman within subtype, same weights. Only subtypes with at least 30 cells on both sides are used, so the two vectors are built from the same subtypes with the same weights.

**Statistic.** Per patient and component, the correlation (Pearson, and Spearman) between the 347-long Xenium vector and the 347-long scRNA vector. **Null:** the predicted compositions are shuffled across the scRNA cells within subtype (B = 500) and the scRNA vector recomputed; one-sided p for the observed correlation, and the null mean and sd.

**Caveat on reading.** The predicted composition is a function of the same panel genes in the scRNA cell, so a positive replication shows that the transferred function reproduces the measured gene-composition relations inside the panel; it is not independent evidence of biology. That is why R2 and R2f test genes outside the panel."""),
("code", """import json, time
import numpy as np, pandas as pd
from scipy.stats import rankdata, pearsonr, spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "../../notebook_data/patients/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]; B = 500
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
TYPES = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
GROUPS = {"tumor": ["neoplastic"], "vascular": ["endothelial", "pericytes", "fibroblast"], "immune": ["lymphoid", "myeloid", "microglia"], "neural": ["astrocyte", "neurons", "oligodendrocyte", "OPC"]}
NAMES = TYPES + list(GROUPS)
def comps(C): return np.column_stack([C[:, j] for j in range(11)] + [sum(C[:, TYPES.index(t)] for t in v) for v in GROUPS.values()])
def rs(A):
    R = np.apply_along_axis(rankdata, 0, A).astype(np.float64); return (R - R.mean(0)) / (R.std(0) + 1e-12)

def within(Xg, Cc, sub, subs, w):
    # weighted mean over subtypes of the Spearman correlation (genes x components), rank-standardized inside each subtype
    out = np.zeros((Xg.shape[1], Cc.shape[1]))
    for s, ww in zip(subs, w):
        ix = np.where(sub == s)[0]; out += ww * (rs(Xg[ix]).T @ rs(Cc[ix]) / len(ix))
    return out

rows, null_store, vec = [], {}, {}
for p in PATS:
    t0 = time.time()
    c = np.load("cache_r3_%s.npz" % p, allow_pickle=True); keep = ~c["flagged_aligned"]; pred = c["pred_aligned"][keep]; su = np.array([norm(x) for x in c["subtype"][keep]])
    Xs = np.load(ROOT + p + "/scrna_expr.npy")[keep]
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); sx = np.array([norm(x) for x in m.subtype]); Xx = np.load(ROOT + p + "/xenium_expr.npy"); Cx = np.load(ROOT + p + "/xenium_composition.npy")
    subs = [s for s in sorted(set(su) & set(sx)) if (su == s).sum() >= 30 and (sx == s).sum() >= 30]; w = np.array([(su == s).sum() for s in subs], float); w /= w.sum()
    Cs = comps(pred); Cxx = comps(Cx); ok = (Cs.std(0) > 1e-4) & (Cxx.std(0) > 1e-4)
    kx = np.where(np.isin(sx, subs))[0]; ks = np.where(np.isin(su, subs))[0]
    Vx = within(Xx[kx], Cxx[kx][:, ok], sx[kx], subs, w); Vs = within(Xs[ks], Cs[ks][:, ok], su[ks], subs, w); names = [n for n, o in zip(NAMES, ok) if o]
    rng = np.random.default_rng(0); groups = [np.where(su[ks] == s)[0] for s in subs]; Cks = Cs[ks][:, ok]; nul = np.zeros((B, len(names)))
    Xr = {s: rs(Xs[ks][g]) for s, g in zip(subs, groups)}                                           # expression ranks inside each subtype, computed once
    Vxc = Vx - Vx.mean(0); Vxn = np.sqrt((Vxc ** 2).sum(0))
    for b in range(B):
        Vb = np.zeros_like(Vs)
        for s, g, ww in zip(subs, groups, w):
            Cb = rs(Cks[g][rng.permutation(len(g))]); Vb += ww * (Xr[s].T @ Cb / len(g))
        Vbc = Vb - Vb.mean(0); nul[b] = (Vxc * Vbc).sum(0) / (Vxn * np.sqrt((Vbc ** 2).sum(0)) + 1e-12)
    for j, nm in enumerate(names):
        r_p = pearsonr(Vx[:, j], Vs[:, j])[0]; r_s = spearmanr(Vx[:, j], Vs[:, j]).correlation
        rows.append(dict(patient=p, component=nm, subtypes_used=len(subs), pearson=r_p, spearman=r_s, null_mean=nul[:, j].mean(), null_sd=nul[:, j].std(), null_q95=np.quantile(nul[:, j], 0.95), null_q05=np.quantile(nul[:, j], 0.05), p_one_sided=(1 + (nul[:, j] >= r_p).sum()) / (B + 1)))
    print(p, "subtypes", subs, "| %.0fs" % (time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_d3_replication.csv", index=False)"""),
("code", """pd.set_option("display.width", 220)
print(res.pivot(index="component", columns="patient", values="pearson").round(3).to_string()); print()
print("null mean (sd) per patient, typical:", res.groupby("patient")[["null_mean", "null_sd"]].mean().round(3).to_dict()); print()
print("components with observed correlation above the null 95th percentile (one-sided p < 0.05), by patient:")
for p in PATS: r = res[res.patient == p]; print(p, int((r.p_one_sided < 0.05).sum()), "of", len(r), "|", ", ".join(r[r.p_one_sided < 0.05].component))
print("\\nmean correlation per patient:", res.groupby("patient").pearson.mean().round(3).to_dict())"""),
("code", """fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, p in zip(axes, PATS):
    r = res[res.patient == p].reset_index(drop=True); x = np.arange(len(r))
    ax.bar(x, r.pearson, color=np.where(r.p_one_sided < 0.05, "tab:blue", "0.7")); ax.errorbar(x, r.null_mean, yerr=[r.null_mean - r.null_q05, r.null_q95 - r.null_mean], fmt="o", color="k", ms=3, lw=1, label="shuffled within subtype (5th to 95th percentile)")
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x); ax.set_xticklabels(r.component, rotation=75, fontsize=7); ax.set_title(p + " (%d subtypes)" % r.subtypes_used.iloc[0], fontsize=9)
axes[0].set_ylabel("correlation of the 347-gene correlation vectors\\nXenium (measured) vs scRNA (predicted)"); axes[0].legend(fontsize=6, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig("fig_d3_replication.png", dpi=150); plt.close(fig); print("saved fig_d3_replication.png")"""),
]
build("step9_d3_replication.ipynb", cells)
