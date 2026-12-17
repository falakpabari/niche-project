from nbtools import build
cells = [
("md", """# STEP 9 E2b: held-out-marker biology test (within-panel validation)

**Design.** The in-panel marker genes were removed from the model input (E2a). Here each marker set is scored from those same genes, which the model never saw, and compared with the niche composition component it should track. Score = mean over the set's genes of the per-gene z-score across the patient's cells (Xenium cells and scRNA cells scored separately; the statistics below are rank-based within subtype, so the different normalizations of the two platforms do not matter).

| set | in-panel genes | component it should track (positive) |
|---|---|---|
| hypoxia | VEGFA, BNIP3, HILPDA (SLC2A1, NDRG1, CA9 are not in the panel) | neoplastic share (stand-in for the necrotic and hypoxic niche; the 11 types have no necrosis class) |
| perivascular | CD163, MRC1 (LYVE1, F13A1 are not in the panel) | vascular share (endothelial + pericytes + fibroblast) |
| homeostatic microglia | P2RY12, CX3CR1, TMEM119 | non-neoplastic brain share (astrocyte + neurons + oligodendrocyte + OPC) |

MRC1 is contested in the literature check (a hypoxic TAM gene in Sattiraju 2023), so the perivascular set is two genes and weakly supported. **Statistic:** within each subtype with at least 30 cells in both datasets, the Spearman correlation between the set score and the component, averaged over subtypes with weights equal to the patient's unflagged scRNA cell counts per subtype (the same weights for every row); a quintile version (Spearman between the within-subtype quintile of the component and the score) is also reported. **Step 1, positive control (Xenium):** on the held-out blocks (cells held out in at least one of the five block folds), the score against the **measured** composition; also against the marker-free model's **predicted** composition on those cells. **Step 2, the test (scRNA):** the unflagged scRNA cells (marker-free aligned DM + MMD model, flagged when at least 3 of 5 fold models flag), the score against the **predicted** component. **Null:** the component shuffled across cells within subtype (B = 300). **Criterion:** in all four patients the scRNA association has the sign of the Xenium measured association and at least half its magnitude.

**Scope.** This is within-panel validation: the held-out genes are panel genes, so it tests whether the transfer carries the information that those genes carry when they are hidden from the model. Testing genes beyond the panel needs a dataset with a larger spatial panel."""),
("code", """import json, time
import numpy as np, pandas as pd
from scipy.stats import rankdata
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "../../notebook_data/patients/"; PATS = ["SNU21", "SNU18", "SNU25", "SNU33"]; B = 300
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
TYPES = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
GENES = open(ROOT + "SNU18/genes.txt").read().split("\\n")
SETS = {"hypoxia": ["VEGFA", "SLC2A1", "HILPDA", "BNIP3", "NDRG1", "CA9"], "perivascular": ["LYVE1", "CD163", "MRC1", "F13A1"], "homeostatic microglia": ["P2RY12", "CX3CR1", "TMEM119"]}
COMP = {"hypoxia": ["neoplastic"], "perivascular": ["endothelial", "pericytes", "fibroblast"], "homeostatic microglia": ["astrocyte", "neurons", "oligodendrocyte", "OPC"]}
SETS = {k: [g for g in v if g in GENES] for k, v in SETS.items()}; print("in-panel genes used:", SETS)
cmp_ = lambda M, names: M[:, [TYPES.index(t) for t in names]].sum(1)
def zscore(X): return (X - X.mean(0)) / (X.std(0) + 1e-9)
def sstd(a): a = a - a.mean(); return a / (a.std() + 1e-12)
def quint(x):
    r = rankdata(x, method="ordinal"); return np.minimum(((r - 1) * 5 // len(x)).astype(int), 4)

class Assoc:
    # weighted mean over subtypes of the within-subtype Spearman (and quintile version) between a score and a component; the null permutes the component within subtype
    def __init__(self, score, comp, sub, subs, w):
        self.w = w; self.items = []
        for s in subs:
            ix = np.where(sub == s)[0]; rs = sstd(rankdata(score[ix])); rc = sstd(rankdata(comp[ix])); rq = sstd(rankdata(quint(comp[ix])))
            self.items.append((len(ix), rs, rc, rq))
    def stat(self, perm=None, rng=None):
        sp = qs = 0.0
        for (n, rs, rc, rq), w in zip(self.items, self.w):
            pi = np.arange(n) if rng is None else rng.permutation(n); sp += w * float(rs @ rc[pi]) / n; qs += w * float(rs @ rq[pi]) / n
        return sp, qs
    def null(self, B, seed=0):
        rng = np.random.default_rng(seed); out = np.array([self.stat(rng=rng) for _ in range(B)]); return out

rows = []; D = {}
for p in PATS:
    t0 = time.time(); m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); sm = pd.read_csv(ROOT + p + "/scrna_meta.csv"); c = np.load("cache_e2_%s.npz" % p, allow_pickle=True)
    Xx = np.load(ROOT + p + "/xenium_expr.npy"); Xs = np.load(ROOT + p + "/scrna_expr.npy"); comp = np.load(ROOT + p + "/xenium_composition.npy")
    sub_x = np.array([norm(s) for s in m.subtype]); held = m[["block_holdout_rep%d" % r for r in range(5)]].values.any(1); keep = ~c["flagged_aligned"]; sub_s = np.array([norm(s) for s in c["subtype"]])[keep]; pred = c["pred_aligned"][keep]
    subs = [s for s in sorted(set(sub_x[held]) & set(sub_s)) if (sub_x[held] == s).sum() >= 30 and (sub_s == s).sum() >= 30]; w = np.array([(sub_s == s).sum() for s in subs], float); w /= w.sum()
    hx = np.where(held)[0]; hp = c["hold_pred"]
    for st, gl in SETS.items():
        gi = [GENES.index(g) for g in gl]; sx = zscore(Xx[:, gi]).mean(1); ss = zscore(Xs[:, gi]).mean(1)[keep]
        for meas, (score, cmat, sub, idx) in {"Xenium measured": (sx[hx], comp[hx], sub_x[hx], None), "Xenium model-predicted": (sx[hx], hp[hx], sub_x[hx], None), "scRNA model-predicted": (ss, pred, sub_s, None)}.items():
            A = Assoc(score, cmp_(cmat, COMP[st]), sub, subs, w); sp, qs = A.stat(); nl = A.null(B)
            rows.append(dict(patient=p, marker_set=st, n_genes=len(gl), measurement=meas, subtypes=len(subs), n_cells=int(np.isin(sub, subs).sum()), spearman=sp, quintile=qs, null_mean=nl[:, 0].mean(), null_lo=np.quantile(nl[:, 0], 0.025), null_hi=np.quantile(nl[:, 0], 0.975), p_two_sided=(1 + (np.abs(nl[:, 0]) >= abs(sp)).sum()) / (B + 1), null_lo_q=np.quantile(nl[:, 1], 0.025), null_hi_q=np.quantile(nl[:, 1], 0.975), p_quintile=(1 + (np.abs(nl[:, 1]) >= abs(qs)).sum()) / (B + 1)))
    print(p, "subtypes", subs, "| %.0fs" % (time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_e2_marker_validation.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
for st in SETS:
    print("=====", st, SETS[st]); print(res[res.marker_set == st].pivot(index="patient", columns="measurement", values="spearman").loc[PATS].round(3).to_string())
print("\\nCRITERION (scRNA reproduces the sign and at least half the magnitude of the Xenium measured association, in all four patients):")
crit = []
for st in SETS:
    ok_all = True
    for p in PATS:
        x = res[(res.patient == p) & (res.marker_set == st) & (res.measurement == "Xenium measured")].iloc[0]; s = res[(res.patient == p) & (res.marker_set == st) & (res.measurement == "scRNA model-predicted")].iloc[0]
        ok = bool(np.sign(s.spearman) == np.sign(x.spearman) and abs(s.spearman) >= 0.5 * abs(x.spearman)); ok_all &= ok
        crit.append(dict(marker_set=st, patient=p, xenium=x.spearman, xenium_p=x.p_two_sided, expected_sign_positive=bool(x.spearman > 0), scrna=s.spearman, scrna_p=s.p_two_sided, ratio=s.spearman / x.spearman if x.spearman != 0 else np.nan, passes=ok))
    print("%-22s passes in all four: %s" % (st, ok_all))
cr = pd.DataFrame(crit); cr.to_csv("results_e2_criterion.csv", index=False); print(cr.round(3).to_string(index=False))"""),
("code", """fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), sharey="row")
cols = {"Xenium measured": "tab:blue", "Xenium model-predicted": "lightsteelblue", "scRNA model-predicted": "tab:orange"}
for i, st in enumerate(SETS):
    for j, p in enumerate(PATS):
        ax = axes[i, j]; r = res[(res.patient == p) & (res.marker_set == st)].set_index("measurement")
        for k, (name, col) in enumerate(cols.items()):
            v = r.loc[name]; ax.bar(k, v.spearman, color=col, edgecolor="k" if v.p_two_sided < 0.05 else "none"); ax.errorbar(k, v.null_mean, yerr=[[v.null_mean - v.null_lo], [v.null_hi - v.null_mean]], fmt="_", color="k", capsize=3, lw=1)
        ax.axhline(0, color="k", lw=0.4); ax.set_xticks(range(3)); ax.set_xticklabels(["Xenium\\nmeasured", "Xenium\\nmodel", "scRNA\\nmodel"], fontsize=7); ax.set_title("%s, %s (%d genes)" % (st, p, r.n_genes.iloc[0]), fontsize=8)
        if j == 0: ax.set_ylabel("within-subtype Spearman,\\nscore vs component", fontsize=7)
fig.suptitle("Held-out-marker test: bars = association; black marks = 2.5 to 97.5% of the shuffled-within-subtype null; outlined bar = outside the null (p < 0.05)", fontsize=8)
fig.tight_layout(); fig.savefig("fig_e2_markers.png", dpi=150); plt.close(fig); print("saved fig_e2_markers.png")"""),
]
build("step9_e2b_marker_validation.ipynb", cells)
