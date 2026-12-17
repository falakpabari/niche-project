import sys; sys.path.insert(0, "../10_context")
from nbtools import build
cells = [
("md", """# External baselines: one table per dataset and one combined figure

Per dataset: method by within-sample and leave-one-sample-out (LOSO; patients in NSCLC, animals in brain) fraction of each sample's own block ceiling, with Spearman, mean over samples of the mean over repeats; sources `results_<dataset>_all.csv` (DM head, kNN, ridge, floor within sample; DM head LOSO), `results_<dataset>_baselines_*.csv` (MLP with MSE, multinomial head, Tangram-style mapping within and LOSO; kNN, ridge and floor LOSO), `results_envi_<dataset>.csv` (ENVI latent + ridge, spatial-only). Methods run on fewer repeats (ENVI and, for NSCLC, Tangram: repeats 0 and 1) are compared with the DM head on the same repeats (rows 'DM head, repeats ...'). GBM (SNU21) numbers come from the earlier STEP9 and STEP10 results (same ceilings and folds): within block holdout with all training cells (`experiments/09_transfer_lopo/results_baselines_table.csv`, `experiments/10_context/results_m1_table.csv`, `experiments/10_context/results_tangram_heldout.csv`) and LOPO for SNU21 (`experiments/09_transfer_lopo/results_r1_lopo.csv`); methods not run for GBM leave-one-patient-out are left empty."""),
("code", """import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
METHODS = ["DM head", "MLP (MSE)", "multinomial head", "ridge", "ENVI latent + ridge", "kNN regression", "Tangram-style mapping", "subtype-mean floor"]
def load(ds):
    P = lambda f: "%s/%s" % (ds, f); a = pd.read_csv(P("results_%s_all.csv" % ds)); out = []
    w = a[(a.setting == "within sample")].copy(); out.append(w.assign(split = "within", group = np.nan))
    l = a[(a.setting == "LOSO DM") & (a.model == "DM head")].copy(); out.append(l.assign(split = "LOSO"))
    for part, split in (("within", "within"), ("loso", "LOSO")):
        f = P("results_%s_baselines_%s.csv" % (ds, part))
        if os.path.exists(f): out.append(pd.read_csv(f).assign(split = split))
    f = P("results_envi_%s.csv" % ds)
    if os.path.exists(f): e = pd.read_csv(f); e["model"] = "ENVI latent + ridge"; out.append(e.assign(split = np.where(e.setting == "LOSO", "LOSO", "within")))
    R = pd.concat(out, ignore_index = True); return R[["split", "model", "sample", "repeat", "fraction", "spearman"] + [c for c in ("seconds", "steps") if c in R.columns]]
def table(R):
    rows = []; part = {m: sorted(R[(R.model == m)].repeat.unique()) for m in R.model.unique()}
    extra = []
    for k in ("ENVI latent + ridge", "Tangram-style mapping"):
        if k in part and len(part[k]) < 5 and tuple(part[k]) not in [e[1] for e in extra]: extra.append(("DM head, repeats " + ",".join(map(str, part[k])) + " (as " + k.split()[0] + ")", tuple(part[k])))
    for m in METHODS + [e[0] for e in extra]:
        base = "DM head" if m.startswith("DM head,") else m; sub = R[R.model == base]
        if sub.empty: continue
        reps = part[base]
        if m.startswith("DM head,"):
            reps = sorted(dict(extra)[m]); sub = sub[sub.repeat.isin(reps)]
        row = dict(method = m, repeats = ",".join(map(str, reps)))
        for sp_ in ("within", "LOSO"):
            s = sub[sub.split == sp_]; g = s.groupby("sample")[["fraction", "spearman"]].mean()
            row[sp_ + " fraction"] = g.fraction.mean() if len(g) else np.nan; row[sp_ + " Spearman"] = g.spearman.mean() if len(g) else np.nan; row[sp_ + " min..max"] = ("%.2f..%.2f" % (g.fraction.min(), g.fraction.max())) if len(g) else ""
        if "seconds" in sub.columns and sub.seconds.notna().any(): row["train seconds per fit"] = sub.seconds.median()
        rows.append(row)
    return pd.DataFrame(rows)
T = {}
for ds in ("brain", "nsclc"):
    if os.path.exists("%s/results_%s_baselines_loso.csv" % (ds, ds)):
        R = load(ds); T[ds] = table(R); T[ds].to_csv("%s/results_%s_baseline_table.csv" % (ds, ds), index = False); print("=====", ds); print(T[ds].round(3).to_string(index = False)); print()
        order = T[ds][T[ds].method.isin(METHODS)].set_index("method"); print("ordering within:", " > ".join(order["within fraction"].sort_values(ascending = False).index)); print("ordering LOSO:  ", " > ".join(order["LOSO fraction"].dropna().sort_values(ascending = False).index)); print()"""),
("code", """# GBM (SNU21) from the earlier results
b = pd.read_csv("../09_transfer_lopo/results_baselines_table.csv").set_index("method"); m1 = pd.read_csv("../10_context/results_m1_table.csv"); m1 = m1[(m1.regime == "block") & (m1.n == "all")].iloc[0]; tg = pd.read_csv("../10_context/results_tangram_heldout.csv"); r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); r1 = r1[r1.unseen == "SNU21"].groupby("model")[["fraction", "spearman"]].mean()
gbm = pd.DataFrame([dict(method = "DM head", w = b.loc["DM head", "block_fraction"], ws = b.loc["DM head", "block_spearman"], l = r1.loc["DM, leave-one-patient-out (pooled scaling)", "fraction"], ls = r1.loc["DM, leave-one-patient-out (pooled scaling)", "spearman"]),
  dict(method = "MLP (MSE)", w = b.loc["MLP", "block_fraction"], ws = b.loc["MLP", "block_spearman"], l = np.nan, ls = np.nan), dict(method = "multinomial head", w = m1.multinomial_fraction, ws = m1.multinomial_spearman, l = np.nan, ls = np.nan),
  dict(method = "ridge", w = b.loc["ridge on 347 genes", "block_fraction"], ws = b.loc["ridge on 347 genes", "block_spearman"], l = np.nan, ls = np.nan), dict(method = "ENVI latent + ridge", w = b.loc["ENVI latent + ridge head on paired cells", "block_fraction"], ws = b.loc["ENVI latent + ridge head on paired cells", "block_spearman"], l = np.nan, ls = np.nan),
  dict(method = "kNN regression", w = b.loc["kNN regression", "block_fraction"], ws = b.loc["kNN regression", "block_spearman"], l = r1.loc["kNN, leave-one-patient-out", "fraction"], ls = r1.loc["kNN, leave-one-patient-out", "spearman"]),
  dict(method = "Tangram-style mapping", w = tg.tangram_fraction.mean(), ws = tg.tangram_spearman.mean(), l = np.nan, ls = np.nan), dict(method = "subtype-mean floor", w = tg.floor_fraction.mean(), ws = np.nan, l = r1.loc["subtype mean, leave-one-patient-out", "fraction"], ls = r1.loc["subtype mean, leave-one-patient-out", "spearman"])]).set_index("method")
gbm.columns = ["within fraction", "within Spearman", "LOSO fraction", "LOSO Spearman"]; gbm.to_csv("gbm_snu21_baseline_table.csv"); print("GBM (SNU21):"); print(gbm.round(3).to_string())"""),
("code", """panels = [("GBM, SNU21 (Xenium, myeloid)", gbm.reset_index())] + [(t, T[ds][T[ds].method.isin(METHODS)].reset_index(drop = True)) for ds, t in (("nsclc", "CosMx NSCLC (myeloid)"), ("brain", "Mouse brain MERFISH (microglia)")) if ds in T]
fig, axes = plt.subplots(1, len(panels), figsize = (5.2 * len(panels), 4.6), sharey = True); axes = np.atleast_1d(axes); w = 0.38
for ax, (title, df) in zip(axes, panels):
    df = df.set_index("method").reindex(METHODS); x = np.arange(len(METHODS)); ax.bar(x - w / 2, df["within fraction"], w, color = "#08519c", label = "within sample"); ax.bar(x + w / 2, df["LOSO fraction"], w, color = "#b5651d", label = "leave one sample out")
    ax.axhline(0, color = "k", linewidth = 0.6); ax.set_xticks(x); ax.set_xticklabels(["DM", "MLP\\n(MSE)", "multi-\\nnomial", "ridge", "ENVI\\nlatent", "kNN", "Tangram", "floor"], fontsize = 8); ax.set_title(title, fontsize = 10); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("fraction of the sample's block ceiling"); axes[0].legend(frameon = False, fontsize = 8); plt.tight_layout(); plt.savefig("external_baselines.png", dpi = 160); plt.show()"""),
]
build("external_baselines_summary.ipynb", cells)
