"""Interim report: collect the five-fold baselines, the week-1 SHERLOCK runs and the fold-0 SHERLOCK variants into report tables and one figure."""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "results/interim"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)

# ---------- five-fold baselines (mean +- sd over folds 0-4)
bs = pd.read_csv(HERE / "results/baselines_folds/metrics_summary.csv")
bs["method_label"] = bs["method"] + np.where(bs["placebo"], " [shuffled neighborhoods]", "")
bs["effect_r"] = bs.apply(lambda r: f"{r.effect_r_mean:.2f} +- {r.effect_r_sd:.2f}", axis=1); bs["fraction_of_ceiling"] = bs.apply(lambda r: f"{r.frac_ceiling_mean:.2f} +- {r.frac_ceiling_sd:.2f}", axis=1)
t1 = bs.pivot(index="method_label", columns="control", values=["effect_r", "fraction_of_ceiling"]); t1.to_csv(OUT / "table_baselines_5fold.csv"); print(t1.to_string())

# ---------- SHERLOCK runs on fold 0: week-1 (v1) and the variants
rows = []
for c in ("lowfrac", "avgcomp"):
    f = HERE / f"results/sherlock_snu21/{c}_rep0/summary.json"
    if f.exists():
        s = json.load(open(f)); rows.append(dict(variant="v1", control=c, placebo=False, best_val_epoch=np.nan, train_r=s["sherlock_effect_r_train"], val_r=np.nan, test_r=s["sherlock_effect_r_heldout"], ceiling=s["noise_ceiling_spearman_brown"]))
for f in sorted(glob.glob(str(HERE / "results/sherlock_variants/*/summary.json"))):
    s = json.load(open(f)); rows.append(dict(variant=s["variant"], control=s["control"], placebo=s["placebo"], best_val_epoch=s["best_val_epoch"], train_r=s["train_r"], val_r=s["val_r_best"], test_r=s["test_r"], ceiling=s["ceiling_sb"]))
sh = pd.DataFrame(rows); sh["test_fraction_of_ceiling"] = sh["test_r"] / sh["ceiling"]; sh["train_minus_test"] = sh["train_r"] - sh["test_r"]
sh["variant"] = pd.Categorical(sh["variant"], ["v1", "v1_placebo", "retune", "retune_placebo", "retune_dose", "retune_dose_placebo"], ordered=True); sh = sh.sort_values(["control", "variant"]); sh.to_csv(OUT / "table_sherlock_fold0.csv", index=False); print(sh.round(3).to_string(index=False))

# ---------- agreement of predicted effects across the two control definitions (SHERLOCK variants, fold 0)
agr = []
for v in sh["variant"].unique():
    a, b = HERE / f"results/sherlock_variants/{v}_lowfrac_rep0/predicted_effects_test.csv", HERE / f"results/sherlock_variants/{v}_avgcomp_rep0/predicted_effects_test.csv"
    if a.exists() and b.exists():
        pa, pb = pd.read_csv(a, index_col=0), pd.read_csv(b, index_col=0); idx = [l for l in pa.index if l in pb.index]
        agr.append(dict(variant=v, n_labels=len(idx), flat_r_predicted_effects=float(pearsonr(pa.loc[idx].values.ravel(), pb.loc[idx].values.ravel())[0])))
pd.DataFrame(agr).to_csv(OUT / "table_predicted_effect_agreement_across_controls.csv", index=False); print(pd.DataFrame(agr).round(3).to_string(index=False))

# ---------- figure: held-out effect r as a fraction of the ceiling (baselines: 5-fold mean +- sd; SHERLOCK variants: fold 0 only, no error bar)
fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
for ax, c in zip(axs, ("lowfrac", "avgcomp")):
    items = [(r.method_label, r.frac_ceiling_mean, r.frac_ceiling_sd, "base", r.placebo) for r in bs[bs.control == c].itertuples()]
    items += [(f"SHERLOCK {r.variant}" + (" [shuffled]" if r.placebo else "") + " (fold 0)", r.test_fraction_of_ceiling, 0.0, "sherlock", r.placebo) for r in sh[sh.control == c].itertuples()]
    items.sort(key=lambda t: t[1]); y = np.arange(len(items))
    for k, (name, v, e, kind, pl) in enumerate(items):
        ax.barh(k, v, xerr=e if e > 0 else None, height=.65, color=("#bbbbbb" if pl else ("#4c78a8" if kind == "base" else "#e45756")), hatch=("//" if kind == "sherlock" else None), edgecolor="white")
    ax.set_yticks(y); ax.set_yticklabels([t[0] for t in items], fontsize=7); ax.axvline(0, color="k", lw=.5); ax.set_title(f"controls: {c}", fontsize=9); ax.set_xlabel("held-out effect r / split-half noise ceiling")
fig.suptitle("SNU21 spatial-block holdouts. Blue: baselines (5 folds, mean +- sd); red hatched: SHERLOCK (fold 0, single seed); grey: shuffled-neighborhood placebo", fontsize=9)
plt.tight_layout(); plt.savefig(HERE / "figures/interim_effect_r_fraction_of_ceiling.png", dpi=150); print("DONE")
