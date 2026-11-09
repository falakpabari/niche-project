"""Aggregate the next-steps runs into tables: item 1 (SHERLOCK retune, 5 folds x 3 seeds), item 3 (set-composition SHERLOCK), item 5 (spillover mask), item 6 (leave-one-patient-out sign agreement for SHERLOCK).
Per-fold value = mean over seeds; the table reports mean +- sd over the five folds (the fold-to-fold sd, comparable to the baselines) and, separately, the sd over seeds of the 5-fold mean."""
import json, glob, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
HERE = Path(__file__).resolve().parent.parent; OUT = HERE / "results/next_steps"; OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250)
rows = []
for f in glob.glob(str(HERE / "results/sherlock_variants/*/summary.json")):
    s = json.load(open(f)); s["dir"] = Path(f).parent.name; rows.append(s)
D = pd.DataFrame(rows); D = D[~D["dir"].str.contains("lopo")].copy()                                      # leave-one-patient-out runs are handled in item 6
for c, d in (("seed", 0), ("mask", ""), ("test_r_label_level", np.nan), ("train_r_label_level", np.nan)):
    if c not in D: D[c] = d
D["mask"] = D["mask"].fillna(""); D["seed"] = D["seed"].fillna(0).astype(int); D["gap"] = D["train_r"] - D["test_r"]; D["frac"] = D["test_r"] / D["ceiling_sb"]
D.to_csv(OUT / "all_sherlock_runs.csv", index=False)
bl = pd.read_csv(HERE / "results/baselines_folds/metrics_long.csv"); bl = bl[(bl.control == "lowfrac") & (~bl.placebo)]
lin = bl.pivot(index="fold", columns="method", values="effect_r")

def per_fold(variant, control="lowfrac", mask=""):
    d = D[(D.variant == variant) & (D.control == control) & (D["mask"] == mask) & D["fold"].notna()]
    return d.groupby("fold").agg(test_r=("test_r", "mean"), train_r=("train_r", "mean"), val_r=("val_r_best", "mean"), gap=("gap", "mean"), frac=("frac", "mean"), n_seeds=("seed", "nunique"), n_runs=("seed", "size"))
res = {}
for v in ("retune", "retune_set", "retune_dose", "v1"):
    pf = per_fold(v)
    if len(pf): res[v] = pf
tab = []
for v, pf in res.items():
    d = D[(D.variant == v) & (D.control == "lowfrac") & (D["mask"] == "")]
    by_seed = d.groupby("seed")["test_r"].mean()
    tab.append(dict(variant=v, n_folds=len(pf), n_runs=int(pf.n_runs.sum()), test_r=f"{pf.test_r.mean():.3f} +- {pf.test_r.std():.3f}", frac_of_ceiling=f"{pf.frac.mean():.2f} +- {pf.frac.std():.2f}", train_r=f"{pf.train_r.mean():.3f}", val_r=f"{pf.val_r.mean():.3f}" if pf.val_r.notna().any() else "-",
                    train_minus_test=f"{pf.gap.mean():.3f} +- {pf.gap.std():.3f}", sd_over_seeds_of_5fold_mean=f"{by_seed.std():.3f}" if len(by_seed) > 1 else "-"))
T1 = pd.DataFrame(tab); T1.to_csv(OUT / "table_sherlock_5fold_3seed.csv", index=False); print(T1.to_string(index=False))
# paired per-fold comparison with the linear models and between SHERLOCK variants
cmp = []
for v, pf in res.items():
    for lname in ("linear on neighbor fractions", "linear on subtype + neighbor fractions", "cell-type (myeloid subtype) only"):
        diff = pf.test_r - lin.loc[pf.index, lname]; cmp.append(dict(sherlock=v, vs=lname, mean_diff=diff.mean(), sd_diff=diff.std(), folds_sherlock_higher=int((diff > 0).sum()), n_folds=len(diff)))
if "retune" in res and "retune_set" in res:
    idx = res["retune"].index.intersection(res["retune_set"].index); diff = res["retune_set"].loc[idx, "test_r"] - res["retune"].loc[idx, "test_r"]; gdiff = res["retune_set"].loc[idx, "gap"] - res["retune"].loc[idx, "gap"]
    cmp.append(dict(sherlock="retune_set", vs="retune (pair labels)", mean_diff=diff.mean(), sd_diff=diff.std(), folds_sherlock_higher=int((diff > 0).sum()), n_folds=len(diff)))
    cmp.append(dict(sherlock="retune_set", vs="retune: train-minus-test gap", mean_diff=gdiff.mean(), sd_diff=gdiff.std(), folds_sherlock_higher=int((gdiff > 0).sum()), n_folds=len(gdiff)))
C = pd.DataFrame(cmp); C.to_csv(OUT / "table_paired_comparisons.csv", index=False); print(C.round(3).to_string(index=False))
# per fold detail
for v, pf in res.items(): pf.round(3).to_csv(OUT / f"per_fold_{v}.csv"); print(v); print(pf.round(3).to_string())

# ---------- item 5: spillover mask (top-10) on SHERLOCK
mk = D[(D["mask"] == "top10") & D["fold"].notna() & (D.control == "lowfrac")]
if len(mk):
    out = []
    for v in mk.variant.unique():
        a = mk[mk.variant == v].groupby("fold").agg(masked_r=("test_r", "mean"), masked_frac=("frac", "mean")); b = per_fold(v).loc[a.index]
        out.append(dict(variant=v, n_folds=len(a), unmasked_r=f"{b.test_r.mean():.3f}", masked_r=f"{a.masked_r.mean():.3f} +- {a.masked_r.std():.3f}", unmasked_frac=f"{b.frac.mean():.2f}", masked_frac=f"{a.masked_frac.mean():.2f} +- {a.masked_frac.std():.2f}",
                        mean_change_r=f"{(a.masked_r - b.test_r).mean():+.3f}"))
    pd.DataFrame(out).to_csv(OUT / "table_sherlock_masked.csv", index=False); print(pd.DataFrame(out).to_string(index=False))

# ---------- item 6: leave-one-patient-out for SHERLOCK
paths = sorted(glob.glob(str(HERE / "results/sherlock_variants/*_lopo*/summary.json")))
if paths:
    rows = []
    for f in paths:
        s = json.load(open(f)); name = Path(f).parent.name; m = re.search(r"_lopo(\w+?)(_s\d+)?$", name); s["patient"] = m.group(1); s["dir"] = name; rows.append(s)
    L = pd.DataFrame(rows); L["frac"] = L["test_r"] / L["ceiling_sb"]; L.to_csv(OUT / "lopo_sherlock_runs.csv", index=False); print(L[["variant", "patient", "test_r", "ceiling_sb", "frac", "train_r", "val_r_best", "best_val_epoch"]].round(3).to_string(index=False))
    agree = {}
    for dname in L["dir"]:
        p, o = HERE / f"results/sherlock_variants/{dname}/predicted_effects_test.csv", HERE / f"results/sherlock_variants/{dname}/observed_effects_test.csv"
        if not (p.exists() and o.exists()): continue
        pe, oe = pd.read_csv(p, index_col=0), pd.read_csv(o, index_col=0); var = L.loc[L.dir == dname, "variant"].iloc[0]; pat = L.loc[L.dir == dname, "patient"].iloc[0]
        for l in pe.index.intersection(oe.index): agree.setdefault(var, {}).setdefault(l, []).append(((np.sign(pe.loc[l].values) == np.sign(oe.loc[l].values)).astype(int), np.abs(oe.loc[l].values), pat))
    sg = []
    for var, per in agree.items():
        tot = surv = bt = bs = 0
        for l, lst in per.items():
            if len(lst) < 3: continue
            S = np.stack([x[0] for x in lst]); O = np.stack([x[1] for x in lst]).mean(0); ok = S.sum(0) >= 3; big = O >= np.quantile(O, .75); tot += len(ok); surv += int(ok.sum()); bt += int(big.sum()); bs += int((ok & big).sum())
        sg.append(dict(variant=var, n_label_gene_cells=tot, frac_sign_agree_ge3_of_4=surv / max(tot, 1), n_big=bt, frac_big_sign_agree_ge3_of_4=bs / max(bt, 1), chance=5 / 16))
    pd.DataFrame(sg).to_csv(OUT / "lopo_sherlock_sign_agreement.csv", index=False); print(pd.DataFrame(sg).round(3).to_string(index=False))
print("DONE")
