"""Items 2, 4 (own NCEM-linear), 5 (linear part) and 6 (linear part).
A. SNU21, five block folds, both control definitions: additive vs additive + all pairwise fraction products (non-additivity test), NCEM-linear (one ridge per myeloid subtype on the neighbor
   fractions), subtype-only, and every model again with the top-10 spillover genes removed from the response.
B. Leave-one-patient-out over the four patients (all sections), lowfrac controls: held-out r as a fraction of the within-patient ceiling, and sign agreement of predicted vs observed effects
   across held-out patients (a (label, gene) effect 'survives' if the sign agrees in >= 3 of the 4 patients; by chance about 31%)."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
HERE = Path(__file__).resolve().parent.parent; OUT = HERE / "results/linear_suite"; OUT.mkdir(parents=True, exist_ok=True)
MIN_HELD = 30; NT = ("myeloid", "microglia"); ALPHAS = (1.0, 0.1, 0.01)

A_all = ad.read_h5ad(HERE / "work/spatial_input_myeloid.h5ad"); types = list(A_all.uns["neighbor_types"]); nm = [i for i, t in enumerate(types) if t not in NT]
top10 = set(np.concatenate([np.asarray(v) for v in A_all.uns["spillover_top10"].values()])); genes = np.array(A_all.var_names); keepg = ~np.isin(genes, list(top10))
print("top-10 spillover union:", len(top10), "genes removed; kept", int(keepg.sum()), flush=True)
def lcpm(M): return np.log2(1e4 * M / np.maximum(M.sum(1, keepdims=True), 1e-9) + 1)
def effects(Ym, lm, labels): c = Ym[lm == "NTC"].mean(0); return pd.DataFrame({l: Ym[lm == l].mean(0) - c for l in labels}).T
def flat_r(a, b): idx = [l for l in a.index if l in b.index]; return float(pearsonr(a.loc[idx].values.ravel(), b.loc[idx].values.ravel())[0])
def ceiling(Yh, labh, labels, rng, n=20):
    rs = []
    for _ in range(n): half = rng.random(len(labh)) < 0.5; rs.append(flat_r(effects(Yh[half], labh[half], labels), effects(Yh[~half], labh[~half], labels)))
    r = float(np.mean(rs)); return 2 * r / (1 + r)
def products(F): n = F.shape[1]; return np.stack([F[:, i] * F[:, j] for i in range(n) for j in range(i + 1, n)], 1)
def r2_pooled(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

def fit_predict(name, tr, F, sub, subs_arr, Y, alpha):
    """returns predictions of Y for all cells (fit on rows tr)"""
    if name == "subtype only": mu = {s: Y[tr & (subs_arr == s)].mean(0) for s in np.unique(subs_arr[tr])}; dflt = Y[tr].mean(0); return np.stack([mu.get(s, dflt) for s in subs_arr])
    if name == "additive: fractions": return Ridge(alpha=alpha).fit(F[tr], Y[tr]).predict(F)
    if name == "additive: subtype + fractions": X = np.c_[sub, F]; return Ridge(alpha=alpha).fit(X[tr], Y[tr]).predict(X)
    if name == "interactions: fractions + products": X = np.c_[F, products(F)]; return Ridge(alpha=alpha).fit(X[tr], Y[tr]).predict(X)
    if name == "interactions: subtype + fractions + products": X = np.c_[sub, F, products(F)]; return Ridge(alpha=alpha).fit(X[tr], Y[tr]).predict(X)
    if name == "NCEM-linear (ridge per subtype on fractions)":
        glob = Ridge(alpha=alpha).fit(F[tr], Y[tr]); P = glob.predict(F)
        for s in np.unique(subs_arr[tr]):
            m = tr & (subs_arr == s)
            if m.sum() >= 100: mm = subs_arr == s; P[mm] = Ridge(alpha=alpha).fit(F[m], Y[m]).predict(F[mm])
        return P
    raise ValueError(name)
MODELS = ["subtype only", "additive: fractions", "additive: subtype + fractions", "interactions: fractions + products", "interactions: subtype + fractions + products", "NCEM-linear (ridge per subtype on fractions)"]

# ======================= A. SNU21, five folds
S0 = A_all[A_all.obs["section"] == "SNU21"].copy(); rows = []; coefrows = []
for CTRL in ("lowfrac", "avgcomp"):
    A = S0[S0.obs[f"pert_{CTRL}"] != "drop"].copy(); lab = A.obs[f"pert_{CTRL}"].astype(str).values; X = A.X.toarray().astype(np.float64); Yfull = lcpm(X); F = A.obsm["neighbor_fractions"][:, nm]
    subs_arr = A.obs["celltype"].astype(str).values; sub = pd.get_dummies(subs_arr).values.astype(float)
    for mask_name, gsel in (("none", np.ones(len(genes), bool)), ("top10", keepg)):
        Y = Yfull[:, gsel]
        for rep in range(5):
            held = A.obs[f"holdout_block_rep{rep}"].values.astype(bool); tr = ~held; labh = lab[held]; nh = pd.Series(labh).value_counts(); keep = [l for l in nh.index if l != "NTC" and nh[l] >= MIN_HELD]
            obs_eff = effects(Y[held], labh, keep); ceil = ceiling(Y[held], labh, keep, np.random.default_rng(rep))
            for name in MODELS:
                for alpha in (ALPHAS if "interactions" in name or name in ("additive: fractions", "additive: subtype + fractions") else (1.0,)):
                    if mask_name == "top10" and alpha != 1.0: continue
                    P = fit_predict(name, tr, F, sub, subs_arr, Y, alpha); c = P[held][labh == "NTC"].mean(0); pe = pd.DataFrame({l: P[held][labh == l].mean(0) - c for l in keep}).T
                    r = flat_r(pe, obs_eff) if pe.values.std() > 1e-12 else float("nan")
                    rows.append(dict(control=CTRL, mask=mask_name, fold=rep, model=name, alpha=alpha, effect_r=r, ceiling=ceil, frac_ceiling=r / ceil, r2_log2cpm=r2_pooled(Y[held], P[held])))
            if mask_name == "none":                                              # coefficient magnitudes of the interaction model (alpha = 1) on the training cells
                Xi = np.c_[F, products(F)]; m = Ridge(alpha=1.0).fit(Xi[tr], Y[tr]); sd = Xi[tr].std(0); std_coef = np.abs(m.coef_) * sd[None, :]
                coefrows.append(dict(control=CTRL, fold=rep, mean_abs_std_coef_main=float(std_coef[:, :9].mean()), mean_abs_std_coef_products=float(std_coef[:, 9:].mean()),
                                     max_over_genes_mean_product=float(std_coef[:, 9:].mean(0).max()), n_main=9, n_products=36))
        print("done", CTRL, mask_name, flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "folds_metrics_long.csv", index=False); pd.DataFrame(coefrows).to_csv(OUT / "interaction_coef_magnitude.csv", index=False)
summ = R.groupby(["control", "mask", "model", "alpha"]).agg(r_mean=("effect_r", "mean"), r_sd=("effect_r", "std"), frac_mean=("frac_ceiling", "mean"), frac_sd=("frac_ceiling", "std")).reset_index(); summ.to_csv(OUT / "folds_summary.csv", index=False)
# non-additivity: paired gain of interactions over the additive model with the same covariates (per fold), mean +- sd
gains = []
for ctrl in ("lowfrac", "avgcomp"):
    for alpha in ALPHAS:
        for add, inter in (("additive: fractions", "interactions: fractions + products"), ("additive: subtype + fractions", "interactions: subtype + fractions + products")):
            a = R[(R.control == ctrl) & (R["mask"] == "none") & (R.model == add) & (R.alpha == alpha)].sort_values("fold"); b = R[(R.control == ctrl) & (R["mask"] == "none") & (R.model == inter) & (R.alpha == alpha)].sort_values("fold")
            d = b["effect_r"].values - a["effect_r"].values; df = b["frac_ceiling"].values - a["frac_ceiling"].values
            gains.append(dict(control=ctrl, alpha=alpha, additive_model=add, gain_r_mean=d.mean(), gain_r_sd=d.std(ddof=1), gain_frac_ceiling_mean=df.mean(), gain_frac_ceiling_sd=df.std(ddof=1), folds_with_gain=int((d > 0).sum()),
                              baseline_r_sd_across_folds=float(a["effect_r"].std(ddof=1)), gain_over_baseline_sd=float(d.mean() / a["effect_r"].std(ddof=1))))
G = pd.DataFrame(gains); G.to_csv(OUT / "nonadditivity_gain.csv", index=False)
pd.set_option("display.width", 250); print(summ[(summ["mask"] == "none") & (summ.alpha == 1.0)].round(3).to_string(index=False)); print(G.round(3).to_string(index=False)); print(pd.DataFrame(coefrows).groupby("control").mean(numeric_only=True).round(4).to_string())
print(summ[(summ.control == "lowfrac")].pivot_table(index="model", columns="mask", values="r_mean").round(3).to_string(), flush=True)

# ======================= B. leave-one-patient-out (lowfrac controls, all sections)
B = A_all[A_all.obs["pert_lowfrac"] != "drop"].copy(); labB = B.obs["pert_lowfrac"].astype(str).values; patB = B.obs["patient"].astype(str).values; XB = B.X.toarray().astype(np.float64)
YB = lcpm(XB); FB = B.obsm["neighbor_fractions"][:, nm]; subB_arr = B.obs["celltype"].astype(str).values; subB = pd.get_dummies(subB_arr).values.astype(float)
patients = sorted(set(patB)); lopo_rows = []; agree = {}; obs_store = {}
for mask_name, gsel in (("none", np.ones(len(genes), bool)), ("top10", keepg)):
    Y = YB[:, gsel]
    for P_out in patients:
        test = patB == P_out; tr = ~test; labh = labB[test]; nh = pd.Series(labh).value_counts(); keep = [l for l in nh.index if l != "NTC" and nh[l] >= MIN_HELD]
        obs_eff = effects(Y[test], labh, keep); ceil = ceiling(Y[test], labh, keep, np.random.default_rng(7))
        for name in ("subtype only", "additive: fractions", "additive: subtype + fractions", "NCEM-linear (ridge per subtype on fractions)"):
            P = fit_predict(name, tr, FB, subB, subB_arr, Y, 1.0); c = P[test][labh == "NTC"].mean(0); pe = pd.DataFrame({l: P[test][labh == l].mean(0) - c for l in keep}).T
            r = flat_r(pe, obs_eff) if pe.values.std() > 1e-12 else float("nan")
            lopo_rows.append(dict(mask=mask_name, held_out_patient=P_out, model=name, n_labels=len(keep), effect_r=r, ceiling=ceil, frac_ceiling=r / ceil))
            if mask_name == "none":
                for l in keep:
                    sg = (np.sign(pe.loc[l].values) == np.sign(obs_eff.loc[l].values)).astype(int); agree.setdefault(name, {}).setdefault(l, []).append((P_out, sg, obs_eff.loc[l].values))
L = pd.DataFrame(lopo_rows); L.to_csv(OUT / "lopo_metrics.csv", index=False)
Ls = L.groupby(["mask", "model"]).agg(r_mean=("effect_r", "mean"), r_sd=("effect_r", "std"), frac_mean=("frac_ceiling", "mean"), frac_sd=("frac_ceiling", "std")).reset_index(); Ls.to_csv(OUT / "lopo_summary.csv", index=False); print(L.round(3).to_string(index=False)); print(Ls.round(3).to_string(index=False), flush=True)
sg_rows = []
for name, per_label in agree.items():
    tot = surv = big_tot = big_surv = 0
    for l, lst in per_label.items():
        if len(lst) < 3: continue
        S = np.stack([x[1] for x in lst]); O = np.stack([np.abs(x[2]) for x in lst]).mean(0); ok = S.sum(0) >= 3; big = O >= np.quantile(O, .75)
        tot += len(ok); surv += int(ok.sum()); big_tot += int(big.sum()); big_surv += int((ok & big).sum())
    sg_rows.append(dict(model=name, n_label_gene_cells=tot, frac_sign_agree_ge3_of_4=surv / tot, n_big_effects=big_tot, frac_big_effects_sign_agree_ge3_of_4=big_surv / big_tot, chance_ge3_of_4=5 / 16))
pd.DataFrame(sg_rows).to_csv(OUT / "lopo_sign_agreement.csv", index=False); print(pd.DataFrame(sg_rows).round(3).to_string(index=False)); print("DONE", flush=True)
