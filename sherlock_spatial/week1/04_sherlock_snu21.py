"""Week 1, step 4 + baselines: SHERLOCK (combinatorial, version-1 pair labels) on SNU21 myeloid cells, one spatial-block holdout (rep 0, same folds as 4480 niche_transfer).
usage: python 04_sherlock_snu21.py [control_definition: lowfrac|avgcomp] [num_epochs] [holdout_rep]
Controls = 'NTC' cells under the chosen definition. Response = all 348 genes (spillover masks are stored in the input but NOT applied)."""
import os, sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, torch
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
import sherlock as slk
CTRL = sys.argv[1] if len(sys.argv) > 1 else "lowfrac"; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 300; REP = int(sys.argv[3]) if len(sys.argv) > 3 else 0
torch.set_num_threads(int(os.environ.get("NT", 12))); DEV = torch.device("cpu"); MIN_HELD = 30
OUT = HERE / f"results/sherlock_snu21/{CTRL}_rep{REP}"; OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
def log(*a): print("[%6.0fs]" % (time.time() - T0), *a, flush=True)

A = ad.read_h5ad(HERE / "work/spatial_input_myeloid.h5ad"); A = A[A.obs["section"] == "SNU21"].copy()
A.obs["pert_in"] = A.obs[f"pert_{CTRL}"].astype(str).values; A = A[A.obs["pert_in"] != "drop"].copy(); held = A.obs[f"holdout_block_rep{REP}"].values.astype(bool)
slk.configs.reset_config(); slk.pp.slk_prepare_data(A, pert_key="pert_in", ntc_label="NTC", inplace=True)
P = slk.configs.get_config("pert_key"); NTC = slk.configs.get_config("ntc_label"); lab = A.obs[P].astype(str).values; is_ntc = lab == NTC
log(f"SNU21 {A.n_obs} cells | held-out {held.sum()} ({held.mean():.3f}) | controls {is_ntc.sum()} (held-out {(is_ntc & held).sum()}) | labels {sorted(set(lab) - {NTC})}")
A.X = A.X.tocsr() if sp.issparse(A.X) else sp.csr_matrix(A.X)

Atr = A[~held].copy(); slk.pp.treat_effect(Atr, label_col=P, control_label=NTC, method="perturbseq", inplace=True, key="treat_effect")
parents = sorted({g for l in set(lab) - {NTC} for g in l.split("+")}); log("parent neighbor types:", parents)
out = slk.tl.run(Atr, model="vae", combinatorial=True, synergy=True, latent_dim=16, rank=min(6, len(parents) - 1), synergy_rank=4, l0_lambda=1e-1, n_epochs_l0_warmup=max(1, EPOCHS // 3),
                 num_epochs=EPOCHS, validate_every=10, patience=30, seed=0, device=DEV)
model = out["model"]; torch.save(model.state_dict(), HERE / f"work/sherlock_snu21_{CTRL}_rep{REP}.pt"); log("training done")

# ---------- SHERLOCK evaluation (all cells go through eval so perturbation indices match training)
slk.tl.eval(model, A, obsm_key="z", uns_key="results", device=DEV)
X = A.X.toarray().astype(np.float64); Xp = np.asarray(A.layers["x_pred"], dtype=np.float64)
def lcpm(M): return np.log2(1e4 * M / np.maximum(M.sum(1, keepdims=True), 1e-9) + 1)
def r2_pooled(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
def r2_gene(Y, Yh): v = ((Y - Y.mean(0)) ** 2).sum(0); return float(np.nanmean(np.where(v > 0, 1 - ((Y - Yh) ** 2).sum(0) / np.where(v > 0, v, 1), np.nan)))
Y = lcpm(X); Y_sh = lcpm(Xp)
rows = [dict(method="SHERLOCK reconstruction (encodes the cell's own expression; not a neighborhood prediction)", set="held-out", r2_counts=r2_pooled(X[held], Xp[held]), r2_log2cpm_pooled=r2_pooled(Y[held], Y_sh[held]), r2_log2cpm_per_gene=r2_gene(Y[held], Y_sh[held])),
        dict(method="SHERLOCK reconstruction (encodes the cell's own expression; not a neighborhood prediction)", set="train", r2_counts=r2_pooled(X[~held], Xp[~held]), r2_log2cpm_pooled=r2_pooled(Y[~held], Y_sh[~held]), r2_log2cpm_per_gene=r2_gene(Y[~held], Y_sh[~held]))]

genes = np.array(A.var_names); Ah = A[held].copy(); slk.pp.treat_effect(Ah, label_col=P, control_label=NTC, method="perturbseq", inplace=True, key="treat_effect_held")
obs_eff = Ah.uns["treat_effect_held"]; nheld = pd.Series(lab[held]).value_counts(); keep_labels = [l for l in obs_eff.obs_names if nheld.get(l, 0) >= MIN_HELD]
obs_df = pd.DataFrame(np.asarray(obs_eff.X), index=obs_eff.obs_names, columns=obs_eff.var_names).loc[keep_labels]
Aeval = A[~(held & is_ntc)].copy(); cf = model.predict_counterfactual_effects(Aeval, observed_effect=obs_eff, approximate=False, device=DEV)
pred_df = cf["predicted_df"].loc[[l for l in keep_labels if l in cf["predicted_df"].index]]
def eff_r(pred, obs): idx = [l for l in pred.index if l in obs.index]; return float(pearsonr(pred.loc[idx].values.ravel(), obs.loc[idx].values.ravel())[0]), len(idx)
r_sh, n_lab = eff_r(pred_df, obs_df); log(f"SHERLOCK average-neighborhood-vs-control Pearson r (held-out, {n_lab} labels with >= {MIN_HELD} held-out cells): {r_sh:.3f}")
# train-set version of the same metric
cf_tr = model.predict_counterfactual_effects(Aeval, observed_effect=Atr.uns["treat_effect"], approximate=False, device=DEV)
r_sh_tr = float(cf_tr["corr"]) if cf_tr.get("corr") is not None else float("nan")

# ---------- noise ceiling for the held-out effect matrix: split each label's (and the control's) held-out cells into two random halves, effect from each half, Pearson r between halves, Spearman-Brown
rng = np.random.default_rng(0); Yh = Y[held]; labh = lab[held]
def effects(Ym, lm, labels):
    c = Ym[lm == NTC].mean(0); return pd.DataFrame({l: Ym[lm == l].mean(0) - c for l in labels}).T
rs = []
for _ in range(20):
    half = rng.random(len(labh)) < 0.5; ea = effects(Yh[half], labh[half], keep_labels); eb = effects(Yh[~half], labh[~half], keep_labels)
    rs.append(pearsonr(ea.values.ravel(), eb.values.ravel())[0])
r_half = float(np.mean(rs)); ceil = 2 * r_half / (1 + r_half); log(f"noise ceiling of the held-out effect matrix: split-half r {r_half:.3f}, Spearman-Brown {ceil:.3f}")

# ---------- baselines on the same fold: predict log2 CPM from (a) subtype only, (b) neighbor fractions only, (c) subtype + fractions
Fn = A.obsm["neighbor_fractions"][:, [i for i, t in enumerate(A.uns["neighbor_types"]) if t not in ("myeloid", "microglia")]]
sub = pd.get_dummies(A.obs["celltype"].astype(str)).values.astype(float); tr = ~held
def predict_effects(Yhat):
    c = Yhat[held][labh == NTC].mean(0); return pd.DataFrame({l: Yhat[held][labh == l].mean(0) - c for l in keep_labels}).T
base = {}; pb = {}                                   # base: predicted log2 CPM; pb: predicted gene proportions (for the count-space R2 at the observed library size)
L = X.sum(1, keepdims=True); Pn = X / np.maximum(L, 1)
def counts_r2(Ph): return r2_pooled(X[held], L[held] * np.clip(Ph[held], 0, None))
subs = sorted(A.obs["celltype"].astype(str).unique())
base["cell-type (myeloid subtype) only"] = sub @ np.stack([Y[tr][sub[tr, j] == 1].mean(0) for j in range(len(subs))])
pb["cell-type (myeloid subtype) only"] = sub @ np.stack([Pn[tr][sub[tr, j] == 1].mean(0) for j in range(len(subs))])
for name, Z in (("linear on neighbor fractions", Fn), ("linear on subtype + neighbor fractions", np.c_[sub, Fn])):
    base[name] = Ridge(alpha=1.0).fit(Z[tr], Y[tr]).predict(Z); pb[name] = Ridge(alpha=1.0).fit(Z[tr], Pn[tr]).predict(Z)
base["global mean (no covariates)"] = np.tile(Y[tr].mean(0), (len(Y), 1)); pb["global mean (no covariates)"] = np.tile(Pn[tr].mean(0), (len(Pn), 1))
for name, Yhat in base.items():
    pe = predict_effects(Yhat); r = eff_r(pe, obs_df)[0] if pe.values.std() > 1e-12 else float("nan")
    rows.append(dict(method=name, set="held-out", r2_counts=counts_r2(pb[name]), r2_log2cpm_pooled=r2_pooled(Y[held], Yhat[held]), r2_log2cpm_per_gene=r2_gene(Y[held], Yhat[held]), effect_pearson_r=r, effect_r_fraction_of_ceiling=r / ceil if r == r else float("nan")))
rows.append(dict(method="SHERLOCK (version 1, pair labels)", set="held-out", effect_pearson_r=r_sh, effect_r_fraction_of_ceiling=r_sh / ceil))
res = pd.DataFrame(rows); res.to_csv(OUT / "metrics_table.csv", index=False)
summary = dict(control_definition=CTRL, holdout_rep=REP, epochs=EPOCHS, n_cells=int(A.n_obs), n_held=int(held.sum()), n_controls=int(is_ntc.sum()), n_labels_evaluated=n_lab, min_held_cells_per_label=MIN_HELD,
               sherlock_effect_r_heldout=r_sh, sherlock_effect_r_train=r_sh_tr, noise_ceiling_split_half_r=r_half, noise_ceiling_spearman_brown=ceil, sherlock_effect_r_fraction_of_ceiling=r_sh / ceil, runtime_s=time.time() - T0)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1); print(res.round(3).to_string(), flush=True); print(json.dumps(summary, indent=1), flush=True)
pd.concat({"predicted": pred_df, "observed": obs_df.loc[pred_df.index]}).to_csv(OUT / "sherlock_effects_predicted_observed_heldout.csv")
per_label = pd.DataFrame({l: dict(held_cells=int(nheld.get(l, 0)), r=float(pearsonr(pred_df.loc[l], obs_df.loc[l])[0])) for l in pred_df.index}).T; per_label.to_csv(OUT / "sherlock_per_label_r_heldout.csv"); print(per_label.round(3).to_string(), flush=True)
log("DONE")
