"""Interim report items 2 (SHERLOCK placebo), 3 (retune) and 4 (both control definitions) on SNU21.
usage: python 07_sherlock_variants.py <variant> <control: lowfrac|avgcomp> <fold 0-4>
variants (v1 = the week-1 settings: 300 fixed epochs, l0 0.1, no validation split):
  v1_placebo            v1 settings, training labels permuted among training cells
  retune                validation block + best-validation-epoch selection, stronger regularization (l0 0.5, l1/l2/synergy_l2 1e-2, KL weight 2), pair labels
  retune_dose           retune + per-cell dose: c_a, c_b of the two parent types = clip(neighbor fraction / mean fraction of that type among cells carrying it, 0, 2)
  retune_placebo        retune, training (label) permuted
  retune_dose_placebo   retune_dose, training (label, dose) permuted together
Everything is scored on the same held-out block (holdout_block_rep<fold>) and labels as the baselines in 06 (average-neighborhood-vs-control Pearson r, fraction of split-half ceiling)."""
import os, sys, json, time, copy, inspect, textwrap
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, torch, pyro
from scipy.stats import pearsonr
import sherlock as slk
import sherlock.tools._single as S
from sherlock.tools._models import VAE
from sherlock.tools._trainers import VAETrainer
from sherlock.tools._datasets import PerturbMatchingDataset, _PerturbCollateFn
from sherlock._configs import get_config
from spatialkit.holdout import holdout_block

VARIANT, CTRL, FOLD = sys.argv[1], sys.argv[2], int(sys.argv[3]); SEED = int(os.environ.get("SEED", 0)); MASK = os.environ.get("MASK", ""); LOPO = os.environ.get("LOPO", ""); N_CAP = int(os.environ.get("N_CAP", 40000))   # LOPO=<patient>: leave that patient out (all sections), training cells capped at N_CAP   # MASK: "" | top10 | all285 (genes removed from the response)
PLACEBO = VARIANT.endswith("placebo"); BASE = VARIANT.replace("_placebo", "")
RETUNE = BASE in ("retune", "retune_dose", "retune_set"); DOSE = BASE == "retune_dose"; SET = BASE == "retune_set"; assert BASE in ("v1", "retune", "retune_dose", "retune_set")
torch.set_num_threads(int(os.environ.get("NT", 24))); DEV = torch.device("cpu"); EPOCHS = int(os.environ.get("EPOCHS", 300)); VAL_EVERY = 10; MIN_HELD = 30; MIN_VAL = 20; BETA = 2.0 if RETUNE else 1.0
OUT = HERE / (f"results/sherlock_variants/{VARIANT}_{CTRL}_" + (f"lopo{LOPO}" if LOPO else f"rep{FOLD}") + (f"_s{SEED}" if SEED else "") + (f"_mask{MASK}" if MASK else "")); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
def log(*a): print("[%6.0fs]" % (time.time() - T0), *a, flush=True)

# ---------- optional dose channel (side channel from collate to the model; the label tensor is untouched)
class DoseState: dose = None; used = 0; fallback = 0
class DoseVAE(VAE):
    def _parent_scales_from_rho(self, rho_a, rho_b):
        d = DoseState.dose
        if self.training and d is not None and d.shape[0] == rho_a.shape[0]:
            DoseState.used += 1; return d[:, 0:1].to(rho_a), d[:, 1:2].to(rho_a)
        DoseState.fallback += 1
        ones = rho_a.new_ones((*rho_a.shape[:-1], 1)); return ones, ones          # evaluation: the label's typical dose (c = 1, additive default)
class DoseCollate(_PerturbCollateFn):
    def __call__(self, batch):
        DoseState.dose = torch.from_numpy(np.stack([np.asarray(b[0])[-2:] for b in batch]).astype(np.float32))
        return super().__call__([(np.asarray(b[0])[:-2], b[1], b[2]) for b in batch])
class DoseDataset(PerturbMatchingDataset):
    def __init__(self, anndata, seed=None, combinatorial=False):
        super().__init__(anndata, seed=seed, combinatorial=combinatorial)
        m = (anndata.obs[get_config("pert_key")] != get_config("ntc_label")).values; self.dose = np.asarray(anndata.obsm["dose_ab"], dtype=np.float32)[m]
    def __getitem__(self, idx):
        x, p, c = super().__getitem__(idx); return np.concatenate([np.asarray(x, dtype=np.float32).ravel(), self.dose[idx]]), p, c
    def get_collate_fn(self): return DoseCollate(self.X_ntc)

# ---------- set-composition model: every present neighbor type enters with its own dose, a pairwise interaction over all present pairs, no triples.
# The shift block of VAE.model() is patched at the source level (the installed library is not modified); the guide does not use the shift.
class SetState: C = None; used = 0
def _build_set_model():
    src = textwrap.dedent(inspect.getsource(VAE.model))
    block = (
        "    if SetState.C is not None and self.training and SetState.C.shape[0] == n:\n"
        "        Cm = SetState.C.to(device); Kp = Cm.shape[1]\n"
        "        lin_shift_p = Cm @ (A * W)\n"
        "        if self.synergy:\n"
        "            I_, J_ = torch.triu_indices(Kp, Kp, 1, device=device)\n"
        "            S_pairs = self._synergy_shift_from_rho(rho_single[I_], rho_single[J_])\n"
        "            pres = (Cm > 0).to(Cm.dtype)\n"
        "            syn_shift_p = (pres[:, I_] * pres[:, J_]) @ S_pairs\n"
        "            lin_shift_p = lin_shift_p + syn_shift_p\n"
        "            if self.synergy_l2_lambda > 0.0:\n"
        "                pyro.factor('synergy_l2', -self.synergy_l2_lambda * syn_shift_p.pow(2).sum())\n"
        "            pyro.deterministic('syn_shift', syn_shift_p)\n"
        "        SetState.used += 1\n"
        "    elif p.ndim > 1:  # combinatorial")
    key = "    if p.ndim > 1:  # combinatorial"; assert key in src
    src = src.replace(key, block, 1).replace("self.__decode", "self._VAE__decode").replace("self.__poe", "self._VAE__poe")
    ns = dict(vars(sys.modules[VAE.__module__])); ns["SetState"] = SetState; exec(compile(src, "<setvae>", "exec"), ns); return ns["model"]
class SetVAE(VAE):
    def _parent_scales_from_rho(self, rho_a, rho_b):
        ones = rho_a.new_ones((*rho_a.shape[:-1], 1)); return ones, ones
if SET: SetVAE.model = _build_set_model()
class SetCollate(_PerturbCollateFn):
    def __init__(self, X_ntc, K): super().__init__(X_ntc); self.K = K
    def __call__(self, batch):
        SetState.C = torch.from_numpy(np.stack([np.asarray(b[0])[-self.K:] for b in batch]).astype(np.float32))
        return super().__call__([(np.asarray(b[0])[:-self.K], b[1], b[2]) for b in batch])
class SetDataset(PerturbMatchingDataset):
    def __init__(self, anndata, seed=None, combinatorial=False):
        super().__init__(anndata, seed=seed, combinatorial=combinatorial)
        m = (anndata.obs[get_config("pert_key")] != get_config("ntc_label")).values; self.setC = np.asarray(anndata.obsm["set_c"], dtype=np.float32)[m]; self.K = self.setC.shape[1]
    def __getitem__(self, idx):
        x, p, c = super().__getitem__(idx); return np.concatenate([np.asarray(x, dtype=np.float32).ravel(), self.setC[idx]]), p, c
    def get_collate_fn(self): return SetCollate(self.X_ntc, self.K)

# ---------- trainer wrapper: snapshot the best validation epoch; KL weight scale
BEST = dict(r=-np.inf, epoch=None, vae=None, ps=None); HIST = []
class TrainerBest(VAETrainer):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); orig = self.vae.predict_counterfactual_effects; calls = {"n": 0}
        def wrapped(*aa, **kk):
            out = orig(*aa, **kk); calls["n"] += 1; r = out.get("corr"); ep = calls["n"] * VAL_EVERY; r = float(r) if r is not None else float("nan"); HIST.append((ep, r))
            if r == r and r > BEST["r"]:
                snap = copy.deepcopy(self.vae); snap.__dict__.pop("predict_counterfactual_effects", None)      # the copy must not call the wrapper (it would evaluate the original model)
                BEST.update(r=r, epoch=ep, vae=snap, ps=copy.deepcopy(pyro.get_param_store().get_state()))
            return out
        self.vae.predict_counterfactual_effects = wrapped
    def _kl_weight(self, epoch): return BETA * min(1.0, epoch / self.n_epochs_kl_warmup)
import inspect
TrainerBest.__init__.__signature__ = inspect.signature(VAETrainer.__init__)          # run() reads the trainer signature to route keyword arguments
S.VAETrainer = TrainerBest
if DOSE: S.VAE = DoseVAE; S.PerturbMatchingDataset = DoseDataset
if SET: S.VAE = SetVAE; S.PerturbMatchingDataset = SetDataset

# ---------- data
A = ad.read_h5ad(HERE / "work/spatial_input_myeloid.h5ad")
if not LOPO: A = A[A.obs["section"] == "SNU21"].copy()
A.obs["pert_in"] = A.obs[f"pert_{CTRL}"].astype(str).values; A = A[A.obs["pert_in"] != "drop"].copy()
if MASK:                                                                       # spillover mask: neighbor-type marker genes (top-10 union) or all 285 non-myeloid-state genes leave the response
    drop = set(np.concatenate([np.asarray(v) for v in A.uns["spillover_top10"].values()])) if MASK == "top10" else set(A.var_names[A.var["spill_285"].values])
    A = A[:, ~A.var_names.isin(drop)].copy(); print("mask", MASK, "removed", len(drop), "genes; kept", A.n_vars, flush=True)
types = list(A.uns["neighbor_types"]); Fall = A.obsm["neighbor_fractions"]
slk.configs.reset_config(); slk.pp.slk_prepare_data(A, pert_key="pert_in", ntc_label="NTC", inplace=True)
P = get_config("pert_key"); NTC = get_config("ntc_label"); lab = A.obs[P].astype(str).values
test = (A.obs["patient"].astype(str).values == LOPO) if LOPO else A.obs[f"holdout_block_rep{FOLD}"].values.astype(bool); xy = A.obsm["spatial"]; secs = A.obs["section"].astype(str).values
val = np.zeros(len(A), bool)
if RETUNE:
    tr_idx = np.where(~test)[0]
    if LOPO:                                                                   # validation block per training section (15% of that section's training cells)
        for sct in np.unique(secs[tr_idx]):
            ii = tr_idx[secs[tr_idx] == sct]; v = holdout_block(xy[ii], 100 + FOLD, grid=5, fraction=0.15, seed=0); val[ii[v]] = True
    else:
      for k in range(20):                                                       # a validation block from the training region (15% of training cells), with enough controls
        v = holdout_block(xy[tr_idx], 100 + FOLD + k, grid=5, fraction=0.15, seed=0); cand = np.zeros(len(A), bool); cand[tr_idx[v]] = True
        if (lab[cand] == NTC).sum() >= 100: val = cand; break
fit = ~test & ~val
if LOPO and fit.sum() > N_CAP:                                                  # cap the training set (random, fixed seed) to keep each fold near 7 minutes
    keep_i = np.random.default_rng(5).choice(np.where(fit)[0], N_CAP, replace=False); fit = np.zeros(len(A), bool); fit[keep_i] = True
log(f"{VARIANT} {CTRL} fold {FOLD}: cells {len(A)} | fit {fit.sum()} | val {val.sum()} | test {test.sum()} | controls fit {(lab[fit] == NTC).sum()} val {(lab[val] == NTC).sum()} test {(lab[test] == NTC).sum()}")

# per-cell dose for pair-labelled cells: c_k = clip(f_k / mean f_k over fit cells carrying type k, 0, 2)
def tok(l): return l.split("+") if l not in (NTC, "none") else []
fbar = {}
for k, t in enumerate(types):
    m = fit & np.array([t in tok(l) for l in lab]); fbar[t] = Fall[m, k].mean() if m.any() else 1.0
dose = np.zeros((len(A), 2), np.float32)
for i, l in enumerate(lab):
    tk = tok(l)
    if len(tk) == 2: dose[i] = [np.clip(Fall[i, types.index(tk[0])] / max(fbar[tk[0]], 1e-6), 0, 2), np.clip(Fall[i, types.index(tk[1])] / max(fbar[tk[1]], 1e-6), 0, 2)]
A.obsm["dose_ab"] = dose
parents_all = sorted({g for l in set(lab) - {NTC} for g in l.split("+")})                       # model parent order = sorted parent names (same as the dataset)
THR_PRES = 0.10; set_c = np.zeros((len(A), len(parents_all)), np.float32)
for k, t in enumerate(parents_all):
    f = Fall[:, types.index(t)]; present = f >= THR_PRES; mk = fit & present; fb = f[mk].mean() if mk.any() else 1.0; set_c[:, k] = np.where(present, np.clip(f / max(fb, 1e-6), 0, 2), 0.0)
A.obsm["set_c"] = set_c

Atr = A[fit].copy()
if PLACEBO:                                                                   # neighborhoods (label and dose together) permuted among the fit cells, within patient (SNU21 only)
    perm = np.random.default_rng(2000 + FOLD + 100 * SEED).permutation(Atr.n_obs); Atr.obs[P] = Atr.obs[P].values[perm]; Atr.obsm["dose_ab"] = np.asarray(Atr.obsm["dose_ab"])[perm]; Atr.obsm["set_c"] = np.asarray(Atr.obsm["set_c"])[perm]
Atr.X = Atr.X.tocsr() if sp.issparse(Atr.X) else sp.csr_matrix(Atr.X)
slk.pp.treat_effect(Atr, label_col=P, control_label=NTC, method="perturbseq", inplace=True, key="treat_effect")
tkey = "treat_effect"
if RETUNE:
    Aval = A[val].copy(); Aval.X = Aval.X.tocsr() if sp.issparse(Aval.X) else sp.csr_matrix(Aval.X)
    slk.pp.treat_effect(Aval, label_col=P, control_label=NTC, method="perturbseq", inplace=True, key="te"); te = Aval.uns["te"]; nv = pd.Series(Aval.obs[P].values).value_counts()
    keepv = [l for l in te.obs_names if nv.get(l, 0) >= MIN_VAL]; Atr.uns["treat_effect_val"] = te[keepv].copy(); tkey = "treat_effect_val"; log("validation labels:", len(keepv))
parents = sorted({g for l in set(Atr.obs[P]) - {NTC} for g in l.split("+")})

# ---------- train
kw = dict(model="vae", combinatorial=True, synergy=True, latent_dim=16, rank=min(6, len(parents) - 1), synergy_rank=4, n_epochs_l0_warmup=EPOCHS // 3, num_epochs=EPOCHS, validate_every=VAL_EVERY,
          seed=SEED, device=DEV, treat_effect_key=tkey)
if RETUNE: kw.update(l0_lambda=0.5, l1_lambda=1e-2, l2_lambda=1e-2, synergy_l2_lambda=1e-2, patience=10 ** 6)
else: kw.update(l0_lambda=0.1, patience=30)
out = slk.tl.run(Atr, **kw); model = out["model"]
if RETUNE:
    pyro.get_param_store().set_state(BEST["ps"]); model = BEST["vae"]; log(f"best validation epoch {BEST['epoch']} (val r {BEST['r']:.3f})")
model.__dict__.pop("predict_counterfactual_effects", None); model = model.to(DEV); model.eval(); log("training done")


def set_effect_matrix(model, Aref, cells_X, cells_C, cells_lab, labels, n_per_label=200, seed=0):
    """Per-cell counterfactual effects for sets: for each sampled cell, shift = sum_k c_k * parent shift_k + sum over present pairs of s(rho_i, rho_j) (no triples), applied to the
    abducted control backgrounds (K-means centroids as in the library's approximate mode); a label's effect is the mean over its sampled cells."""
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed); sh = model._get_all_pert_shifts(DEV); Sp = sh[1:, 0, :]; Rp = sh[1:, 2, :]; Kp = Sp.shape[0]; I_, J_ = torch.triu_indices(Kp, Kp, 1)
    SYN = model._synergy_shift_from_rho(Rp[I_], Rp[J_]); ntc = (Aref.obs[P].values == NTC); Xn = Aref.X[ntc]; Xn = Xn.toarray() if sp.issparse(Xn) else np.asarray(Xn)
    xt = torch.tensor(Xn, dtype=torch.float32); u = model._abduct_ntc(xt); lib_med = float(xt.sum(-1).median()); km = KMeans(n_clusters=min(25, u.shape[0]), n_init=10, random_state=0).fit(u.numpy())
    cent = torch.tensor(km.cluster_centers_, dtype=u.dtype); w = (np.bincount(km.labels_, minlength=len(cent)) / len(km.labels_))[:, None]
    ntc_ln = (w * model._lognorm(model._decode_to_expr(cent, lib_med).numpy())).sum(0); out = {}
    for l in labels:
        idx = np.where(cells_lab == l)[0]; idx = rng.choice(idx, min(n_per_label, len(idx)), replace=False); Cs = torch.tensor(cells_C[idx], dtype=torch.float32); pres = (Cs > 0).float()
        m = Cs @ Sp + (pres[:, I_] * pres[:, J_]) @ SYN                                                       # (m, d)
        z = (cent[None, :, :] + m[:, None, :]).reshape(-1, cent.shape[1]); ln = model._lognorm(model._decode_to_expr(z, lib_med).numpy()).reshape(len(idx), len(cent), -1)
        out[l] = (w[None, :, :] * ln).sum(1).mean(0) - ntc_ln
    return pd.DataFrame(out, index=list(Aref.var_names)).T

# ---------- evaluation on the test block (same labels, effects and ceiling as 06)
def lcpm(M): return np.log2(1e4 * M / np.maximum(M.sum(1, keepdims=True), 1e-9) + 1)
def eff_r(pred, obs): idx = [l for l in pred.index if l in obs.index]; return float(pearsonr(pred.loc[idx].values.ravel(), obs.loc[idx].values.ravel())[0])
Ah = A[test].copy(); Ah.X = Ah.X.tocsr() if sp.issparse(Ah.X) else sp.csr_matrix(Ah.X); slk.pp.treat_effect(Ah, label_col=P, control_label=NTC, method="perturbseq", inplace=True, key="te")
labh = lab[test]; nh = pd.Series(labh).value_counts(); keep = [l for l in nh.index if l != NTC and nh[l] >= MIN_HELD]
obs_eff = pd.DataFrame(np.asarray(Ah.uns["te"].X), index=Ah.uns["te"].obs_names, columns=Ah.var_names).loc[keep]
cf = model.predict_counterfactual_effects(Atr, observed_effect=Ah.uns["te"], approximate=False, device=DEV)
pred = cf["predicted_df"].loc[[l for l in keep if l in cf["predicted_df"].index]]; r_test = eff_r(pred, obs_eff)
cf_tr = model.predict_counterfactual_effects(Atr, observed_effect=Atr.uns["treat_effect"], approximate=False, device=DEV); r_train = float(cf_tr["corr"])
r_test_label, r_train_label = r_test, r_train
if SET:                                                                                                    # primary numbers for the set model: each cell's own set and doses
    Ch = np.asarray(Ah.obsm["set_c"]); pe = set_effect_matrix(model, Atr, None, Ch, labh, keep); r_test = eff_r(pe, obs_eff)
    ktr = [l for l in Atr.uns["treat_effect"].obs_names if (Atr.obs[P].values == l).sum() >= MIN_HELD]; pe_tr = set_effect_matrix(model, Atr, None, np.asarray(Atr.obsm["set_c"]), Atr.obs[P].values, ktr)
    obs_tr = pd.DataFrame(np.asarray(Atr.uns["treat_effect"].X), index=Atr.uns["treat_effect"].obs_names, columns=Atr.var_names).loc[ktr]; r_train = eff_r(pe_tr, obs_tr); pred = pe
r_val = float(BEST["r"]) if RETUNE else float("nan")
Yh = lcpm(Ah.X.toarray().astype(np.float64)); rng = np.random.default_rng(FOLD); rs = []
def eff_h(Ym, lm): c = Ym[lm == NTC].mean(0); return pd.DataFrame({l: Ym[lm == l].mean(0) - c for l in keep}).T
for _ in range(20):
    half = rng.random(len(labh)) < 0.5; rs.append(eff_r(eff_h(Yh[half], labh[half]), eff_h(Yh[~half], labh[~half])))
r_half = float(np.mean(rs)); ceil = 2 * r_half / (1 + r_half)
summary = dict(set_steps_used=SetState.used, test_r_label_level=r_test_label, train_r_label_level=r_train_label, seed=SEED, mask=MASK, n_genes=int(A.n_vars), variant=VARIANT, control=CTRL, fold=FOLD, placebo=PLACEBO, retune=RETUNE, dose=DOSE, n_fit=int(fit.sum()), n_val=int(val.sum()), n_test=int(test.sum()), n_labels_test=len(keep),
               best_val_epoch=BEST["epoch"], dose_calls_used=DoseState.used, dose_calls_fallback=DoseState.fallback, val_r_best=r_val, train_r=r_train, test_r=r_test, ceiling_sb=ceil, test_r_fraction_of_ceiling=r_test / ceil, train_minus_test=r_train - r_test, runtime_s=time.time() - T0)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float); pd.DataFrame(HIST, columns=["epoch", "val_r"]).to_csv(OUT / "val_history.csv", index=False)
pred.to_csv(OUT / "predicted_effects_test.csv"); obs_eff.to_csv(OUT / "observed_effects_test.csv"); print(json.dumps(summary, indent=1, default=float), flush=True); log("DONE")
