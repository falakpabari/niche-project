"""Interim report items 2 (SHERLOCK placebo), 3 (retune) and 4 (both control definitions) on SNU21.
usage: python 07_sherlock_variants.py <variant> <control: lowfrac|avgcomp> <fold 0-4>
variants (v1 = the week-1 settings: 300 fixed epochs, l0 0.1, no validation split):
  v1_placebo            v1 settings, training labels permuted among training cells
  retune                validation block + best-validation-epoch selection, stronger regularization (l0 0.5, l1/l2/synergy_l2 1e-2, KL weight 2), pair labels
  retune_dose           retune + per-cell dose: c_a, c_b of the two parent types = clip(neighbor fraction / mean fraction of that type among cells carrying it, 0, 2)
  retune_placebo        retune, training (label) permuted
  retune_dose_placebo   retune_dose, training (label, dose) permuted together
Everything is scored on the same held-out block (holdout_block_rep<fold>) and labels as the baselines in 06 (average-neighborhood-vs-control Pearson r, fraction of split-half ceiling)."""
import os, sys, json, time, copy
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

VARIANT, CTRL, FOLD = sys.argv[1], sys.argv[2], int(sys.argv[3])
PLACEBO = VARIANT.endswith("placebo"); BASE = VARIANT.replace("_placebo", "")
RETUNE = BASE in ("retune", "retune_dose"); DOSE = BASE == "retune_dose"; assert BASE in ("v1", "retune", "retune_dose")
torch.set_num_threads(int(os.environ.get("NT", 24))); DEV = torch.device("cpu"); EPOCHS = int(os.environ.get("EPOCHS", 300)); VAL_EVERY = 10; MIN_HELD = 30; MIN_VAL = 20; BETA = 2.0 if RETUNE else 1.0
OUT = HERE / f"results/sherlock_variants/{VARIANT}_{CTRL}_rep{FOLD}"; OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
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

# ---------- data
A = ad.read_h5ad(HERE / "work/spatial_input_myeloid.h5ad"); A = A[A.obs["section"] == "SNU21"].copy()
A.obs["pert_in"] = A.obs[f"pert_{CTRL}"].astype(str).values; A = A[A.obs["pert_in"] != "drop"].copy()
types = list(A.uns["neighbor_types"]); Fall = A.obsm["neighbor_fractions"]
slk.configs.reset_config(); slk.pp.slk_prepare_data(A, pert_key="pert_in", ntc_label="NTC", inplace=True)
P = get_config("pert_key"); NTC = get_config("ntc_label"); lab = A.obs[P].astype(str).values
test = A.obs[f"holdout_block_rep{FOLD}"].values.astype(bool); xy = A.obsm["spatial"]
val = np.zeros(len(A), bool)
if RETUNE:
    tr_idx = np.where(~test)[0]
    for k in range(20):                                                       # a validation block from the training region (15% of training cells), with enough controls
        v = holdout_block(xy[tr_idx], 100 + FOLD + k, grid=5, fraction=0.15, seed=0); cand = np.zeros(len(A), bool); cand[tr_idx[v]] = True
        if (lab[cand] == NTC).sum() >= 100: val = cand; break
fit = ~test & ~val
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

Atr = A[fit].copy()
if PLACEBO:                                                                   # neighborhoods (label and dose together) permuted among the fit cells, within patient (SNU21 only)
    perm = np.random.default_rng(2000 + FOLD).permutation(Atr.n_obs); Atr.obs[P] = Atr.obs[P].values[perm]; Atr.obsm["dose_ab"] = np.asarray(Atr.obsm["dose_ab"])[perm]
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
          seed=0, device=DEV, treat_effect_key=tkey)
if RETUNE: kw.update(l0_lambda=0.5, l1_lambda=1e-2, l2_lambda=1e-2, synergy_l2_lambda=1e-2, patience=10 ** 6)
else: kw.update(l0_lambda=0.1, patience=30)
out = slk.tl.run(Atr, **kw); model = out["model"]
if RETUNE:
    pyro.get_param_store().set_state(BEST["ps"]); model = BEST["vae"]; log(f"best validation epoch {BEST['epoch']} (val r {BEST['r']:.3f})")
model.__dict__.pop("predict_counterfactual_effects", None); model = model.to(DEV); model.eval(); log("training done")

# ---------- evaluation on the test block (same labels, effects and ceiling as 06)
def lcpm(M): return np.log2(1e4 * M / np.maximum(M.sum(1, keepdims=True), 1e-9) + 1)
def eff_r(pred, obs): idx = [l for l in pred.index if l in obs.index]; return float(pearsonr(pred.loc[idx].values.ravel(), obs.loc[idx].values.ravel())[0])
Ah = A[test].copy(); Ah.X = Ah.X.tocsr() if sp.issparse(Ah.X) else sp.csr_matrix(Ah.X); slk.pp.treat_effect(Ah, label_col=P, control_label=NTC, method="perturbseq", inplace=True, key="te")
labh = lab[test]; nh = pd.Series(labh).value_counts(); keep = [l for l in nh.index if l != NTC and nh[l] >= MIN_HELD]
obs_eff = pd.DataFrame(np.asarray(Ah.uns["te"].X), index=Ah.uns["te"].obs_names, columns=Ah.var_names).loc[keep]
cf = model.predict_counterfactual_effects(Atr, observed_effect=Ah.uns["te"], approximate=False, device=DEV)
pred = cf["predicted_df"].loc[[l for l in keep if l in cf["predicted_df"].index]]; r_test = eff_r(pred, obs_eff)
cf_tr = model.predict_counterfactual_effects(Atr, observed_effect=Atr.uns["treat_effect"], approximate=False, device=DEV); r_train = float(cf_tr["corr"])
r_val = float(BEST["r"]) if RETUNE else float("nan")
Yh = lcpm(Ah.X.toarray().astype(np.float64)); rng = np.random.default_rng(FOLD); rs = []
def eff_h(Ym, lm): c = Ym[lm == NTC].mean(0); return pd.DataFrame({l: Ym[lm == l].mean(0) - c for l in keep}).T
for _ in range(20):
    half = rng.random(len(labh)) < 0.5; rs.append(eff_r(eff_h(Yh[half], labh[half]), eff_h(Yh[~half], labh[~half])))
r_half = float(np.mean(rs)); ceil = 2 * r_half / (1 + r_half)
summary = dict(variant=VARIANT, control=CTRL, fold=FOLD, placebo=PLACEBO, retune=RETUNE, dose=DOSE, n_fit=int(fit.sum()), n_val=int(val.sum()), n_test=int(test.sum()), n_labels_test=len(keep),
               best_val_epoch=BEST["epoch"], dose_calls_used=DoseState.used, dose_calls_fallback=DoseState.fallback, val_r_best=r_val, train_r=r_train, test_r=r_test, ceiling_sb=ceil, test_r_fraction_of_ceiling=r_test / ceil, train_minus_test=r_train - r_test, runtime_s=time.time() - T0)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float); pd.DataFrame(HIST, columns=["epoch", "val_r"]).to_csv(OUT / "val_history.csv", index=False)
pred.to_csv(OUT / "predicted_effects_test.csv"); obs_eff.to_csv(OUT / "observed_effects_test.csv"); print(json.dumps(summary, indent=1, default=float), flush=True); log("DONE")
