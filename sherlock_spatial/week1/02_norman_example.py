"""Week 1, step 2: SHERLOCK combinatorial example (Norman et al. 2019), following docs/tutorials/combinatorial_perturbations.ipynb on CPU.
usage: python 02_norman_example.py [num_epochs] [validate_every]   (tutorial setting: 500 epochs)
Data is cached on the data disk (SHERLOCK_DATA_DIR), not the boot disk. Small results go to results/norman_example."""
import os, sys, math, random, time
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
os.environ["SHERLOCK_DATA_DIR"] = str(HERE / "work/sherlock_data")
import numpy as np, pandas as pd, torch, scanpy as sc
from scipy.stats import pearsonr
from sklearn.metrics import f1_score, adjusted_rand_score, adjusted_mutual_info_score, roc_auc_score
import sherlock as slk
torch.set_num_threads(int(os.environ.get("NT", 12)))
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
VAL_EVERY = int(sys.argv[2]) if len(sys.argv) > 2 else 50
OUT = HERE / "results/norman_example"; OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu"); T0 = time.time()
def log(*a): print("[%6.0fs]" % (time.time() - T0), *a, flush=True)
fmt = []                                                      # lines for the input-format note

slk.configs.reset_config()
t = time.time(); data = slk.datasets.norman(); log("loaded norman in %.0fs" % (time.time() - t), data)
P_KEY = slk.configs.get_config("pert_key"); NTC = slk.configs.get_config("ntc_label")
labels = data.obs[P_KEY].astype(str)
singles = sorted({p for p in labels.unique() if "+" not in p and p != NTC}); pairs = sorted({p for p in labels.unique() if "+" in p})
log(f"{data.n_obs:,} cells | {len(singles)} single perturbations | {len(pairs)} pairs | pert_key={P_KEY!r} ntc_label={NTC!r}")
fmt += [f"loaded AnnData: {data.shape}", f"X type: {type(data.X).__name__} dtype {data.X.dtype} (raw counts)", f"obs columns: {list(data.obs.columns)}", f"obs dtypes: {dict(data.obs.dtypes.astype(str))}",
        f"var columns: {list(data.var.columns)}", f"uns keys: {list(data.uns.keys())}", f"obsm keys: {list(data.obsm.keys())}", f"layers: {list(data.layers.keys())}",
        f"{P_KEY} examples: control={NTC!r}, single={singles[:3]}, pair={pairs[:3]} (pairs written 'A+B')", f"cells per label: min {labels.value_counts().min()} median {labels.value_counts().median()} max {labels.value_counts().max()}"]

targets = {g for p in labels.unique() if p != NTC for g in p.split("+")}
mean_expr = np.asarray(data.X.mean(axis=0)).ravel()
data = data[:, (mean_expr > 0.5) | data.var_names.isin(targets)].copy(); log(f"kept {data.n_vars:,} genes")
slk.pp.treat_effect(data, label_col=P_KEY, control_label=NTC, method="perturbseq", inplace=True, key="treat_effect")
te = data.uns["treat_effect"]; fmt += [f"after treat_effect: uns['treat_effect'] is {type(te).__name__}" + (f" shape {te.shape}, index=perturbation labels, columns=genes" if hasattr(te, "shape") else "")]

def canon(p): return "+".join(sorted(str(p).split("+")))
gi = pd.read_csv(HERE / "work/SHERLOCK/docs/tutorials/data/norman_genetic_interactions.csv"); gi["combination"] = gi["combination"].map(canon); gi["genetic_interaction"] = gi["genetic_interaction"].str.strip()
gi_series = gi.set_index("combination")["genetic_interaction"]
random.seed(42); held_out = set()
for cls, grp in gi.groupby("genetic_interaction"): held_out.update(random.sample(list(grp["combination"]), math.ceil(0.2 * len(grp))))
is_held = data.obs[P_KEY].map(lambda p: "+" in str(p) and canon(p) in held_out).astype(bool); data_train = data[~is_held].copy()
log(f"labelled pairs {len(gi)} | held out {len(held_out)} | training cells {data_train.n_obs:,}")

CKPT = HERE / "work/norman_combinatorial.pth"
t = time.time()
out = slk.tl.run(data_train, model="vae", combinatorial=True, synergy=True, latent_dim=16, rank=16, synergy_rank=6, l0_lambda=1e-1, n_epochs_l0_warmup=min(300, max(1, EPOCHS // 2)),
                 num_epochs=EPOCHS, validate_every=VAL_EVERY, patience=30, seed=0, device=DEVICE)
log("training done in %.0fs (%d epochs requested)" % (time.time() - t, EPOCHS)); slk.tl.save_results(out, str(CKPT)); model = out["model"]
try: log("training history keys:", [k for k in out.keys()])
except Exception: pass

slk.tl.eval(model, data, obsm_key="z", uns_key="results", device=DEVICE)
fmt += [f"after eval: obsm['z'] shape {data.obsm['z'].shape}; uns keys now {list(data.uns.keys())}"]
cf = model.predict_counterfactual_effects(data, observed_effect=data.uns["treat_effect"], approximate=False, device=DEVICE)
pred, obs = cf["predicted_df"], cf["observed_df"]
def ate_r(index):
    index = [p for p in index if p in pred.index]; return pearsonr(pred.loc[index].values.ravel(), obs.loc[index].values.ravel())[0]
groups = {"all": list(pred.index), "singles": [p for p in pred.index if "+" not in p], "seen pairs": [p for p in pred.index if "+" in p and canon(p) not in held_out],
          "held-out pairs": [p for p in pred.index if "+" in p and canon(p) in held_out]}
ate = pd.Series({k: ate_r(v) for k, v in groups.items()}, name="pearson_r").round(3); ate.to_csv(OUT / "ate_pearson_r.csv"); log("ATE Pearson r:\n" + ate.to_string())

MERGE = {"synergy (similar phenotype)": "synergy", "synergy (dissimilar phenotype)": "synergy"}
def evaluate(gi_df, pairs=None):
    df = gi_df[gi_df.index.isin(gi_series.index) & gi_df["predicted_gi"].notna()]
    if pairs is not None: df = df[df.index.isin(pairs)]
    y_true = df.index.map(gi_series).astype(str).to_series().replace(MERGE).values; y_pred = df["predicted_gi"].astype(str).replace(MERGE).values
    per_class = {c: roc_auc_score(y_true == c, y_pred == c) for c in sorted(set(y_true)) if 0 < (y_true == c).sum() < len(y_true)}
    return pd.Series({"pairs": len(df), "weighted F1": f1_score(y_true, y_pred, average="weighted"), "ARI": adjusted_rand_score(y_true, y_pred), "AMI": adjusted_mutual_info_score(y_true, y_pred)}).round(3), pd.Series(per_class, name="AUC-ROC").round(3)
gi_obs = model.get_gi(data, min_cells=5, mode="observed"); gi_obs.index = (gi_obs["pert_a"].astype(str) + "+" + gi_obs["pert_b"].astype(str)).map(canon); gi_obs = slk.tl.classify_gi(gi_obs, inplace=True)
s_all, pc = evaluate(gi_obs); s_all.to_csv(OUT / "gi_summary_all_labelled_pairs.csv", header=["value"]); pc.to_csv(OUT / "gi_auc_per_class.csv", header=True); log("GI (all labelled pairs):\n" + s_all.to_string() + "\n" + pc.to_string())
gi_held = model.get_gi(data, min_cells=5, mode="hybrid"); gi_held.index = (gi_held["pert_a"].astype(str) + "+" + gi_held["pert_b"].astype(str)).map(canon); gi_held = slk.tl.classify_gi(gi_held, inplace=True)
s_held, _ = evaluate(gi_held, pairs=held_out); s_held.to_csv(OUT / "gi_summary_held_out_pairs.csv", header=["value"]); log("GI (held-out pairs):\n" + s_held.to_string())
(OUT / "input_format_observed.txt").write_text("\n".join(fmt) + f"\nrun: epochs={EPOCHS}, validate_every={VAL_EVERY}, threads={torch.get_num_threads()}\n")
log("DONE")
