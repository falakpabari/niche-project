from nbtools import build
cells = [
("md", """# STEP 8.3: the real version, scRNA cells as the only inputs

Same model and loss as 8.2 (stratified), but the **inputs are the 1,287 SNU21 scRNA cells**. Xenium enters only through the loss, as the composition vectors of Xenium training cells of the same subtype (drawn from the fold's training blocks). No Xenium cell is ever an input, and no scRNA cell has a composition target.

Scored per cell on the held-out Xenium cells of each of the five block folds (the scRNA cells are never scored). The held-out cells' expression is only fed through the trained model at test time.

Two ways of standardizing the held-out Xenium expression at test time are reported, because the platforms differ in scale:
- **A, strict:** genes z-scored with the scRNA cells' mean and s.d. only (no Xenium statistics at all).
- **B, per-platform:** genes z-scored with the mean and s.d. of the fold's Xenium training cells (statistics only, no Xenium cell is used as an input to training).

Subtypes are matched by name between the platforms (lower case, "granulocytes" = "granulocyte"). Subtypes present in only one platform have no stratified loss term."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import wasserstein_distance
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
Xx = D["expr"]; comp = D["composition"].astype(np.float32)           # Xenium expression and measured composition
Xs = D["scrna_expr"]                                                  # scRNA expression, same 347 genes
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
sub_x = np.array([norm(s) for s in D["meta"].subtype]); sub_s = np.array([norm(s) for s in D["scrna_meta"].subtype])
ceiling = D["ceiling"]["composition"]["block"]["mean"]
holdout = D["block_holdout"]
print("Xenium", Xx.shape, "scRNA", Xs.shape)
print(pd.DataFrame({"scRNA": pd.Series(sub_s).value_counts(), "Xenium": pd.Series(sub_x).value_counts()}).fillna(0).astype(int))

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def mmd2(a, b, bandwidths=(0.1, 0.2, 0.4, 0.8)):
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_net():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def train_fold(fold, max_steps=3000, lr=3e-4):
    test = np.where(holdout[:, fold])[0]; train_x = np.where(~holdout[:, fold])[0]       # Xenium: only train_x compositions are used, and only in the loss
    rng = np.random.default_rng(fold); torch.manual_seed(fold)
    # scRNA inputs, standardized with scRNA statistics only
    mu_s, sd_s = Xs.mean(0), Xs.std(0) + 1e-6; Zs = torch.tensor(np.clip((Xs - mu_s) / sd_s, -10, 10).astype(np.float32))
    order = rng.permutation(len(Xs)); n_val = int(0.15 * len(Xs)); val, fit = order[:n_val], order[n_val:]
    shared = [s for s in np.unique(sub_s[fit]) if (sub_s[fit] == s).sum() >= 10 and (sub_x[train_x] == s).sum() >= 30]
    pool_s = {s: fit[sub_s[fit] == s] for s in shared}; pool_v = {s: val[sub_s[val] == s] for s in shared if (sub_s[val] == s).sum() >= 5}
    pool_x = {s: train_x[sub_x[train_x] == s] for s in shared}; Cx = torch.tensor(comp)
    prob = np.array([len(pool_s[s]) ** 0.5 for s in shared]); prob /= prob.sum()

    def loss_on(pools_s, keys, p, n_sub=4):
        total = 0.0
        for s in rng.choice(keys, n_sub, p=p):
            a = rng.choice(pools_s[s], 64, replace=True)                    # scRNA cells of the subtype (bootstrap if few)
            b = rng.choice(pool_x[s], 64, replace=len(pool_x[s]) < 64)         # Xenium training compositions of the same subtype
            total = total + mmd2(F.softmax(net(Zs[a]), 1), Cx[b]) / n_sub
        return total

    net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); loss = loss_on(pool_s, shared, prob); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:                                            # early stopping on the same loss with held-out scRNA cells
            net.eval()
            with torch.no_grad():
                vk = list(pool_v); v = np.mean([loss_on(pool_v, vk, np.ones(len(vk)) / len(vk)).item() for _ in range(10)])
            if v < best - 1e-6: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(best_state); net.eval()
    out = dict(fold=fold, steps=step + 1, n_shared_subtypes=len(shared))
    # score on held-out Xenium, two standardizations
    mu_x, sd_x = Xx[train_x].mean(0), Xx[train_x].std(0) + 1e-6
    for name, (mu, sd) in {"A_scRNA_stats": (mu_s, sd_s), "B_xenium_stats": (mu_x, sd_x)}.items():
        Zt = torch.tensor(np.clip((Xx[test] - mu) / sd, -10, 10).astype(np.float32))
        with torch.no_grad(): pred = F.softmax(net(Zt), 1).numpy()
        corr = np.nanmean([np.corrcoef(pred[:, j], comp[test][:, j])[0, 1] for j in range(11) if pred[:, j].std() > 1e-6])
        out.update({f"r2_{name}": r2(comp[test], pred), f"fraction_{name}": r2(comp[test], pred) / ceiling, f"corr_{name}": corr})
    # distribution distance of predicted scRNA compositions (all scRNA cells) from the held-out Xenium compositions, as in STEP6
    with torch.no_grad(): ps = F.softmax(net(Zs), 1).numpy()
    out.update(agree(ps, comp[test], sub_s, sub_x[test]))
    return out

def agree(pred, ref, sub_p, sub_r):
    # STEP6 definition: per-dimension 1-D Wasserstein distance divided by the reference s.d., averaged over dimensions;
    # the matched-subtype version averages over subtypes present in both (>= 20 reference and >= 10 predicted cells), weighted by predicted cell count
    sd = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd[j] > 1e-6]            # constant reference columns have no scale and are skipped (STEP9 audit)
    all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in dims])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]
    w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in dims] for t in ts])
    return dict(w1_all_cells=all_cells, w1_within_matched_subtypes=float((w[:, None] * per).sum(0).mean()), matched_subtypes=",".join(sorted(ts)))
"""),
("code", """rows = []
for fold in range(5):
    t0 = time.time(); rows.append(train_fold(fold)); r = rows[-1]
    print("fold", fold, "steps", r["steps"], "| A: R2 %.3f fraction %.3f corr %.3f | B: R2 %.3f fraction %.3f corr %.3f | W1 all %.3f matched %.3f | %.0fs" % (r["r2_A_scRNA_stats"], r["fraction_A_scRNA_stats"], r["corr_A_scRNA_stats"], r["r2_B_xenium_stats"], r["fraction_B_xenium_stats"], r["corr_B_xenium_stats"], r["w1_all_cells"], r["w1_within_matched_subtypes"], time.time() - t0))
res = pd.DataFrame(rows); res.to_csv("results_8_3_scrna_first.csv", index=False)"""),
("code", """h82 = pd.read_csv("results_8_2_hidden_pairs.csv"); floor = pd.read_csv("results_8_1_floor.csv")
paired = D["baselines"]["regimes"]["block"]["encoder"]["summary_composition"]["fraction_mean"]
s82 = h82[(h82.version == "stratified") & (h82.regime == "block")]
table = pd.DataFrame({
    "fraction of composition ceiling (block)": [floor[floor.regime == "block"].fraction.mean(), s82.fraction.mean(), res.fraction_A_scRNA_stats.mean(), res.fraction_B_xenium_stats.mean(), paired],
    "sd over 5 folds": [floor[floor.regime == "block"].fraction.std(), s82.fraction.std(), res.fraction_A_scRNA_stats.std(), res.fraction_B_xenium_stats.std(), np.nan],
    "mean per-dimension correlation": [np.nan, s82.mean_corr.mean(), res.corr_A_scRNA_stats.mean(), res.corr_B_xenium_stats.mean(), np.nan]},
    index=["8.1 floor (subtype mean)", "8.2 hidden pairs, Xenium inputs, stratified", "8.3 scRNA inputs, A (scRNA statistics only)", "8.3 scRNA inputs, B (Xenium statistics for scaling)", "paired encoder (upper bound)"]).round(3)
print(table.to_string())
print()
print("Cost of platform shift, 8.2 to 8.3 (A): %+.3f of the ceiling; (B): %+.3f" % (res.fraction_A_scRNA_stats.mean() - s82.fraction.mean(), res.fraction_B_xenium_stats.mean() - s82.fraction.mean()))
print("Matched subtypes used in the within-subtype distance:", res.matched_subtypes.iloc[0])"""),
("md", """## Distance of predicted scRNA compositions from Xenium compositions (STEP6 definition)

Normalized 1-D Wasserstein distance (sd units, averaged over the 11 composition dimensions) between the model's predicted compositions for the scRNA cells and the held-out Xenium cells' measured compositions, over all cells and within matched subtypes. For comparison, the table below gives the same quantity for the paired encoder with and without the MMD domain term from STEP6 (SNU21, composition target; `step10_scrna_shift_e100_all.csv`)."""),
("code", """old = pd.read_csv("../../results/step10_scrna_shift_e100_all.csv")
old = old[(old.patient == "SNU21") & (old.target == "composition")].groupby("variant")[["w1norm_sub_mean", "w1_subnorm_sub_mean"]].mean().rename(columns={"w1norm_sub_mean": "all cells", "w1_subnorm_sub_mean": "within matched subtypes"})
old.index = ["paired encoder, " + ("no domain term" if v == "none" else "MMD term") + " (STEP6)" for v in old.index]
new = pd.DataFrame({"all cells": [res.w1_all_cells.mean()], "within matched subtypes": [res.w1_within_matched_subtypes.mean()]}, index=["8.3 scRNA-first (5 folds)"])
print(pd.concat([old, new]).round(3).to_string())"""),
("md", """## Reading

Platform shift costs the model what is shown in the line above the table. The per-dimension correlation is the clearest number: it says how much of each cell's own composition the scRNA-trained model recovers on Xenium cells. The distance to the Xenium composition distribution can look reasonable (the loss asks for exactly that) while per-cell prediction stays at or below the floor. Note also that the scRNA data contain only 34 cells of the subtype Mac_5_1_2, which is 86 percent of the Xenium cells, so for most Xenium cells the model has seen very few scRNA examples of their subtype."""),
]
build("step8_3_scrna_first.ipynb", cells)
