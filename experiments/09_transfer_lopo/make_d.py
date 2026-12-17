from nbtools import build
cells = [
("md", """# STEP 9 diagnostics D1 and D2 (no new model design)

**D1.** For 9.1b: the per-cell standard deviation across the 32 samples (averaged over held-out cells and the 11 composition types), next to the standard deviation of the true compositions across the held-out cells (averaged over types). The 9.1b models were not saved, so this reads the sample standard deviation stored in `results_9_1b_stochastic.csv` and computes the true standard deviation from the data. No training.

**D2.** Spearman (per composition type across held-out cells, mean over 11 types) for the paired models of 9.2 at n = 200, 1000 and all training cells. 9.2 stored only the Pearson correlation and the models were not saved, so these paired runs are re-executed with the identical code, folds, seeds and paired draws (a few seconds each, no new design); the first output below checks that they reproduce the 9.2 fractions exactly."""),
("code", """import sys
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; comp = D["composition"].astype(np.float32); subtype = D["meta"].subtype.values
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(pred, y):
    return float(np.nanmean([spearmanr(pred[:, j], y[:, j]).correlation for j in range(y.shape[1]) if pred[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))
"""),
("md", "## D1: is the noise input doing anything in 9.1b?"),
("code", """b = pd.read_csv("results_9_1b_stochastic.csv")
rows = []
for _, r in b.iterrows():
    test = holdout[r.regime][:, int(r["repeat"])]
    true_sd = comp[test].std(0).mean()                       # sd of the true compositions across held-out cells, mean over 11 types
    rows.append(dict(regime=r.regime, repeat=int(r["repeat"]), sample_sd=r.mean_sample_sd, true_sd=true_sd, ratio=r.mean_sample_sd / true_sd))
d1 = pd.DataFrame(rows); d1.to_csv("results_d1_sample_spread.csv", index=False)
print(d1.round(4).to_string(index=False)); print()
g = d1.groupby("regime")[["sample_sd", "true_sd", "ratio"]].mean().round(4); print(g.to_string()); print()
print("Noise input: a 16-dimensional Gaussian vector was concatenated to the expression input in training and at test time, so it was supplied; the question is whether the output responds to it.")
print("The ratio of the sample spread to the true spread is %.2f on block and %.2f on random: %s" % (g.loc["block", "ratio"], g.loc["random", "ratio"], "BELOW 0.2, so the stochastic test did not happen: the network almost ignores the noise and behaves like the deterministic model." if g.ratio.max() < 0.2 else "at or above 0.2."))"""),
("md", "## D2: ranking or scale?"),
("code", """def make_net():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

def run_paired(fold, n, max_steps=3000, lr=5e-4):
    # identical to the paired branch (lam = 0) of 9.2, returning the predictions
    test = np.where(holdout["block"][:, fold])[0]; train = np.where(~holdout["block"][:, fold])[0]
    rng = np.random.default_rng(fold); torch.manual_seed(fold)
    order = np.random.default_rng(1000 + fold).permutation(train); val, rest = order[:1000], order[1000:]
    paired = rest if n == "all" else np.random.default_rng(100 * fold + n).choice(rest, n, replace=False)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = torch.tensor(np.clip((X - mu) / sd, -10, 10).astype(np.float32)); C = torch.tensor(comp)
    var_c = float(comp[rest].var(0).sum()); net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = -1e9, None, 0
    for step in range(max_steps):
        net.train(); b = rng.choice(paired, 128, replace=len(paired) < 128)
        loss = ((F.softmax(net(Z[b]), 1) - C[b]) ** 2).sum(1).mean() / var_c
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = r2(comp[val], F.softmax(net(Z[val]), 1).numpy())
            if v > best + 1e-5: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): pred = F.softmax(net(Z[test]), 1).numpy()
    return pred, test, len(paired)

old = pd.read_csv("results_9_2_learning_curve.csv"); old = old[old.method == "paired"].copy(); old["n_label"] = old.n.map(lambda v: "all" if v > 20500 else int(v))
rows = []
for n in [200, 1000, "all"]:
    for fold in range(5):
        pred, test, n_used = run_paired(fold, n); y = comp[test]
        ref = old[(old.n_label == n) & (old.fold == fold)].fraction.iloc[0]
        rows.append(dict(model="paired n=%s" % n, fold=fold, r2=r2(y, pred), fraction=r2(y, pred) / ceiling["block"], spearman=spearman_mean(pred, y), reproduces_9_2=abs(r2(y, pred) / ceiling["block"] - ref) < 1e-6))
d2 = pd.DataFrame(rows); d2.to_csv("results_d2_paired_spearman.csv", index=False)
print("paired runs that reproduce the 9.2 fractions exactly: %d of %d" % (d2.reproduces_9_2.sum(), len(d2)))"""),
("code", """# floor, 9.1 and 9.1c rows for the same table (block holdout)
floor = []
for fold in range(5):
    te = holdout["block"][:, fold]; tr = ~te; m = {s: comp[tr & (subtype == s)].mean(0) for s in np.unique(subtype[tr])}; g_ = comp[tr].mean(0)
    p = np.stack([m.get(s, g_) for s in subtype[te]]); floor.append((r2(comp[te], p), r2(comp[te], p) / ceiling["block"], spearman_mean(p, comp[te])))
floor = np.mean(floor, 0)
c = pd.read_csv("results_9_1c_calibration.csv"); c = c[c.regime == "block"].groupby("kind")[["r2", "fraction", "spearman"]].mean()
pm = d2.groupby("model")[["r2", "fraction", "spearman"]].agg(["mean", "std"])
table = pd.DataFrame([
    ("floor (subtype mean)", floor[0], floor[1], floor[2], "none"),
    ("9.1 joint matching, unpaired", c.loc["uncalibrated", "r2"], c.loc["uncalibrated", "fraction"], c.loc["uncalibrated", "spearman"], "none"),
    ("9.1c calibrated with 200 paired cells", c.loc["calibrated_200_paired", "r2"], c.loc["calibrated_200_paired", "fraction"], c.loc["calibrated_200_paired", "spearman"], "200"),
    ("oracle rescaling of 9.1 (bound)", c.loc["oracle", "r2"], c.loc["oracle", "fraction"], c.loc["oracle", "spearman"], "held-out truth"),
    ("paired n = 200", pm.loc["paired n=200", ("r2", "mean")], pm.loc["paired n=200", ("fraction", "mean")], pm.loc["paired n=200", ("spearman", "mean")], "200"),
    ("paired n = 1000", pm.loc["paired n=1000", ("r2", "mean")], pm.loc["paired n=1000", ("fraction", "mean")], pm.loc["paired n=1000", ("spearman", "mean")], "1000"),
    ("paired, all training cells", pm.loc["paired n=all", ("r2", "mean")], pm.loc["paired n=all", ("fraction", "mean")], pm.loc["paired n=all", ("spearman", "mean")], "all")],
    columns=["model", "R2", "fraction of ceiling", "Spearman", "paired cells used"])
table.round(3).to_csv("results_d2_table.csv", index=False); print(table.round(3).to_string(index=False))"""),
("md", """Block holdout, mean over the five folds. The Spearman column is the ranking quality and the R2 and fraction columns include scale. Reading it: calibrating the unpaired model changes R2 and fraction a lot and Spearman not at all, so the gap between the unpaired model and the floor is scale; the gap between the unpaired model (Spearman about 0.28) and the paired models is ranking."""),
]
build("step9_d_diagnostics.ipynb", cells)
