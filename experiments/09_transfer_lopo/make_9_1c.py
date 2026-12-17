from nbtools import build
cells = [
("md", """# STEP 9.1c: minimal calibration with 200 paired cells

Take the deterministic 9.1 model (joint matching, x = 50 PCs, hidden pairs) and fit **one affine scale per composition type** (an offset and a slope for each of the 11 types, 22 parameters) on **200 random paired training cells**, then apply it to the held-out predictions. This is the "calibration set" option for the TA, and it **uses 200 paired Xenium cells**; it is not unpaired.

The 9.1 models are retrained with the same code and seeds as 9.1 (the first cell checks that they reproduce the 9.1 numbers). For every model, 10 random draws of the 200 cells are used, so the spread over draws is visible. The oracle rescaling (fitted on the held-out truth, the 44 percent bound of 9.1) is the reference for how close this gets.

Metrics: R2, fraction of the ceiling, Spearman and Pearson correlation (per type across held-out cells, mean over 11 types)."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; comp = D["composition"].astype(np.float32)
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(pred, y):
    return float(np.nanmean([spearmanr(pred[:, j], y[:, j]).correlation for j in range(y.shape[1]) if pred[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def pearson_mean(pred, y):
    return float(np.nanmean([np.corrcoef(pred[:, j], y[:, j])[0, 1] for j in range(y.shape[1]) if pred[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def affine_fit(pred, y):
    # one offset and one slope per composition type (22 parameters)
    return [np.linalg.lstsq(np.c_[np.ones(len(y)), pred[:, j]], y[:, j], rcond=None)[0] for j in range(y.shape[1])]

def affine_apply(pred, coefs):
    return np.stack([coefs[j][0] + coefs[j][1] * pred[:, j] for j in range(pred.shape[1])], 1)

def mean_sq_dist(a):
    return 2 * a.var(0).sum()

def mmd2(a, b, bandwidths):
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_net():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def train_joint(regime, rep, max_steps=4000, lr=3e-4, batch=512):
    # the 9.1 deterministic model with x = 50 PCs, returned with its predictions on all cells
    test = holdout[regime][:, rep]; train = np.where(~test)[0]; test = np.where(test)[0]
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Zn = np.clip((X - mu) / sd, -10, 10).astype(np.float32); Z = torch.tensor(Zn); C = torch.tensor(comp)
    rng = np.random.default_rng(rep); torch.manual_seed(rep)
    order = rng.permutation(train); n_val = len(train) // 10; val, fit = order[:n_val], order[n_val:]
    xb = PCA(50, random_state=0).fit(Zn[fit]).transform(Zn).astype(np.float32)
    s_x = 1 / np.sqrt(mean_sq_dist(xb[fit])); s_c = 1 / np.sqrt(mean_sq_dist(comp[fit])); XB = torch.tensor(xb * s_x); scale_c = float(s_c)
    bandwidths = tuple(np.sqrt(2) * np.array([0.25, 0.5, 1.0, 2.0]))
    def loss_on(pool):
        p = rng.permutation(pool); n = min(batch, len(p) // 2); a, b = p[:n], p[n:2 * n]
        return mmd2(torch.cat([XB[a], F.softmax(net(Z[a]), 1) * scale_c], 1), torch.cat([XB[b], C[b] * scale_c], 1), bandwidths)
    net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); loss = loss_on(fit); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 100 == 0:
            net.eval()
            with torch.no_grad(): v = np.mean([loss_on(val).item() for _ in range(5)])
            if v < best - 1e-6: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 5: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): pred = F.softmax(net(Z), 1).numpy()
    return pred, train, test, fit
"""),
("code", """old = pd.read_csv("results_9_1_joint.csv"); old = old[old.variant == "pca"].set_index(["regime", "repeat"])
rows = []
for regime in ["block", "random"]:
    for rep in range(5):
        t0 = time.time(); pred, train, test, fit = train_joint(regime, rep); y = comp[test]
        raw = dict(r2=r2(y, pred[test]), spearman=spearman_mean(pred[test], y), pearson=pearson_mean(pred[test], y))
        coefs_oracle = affine_fit(pred[test], y); oracle = r2(y, affine_apply(pred[test], coefs_oracle))              # fitted on the held-out truth, a bound
        print(regime, rep, "reproduces 9.1: fraction %.3f (9.1 CSV %.3f) | oracle bound %.3f | %.0fs" % (raw["r2"] / ceiling[regime], old.loc[(regime, rep), "fraction"], oracle / ceiling[regime], time.time() - t0))
        rows.append(dict(regime=regime, repeat=rep, draw=-1, kind="uncalibrated", n_paired=0, r2=raw["r2"], fraction=raw["r2"] / ceiling[regime], spearman=raw["spearman"], pearson=raw["pearson"]))
        rows.append(dict(regime=regime, repeat=rep, draw=-1, kind="oracle", n_paired=len(test), r2=oracle, fraction=oracle / ceiling[regime], spearman=spearman_mean(affine_apply(pred[test], coefs_oracle), y), pearson=pearson_mean(affine_apply(pred[test], coefs_oracle), y)))
        for draw in range(10):                                                                                          # 10 random draws of 200 paired training cells
            cal = np.random.default_rng(10000 + 100 * rep + draw).choice(train, 200, replace=False)
            cp = affine_apply(pred[test], affine_fit(pred[cal], comp[cal]))
            rows.append(dict(regime=regime, repeat=rep, draw=draw, kind="calibrated_200_paired", n_paired=200, r2=r2(y, cp), fraction=r2(y, cp) / ceiling[regime], spearman=spearman_mean(cp, y), pearson=pearson_mean(cp, y)))
res = pd.DataFrame(rows); res.to_csv("results_9_1c_calibration.csv", index=False)"""),
("code", """summ = res.groupby(["regime", "kind"])[["r2", "fraction", "spearman", "pearson"]].agg(["mean", "std"]).round(3); print(summ.to_string()); print()
for regime in ["block", "random"]:
    g = res[res.regime == regime].groupby("kind").fraction.mean()
    print(regime, "uncalibrated %.3f | calibrated with 200 paired cells %.3f | oracle bound %.3f | share of the oracle gain recovered: %.0f%%" % (g["uncalibrated"], g["calibrated_200_paired"], g["oracle"], 100 * (g["calibrated_200_paired"] - g["uncalibrated"]) / (g["oracle"] - g["uncalibrated"])))
p = pd.read_csv("results_9_2_learning_curve.csv"); p = p[(p.method == "paired") & (p.n == 200)].fraction.mean()
print("for comparison, the paired model trained on 200 paired cells (9.2): %.3f of the ceiling on block holdout" % p)"""),
("md", """## Reading

The calibration step uses 200 paired Xenium cells, so it is paired information, only a small amount of it and only to fix scale. The comparison that matters is with the paired model trained directly on 200 cells in 9.2 (last line above) and with the oracle bound."""),
]
build("step9_1c_calibration.ipynb", cells)
