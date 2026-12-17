from nbtools import build
cells = [
("md", """# STEP 9.1b: stochastic head

One change from 9.1: a 16-dimensional Gaussian noise vector is concatenated to the input of the MLP, so the model is a sampler f(x, z). Training is the same joint MMD between batches of **[x, f(x, z)]** from the model (a fresh z for every cell and step) and batches of **[x, c]** from different training cells; x is the 50 principal components, with the same block scaling as in 9.1. Hidden pairs: no cell is matched to its own c.

At test time each held-out cell gets **32 samples**; the mean of the samples is the point prediction, and the sample standard deviation per cell is a first uncertainty estimate (checked against the cell's actual error). Five repeats, block and random holdout.

Metrics: R2, fraction of the composition ceiling, and the **Spearman** correlation between predicted and measured composition (per composition type across held-out cells, averaged over the 11 types), next to the Pearson correlation used before, because R2 penalizes scale.

**Gate C:** the block fraction within 10 points of the 44 percent oracle bound of 9.1."""),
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
ZDIM = 16

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(pred, y):
    return float(np.nanmean([spearmanr(pred[:, j], y[:, j]).correlation for j in range(y.shape[1]) if pred[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def pearson_mean(pred, y):
    return float(np.nanmean([np.corrcoef(pred[:, j], y[:, j])[0, 1] for j in range(y.shape[1]) if pred[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def oracle_rescaled_r2(pred, y):
    # best per-dimension affine rescaling fitted on the held-out truth (a bound, not a usable model)
    sse = 0.0
    for j in range(y.shape[1]):
        A = np.c_[np.ones(len(y)), pred[:, j]]; coef = np.linalg.lstsq(A, y[:, j], rcond=None)[0]; sse += ((y[:, j] - A @ coef) ** 2).sum()
    return 1 - sse / ((y - y.mean(0)) ** 2).sum()

def mean_sq_dist(a):
    return 2 * a.var(0).sum()

def mmd2(a, b, bandwidths):
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_net():
    return nn.Sequential(nn.Linear(347 + ZDIM, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def train_stochastic(regime, rep, max_steps=4000, lr=3e-4, batch=512, n_samples=32):
    test = holdout[regime][:, rep]; train = np.where(~test)[0]; test = np.where(test)[0]
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Zn = np.clip((X - mu) / sd, -10, 10).astype(np.float32); Z = torch.tensor(Zn); C = torch.tensor(comp)
    rng = np.random.default_rng(rep); torch.manual_seed(rep)
    order = rng.permutation(train); n_val = len(train) // 10; val, fit = order[:n_val], order[n_val:]
    xb = PCA(50, random_state=0).fit(Zn[fit]).transform(Zn).astype(np.float32)          # x block of the kernel, as in 9.1
    s_x = 1 / np.sqrt(mean_sq_dist(xb[fit])); s_c = 1 / np.sqrt(mean_sq_dist(comp[fit])); XB = torch.tensor(xb * s_x); scale_c = float(s_c)
    bandwidths = tuple(np.sqrt(2) * np.array([0.25, 0.5, 1.0, 2.0]))

    def sample(idx):                                                                    # one sample f(x, z) per cell, fresh noise
        return F.softmax(net(torch.cat([Z[idx], torch.randn(len(idx), ZDIM)], 1)), 1)

    def loss_on(pool):
        p = rng.permutation(pool); n = min(batch, len(p) // 2); a, b = p[:n], p[n:2 * n]          # two disjoint sets of cells
        return mmd2(torch.cat([XB[a], sample(a) * scale_c], 1), torch.cat([XB[b], C[b] * scale_c], 1), bandwidths)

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
    with torch.no_grad(): draws = torch.stack([sample(test) for _ in range(n_samples)]).numpy()     # 32 samples per held-out cell
    mean_pred, sd_pred = draws.mean(0), draws.std(0); y = comp[test]
    cell_sd = sd_pred.mean(1); cell_err = ((y - mean_pred) ** 2).sum(1)
    return dict(r2=r2(y, mean_pred), fraction=r2(y, mean_pred) / ceiling[regime], pearson=pearson_mean(mean_pred, y), spearman=spearman_mean(mean_pred, y),
                fraction_rescaled_upper_bound=oracle_rescaled_r2(mean_pred, y) / ceiling[regime], single_sample_fraction=r2(y, draws[0]) / ceiling[regime],
                mean_sample_sd=float(cell_sd.mean()), sd_error_spearman=float(spearmanr(cell_sd, cell_err).correlation), steps=step + 1)
"""),
("code", """rows = []
for regime in ["block", "random"]:
    for rep in range(5):
        t0 = time.time(); out = train_stochastic(regime, rep); rows.append(dict(regime=regime, repeat=rep, **out))
        print(regime, rep, "R2 %.3f fraction %.3f | Spearman %.3f Pearson %.3f | oracle bound %.3f | sample sd %.3f, sd-vs-error Spearman %.3f | steps %d, %.0fs" % (out["r2"], out["fraction"], out["spearman"], out["pearson"], out["fraction_rescaled_upper_bound"], out["mean_sample_sd"], out["sd_error_spearman"], out["steps"], time.time() - t0))
res = pd.DataFrame(rows); res.to_csv("results_9_1b_stochastic.csv", index=False)"""),
("code", """det = pd.read_csv("results_9_1_joint.csv"); det = det[det.variant == "pca"].groupby("regime")[["fraction", "mean_corr", "fraction_rescaled_upper_bound"]].mean()
print(res.groupby("regime")[["r2", "fraction", "spearman", "pearson", "fraction_rescaled_upper_bound", "single_sample_fraction", "mean_sample_sd", "sd_error_spearman"]].agg(["mean", "std"]).round(3).T.to_string())
print()
for regime in ["block", "random"]:
    print(regime, "9.1 deterministic: fraction %.3f, Pearson %.3f, oracle bound %.3f | 9.1b stochastic (mean of 32 samples): fraction %.3f, Pearson %.3f, oracle bound %.3f" % (
        det.loc[regime, "fraction"], det.loc[regime, "mean_corr"], det.loc[regime, "fraction_rescaled_upper_bound"], res[res.regime == regime].fraction.mean(), res[res.regime == regime].pearson.mean(), res[res.regime == regime].fraction_rescaled_upper_bound.mean()))
bound = det.loc["block", "fraction_rescaled_upper_bound"]; got = res[res.regime == "block"].fraction.mean()
print(); print("GATE C: 9.1b block fraction %.3f vs the 9.1 oracle bound %.3f: %.3f below it (needs to be within 0.10) -> %s" % (got, bound, bound - got, "PASSED" if bound - got <= 0.10 else "FAILED"))"""),
("md", """## Reading

The point prediction is the mean of 32 samples. A single sample (`single_sample_fraction`) is what the sampler itself produces; its squared error is larger because a sample carries noise on top of the mean. The sample standard deviation per cell is a first uncertainty estimate: `sd_error_spearman` is the Spearman correlation between a cell's mean sample standard deviation and its squared error of the point prediction, and a value well above zero would mean the spread flags the cells that are predicted worse."""),
]
build("step9_1b_stochastic.ipynb", cells)
