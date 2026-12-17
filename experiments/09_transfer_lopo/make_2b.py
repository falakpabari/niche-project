from nbtools import build
cells = [
("md", """# STEP 9 rung 2b: Dirichlet-multinomial head

Same MLP as the paired encoder (347 to 256 to 128), output 11 positive concentrations alpha = softplus(.) + 1e-4. The loss is the **negative Dirichlet-multinomial log-likelihood of each cell's observed neighbor type counts given its total labeled neighbor count N** (counts, not fractions), summed over types:

log DM(n | alpha, N) = log N! - sum log n_j! + log Gamma(A) - log Gamma(N + A) + sum [log Gamma(n_j + alpha_j) - log Gamma(alpha_j)], A = sum alpha_j.

The point prediction is the expected fraction alpha / A. Paired training at n = 1000 and n = all, five repeats, block and random holdout, the same folds, paired draws and 1,000-cell labeled validation set as 9.2 and the flow (early stopping on the validation NLL).

**Counts.** `xenium_neighbor_counts.npy`: exact for 93 percent of the cells; for the 2,306 cells with no myeloid-type neighbor the total is not identified from local files and the smallest consistent total is used (see the README of the data folder). Those cells are kept; the share is small.

**Held-out NLL** is the DM negative log-likelihood of the held-out cells' counts, in nats per cell; the reference is a DM with one constant alpha fitted on the same paired cells (it ignores the expression). The flow's NLL is a density in ALR space and is not comparable with it.

**Abstention score (label-free).** log DM(N0 * p_hat | alpha(x), N0) with N0 = 6 (the typical number of labeled neighbors, mean 5.8): the likelihood at the model's own expected counts, the analogue of the flow's log density at its own prediction. Saved per cell for block holdout (held-out cells, 1,000 validation cells, SNU21 scRNA) for 2c."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; Xs = D["scrna_expr"]; comp = D["composition"].astype(np.float32)
counts = np.load("../../notebook_data/snu21/xenium_neighbor_counts.npy").astype(np.float32); total = counts.sum(1)
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}
print("counts", counts.shape, "mean labeled neighbors %.2f" % total.mean())

def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(p, y):
    return float(np.nanmean([spearmanr(p[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def dm_logpmf(alpha, n, N):
    # Dirichlet-multinomial log pmf; n may be fractional (real-valued extension through lgamma)
    A = alpha.sum(1)
    return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))

def make_head():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

alpha_of = lambda out: F.softplus(out) + 1e-4
"""),
("code", """def split(regime, fold, n):
    test = np.where(holdout[regime][:, fold])[0]; train = np.where(~holdout[regime][:, fold])[0]
    order = np.random.default_rng(1000 + fold).permutation(train); val, rest = order[:1000], order[1000:]
    paired = rest if n == "all" else np.random.default_rng(100 * fold + n).choice(rest, n, replace=False)
    return test, train, val, rest, paired, X[train].mean(0), X[train].std(0) + 1e-6

def train_dm(Z, paired, val, fold, max_steps=4000, lr=5e-4):
    torch.manual_seed(fold); rng = np.random.default_rng(fold); C = torch.tensor(counts); N = torch.tensor(total)
    net = make_head(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(paired, 128, replace=len(paired) < 128)); loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval(); vi = torch.tensor(val)
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net, step + 1

def constant_dm_nll(paired, test):
    # reference: one alpha for every cell, fitted on the paired cells
    la = torch.zeros(11, requires_grad=True); opt = torch.optim.Adam([la], lr=0.05); C = torch.tensor(counts); N = torch.tensor(total); p = torch.tensor(paired)
    for _ in range(400):
        loss = -dm_logpmf(F.softplus(la + 1.0).expand(len(p), 11), C[p], N[p]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    t = torch.tensor(test)
    with torch.no_grad(): return -dm_logpmf(F.softplus(la + 1.0).expand(len(t), 11), C[t], N[t]).mean().item()

def own_prediction_score(alpha, N0=6.0):
    # log DM likelihood at the model's own expected counts N0 * alpha / A
    phat = alpha / alpha.sum(1, keepdim=True); return dm_logpmf(alpha, N0 * phat, torch.full((len(alpha),), N0)).numpy()
"""),
("code", """rows = []
for regime in ["block", "random"]:
    for n in [1000, "all"]:
        for fold in range(5):
            t0 = time.time(); test, train, val, rest, paired, mu, sd = split(regime, fold, n)
            Z = torch.tensor(np.clip((X - mu) / sd, -10, 10).astype(np.float32)); net, steps = train_dm(Z, paired, val, fold)
            ti = torch.tensor(test)
            with torch.no_grad():
                alpha = alpha_of(net(Z[ti])); pred = (alpha / alpha.sum(1, keepdim=True)).numpy(); nll = -dm_logpmf(alpha, torch.tensor(counts[test]), torch.tensor(total[test])).mean().item()
            y = comp[test]; nll_const = constant_dm_nll(paired, test)
            rows.append(dict(regime=regime, n=str(n), fold=fold, dm_r2=r2(y, pred), dm_fraction=r2(y, pred) / ceiling[regime], dm_spearman=spearman_mean(pred, y), dm_nll=nll, constant_dm_nll=nll_const, dm_steps=steps))
            print(regime, n, fold, "DM R2 %.3f fraction %.3f Spearman %.3f NLL %.3f (constant-alpha DM %.3f) | %.0fs" % (rows[-1]["dm_r2"], rows[-1]["dm_fraction"], rows[-1]["dm_spearman"], nll, nll_const, time.time() - t0), flush=True)
            if regime == "block":                                                    # per-cell scores for the abstention comparison (2c)
                with torch.no_grad():
                    a_val = alpha_of(net(Z[torch.tensor(val)])); Zs = torch.tensor(np.clip((Xs - mu) / sd, -10, 10).astype(np.float32)); a_sc = alpha_of(net(Zs))
                    np.savez("cache_dm_block_%s_%d.npz" % (n, fold), test=test, dm_pred=pred, dm_ll_test=own_prediction_score(alpha), dm_ll_val=own_prediction_score(a_val), dm_ll_sc=own_prediction_score(a_sc))
res = pd.DataFrame(rows); res.to_csv("results_r2b_dm.csv", index=False)"""),
("code", """fm = pd.read_csv("results_r2_flow_vs_mlp.csv"); fm["n"] = fm.n.astype(str)
m = res.merge(fm, on=["regime", "n", "fold"])
cols = ["mlp_fraction", "flow_fraction", "dm_fraction", "mlp_r2", "flow_r2", "dm_r2", "mlp_spearman", "flow_spearman", "dm_spearman", "dm_nll", "constant_dm_nll", "flow_nll", "gaussian_nll"]
tab = m.groupby(["regime", "n"])[cols].agg(["mean", "std"]).round(3); print(tab.T.to_string())
m.to_csv("results_r2b_vs_mlp_flow.csv", index=False)"""),
("md", """Block and random holdout, mean over five folds, same folds and paired draws for the three models. `dm_nll` is the held-out Dirichlet-multinomial NLL (nats per cell, lower is better) against the constant-alpha reference; `flow_nll` and `gaussian_nll` are ALR-space densities and are not comparable with the DM NLL. Compare R2, fraction and Spearman across the three models, and NLL only within a model family."""),
]
build("step9_r2b_dm.ipynb", cells)
