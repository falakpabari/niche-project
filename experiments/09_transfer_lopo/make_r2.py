from nbtools import build
cells = [
("md", """# STEP 9 rung 2: paired conditional flow over composition, and abstention

**Model.** A conditional normalizing flow over composition (zuko, neural spline flow, 5 transforms, 8 bins, 128-128 hidden units). Composition is mapped to R^10 by an additive log-ratio (ALR) transform with a pseudocount of 0.01 (many compositions contain exact zeros), reference type = myeloid; the ALR values are standardized with the training mean and s.d. The conditioner is a small MLP on the z-scored expression (347 to 128 to 32) whose output is the flow's context. Trained by **maximum likelihood on paired cells** at n = 1000 and n = all, five repeats, block and random holdout. The paired draws, folds and the 1,000-cell labeled validation set are the same as in 9.2.

**Posterior mean.** 64 samples per held-out cell, mapped back to composition, averaged. **Held-out NLL** is in ALR units (nats per cell, with the standardization's log-determinant added back); because several composition types are zero in most cells, their ALR values are nearly constant and the NLL is dominated by them, so use it to compare models, not as an absolute. A Gaussian fitted to the same paired cells is the reference NLL.

**Comparator.** The MLP of 9.2 (softmax output, per-cell MSE) trained at the same n on the same paired cells.

**Abstention.** Label-free score: the flow's log density at its own posterior mean, log p(ALR(c_hat) | x); high = confident. The reference is the STEP7 hidden-space density score: mean distance to the 15 nearest training cells in the MLP's hidden layer (labels not used). Both scores rank the same held-out cells, and the predictor is the same (the flow's posterior mean), so only the choice of which cells to keep differs. Selective R2 of the retained cells = 1 - SSE / SST over the retained cells, with SST measured from the global held-out mean, so it is comparable across fractions. Flag analysis as in STEP7: the threshold flags 10 percent of in-distribution Xenium (the 1,000 validation cells), and the flagged share is measured on the held-out Xenium blocks and on the SNU21 scRNA cells (standardized with the Xenium training statistics, as in STEP7).

**Gate 2.** The likelihood score is at least as selective as the density score at 70 and 90 percent retained."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import zuko
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, multivariate_normal
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; Xs = D["scrna_expr"]; comp = D["composition"].astype(np.float32)
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}
EPS, REF = 0.01, 6                                            # pseudocount, reference type (myeloid)

def to_alr(c):
    cp = (c + EPS) / (1 + 11 * EPS); return np.log(np.delete(cp, REF, 1)) - np.log(cp[:, [REF]])

def from_alr(a):
    full = np.insert(a, REF, 0.0, axis=1); e = np.exp(full - full.max(1, keepdims=True)); return e / e.sum(1, keepdims=True) * (1 + 11 * EPS) - EPS

def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(p, y):
    return float(np.nanmean([spearmanr(p[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

class CondFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(347, 128), nn.ReLU(), nn.Linear(128, 32))         # conditioner MLP on expression
        self.flow = zuko.flows.NSF(features=10, context=32, transforms=5, hidden_features=(128, 128), bins=8)
    def dist(self, x):
        return self.flow(self.embed(x))

def make_mlp():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def split(regime, fold, n):
    test = np.where(holdout[regime][:, fold])[0]; train = np.where(~holdout[regime][:, fold])[0]
    order = np.random.default_rng(1000 + fold).permutation(train); val, rest = order[:1000], order[1000:]
    paired = rest if n == "all" else np.random.default_rng(100 * fold + n).choice(rest, n, replace=False)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    return test, train, val, rest, paired, mu, sd

def train_flow(Z, A_std, paired, val, fold, max_steps=4000, lr=1e-3):
    torch.manual_seed(fold); rng = np.random.default_rng(fold); m = CondFlow(); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    best, state, bad = 1e9, None, 0
    for step in range(max_steps):
        m.train(); b = rng.choice(paired, 256, replace=len(paired) < 256); loss = -m.dist(Z[b]).log_prob(A_std[b]).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if (step + 1) % 50 == 0:
            m.eval()
            with torch.no_grad(): v = -m.dist(Z[val]).log_prob(A_std[val]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 8: break
    m.load_state_dict(state); m.eval(); return m, step + 1

def train_mlp(Z, paired, val, fold, max_steps=3000, lr=5e-4):
    # the paired MLP of 9.2
    torch.manual_seed(fold); rng = np.random.default_rng(fold); C = torch.tensor(comp); var_c = float(comp[paired].var(0).sum()); net = make_mlp(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = -1e9, None, 0
    for step in range(max_steps):
        net.train(); b = rng.choice(paired, 128, replace=len(paired) < 128); loss = ((F.softmax(net(Z[b]), 1) - C[b]) ** 2).sum(1).mean() / var_c
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = r2(comp[val], F.softmax(net(Z[val]), 1).numpy())
            if v > best + 1e-5: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net

def flow_predict(m, Zx, am, asd, n_samples=64):
    with torch.no_grad():
        d = m.dist(Zx); s = d.sample((n_samples,)).numpy() * asd + am
        chat = np.mean([from_alr(s[i]) for i in range(n_samples)], 0)                         # posterior mean in composition space
        a_hat = ((to_alr(np.clip(chat, 0, None)) - am) / asd).astype(np.float32)
        ll = d.log_prob(torch.tensor(a_hat)).numpy()                                         # label-free score: log density at the model's own prediction
    return chat, ll
"""),
("code", """rows, abst_rows, flag_rows = [], [], []; store = {}
fracs = np.arange(0.1, 1.01, 0.1)
def selective_r2(y, p, order):
    # order: indices from most to least confident; R2 of the retained cells relative to the global held-out mean
    ybar = y.mean(0); out = []
    for f in fracs:
        k = max(int(round(f * len(y))), 2); idx = order[:k]; out.append(1 - ((y[idx] - p[idx]) ** 2).sum() / ((y[idx] - ybar) ** 2).sum())
    return np.array(out)

for regime in ["block", "random"]:
    for n in [1000, "all"]:
        for fold in range(5):
            t0 = time.time(); test, train, val, rest, paired, mu, sd = split(regime, fold, n); y = comp[test]
            Z = torch.tensor(np.clip((X - mu) / sd, -10, 10).astype(np.float32)); A = to_alr(comp); am, asd = A[paired].mean(0), A[paired].std(0) + 1e-6; A_std = torch.tensor(((A - am) / asd).astype(np.float32))
            flow, steps = train_flow(Z, A_std, paired, val, fold); chat, ll_test = flow_predict(flow, Z[test], am, asd)
            with torch.no_grad(): nll = -flow.dist(Z[test]).log_prob(A_std[test]).mean().item() + np.log(asd).sum()
            g = multivariate_normal(A[paired].mean(0), np.cov(A[paired].T) + 1e-6 * np.eye(10)); nll_gauss = -g.logpdf(A[test]).mean()
            mlp = train_mlp(Z, paired, val, fold)
            with torch.no_grad(): pm = F.softmax(mlp(Z[test]), 1).numpy()
            n_label = n if n != "all" else int(len(paired))
            rows.append(dict(regime=regime, n=str(n), fold=fold, n_paired=len(paired), flow_r2=r2(y, chat), flow_fraction=r2(y, chat) / ceiling[regime], flow_spearman=spearman_mean(chat, y), flow_nll=nll, gaussian_nll=nll_gauss,
                             mlp_r2=r2(y, pm), mlp_fraction=r2(y, pm) / ceiling[regime], mlp_spearman=spearman_mean(pm, y), flow_steps=steps))
            print(regime, n, fold, "flow R2 %.3f fraction %.3f Spearman %.3f NLL %.2f (Gaussian %.2f) | MLP fraction %.3f Spearman %.3f | %.0fs" % (rows[-1]["flow_r2"], rows[-1]["flow_fraction"], rows[-1]["flow_spearman"], nll, nll_gauss, rows[-1]["mlp_fraction"], rows[-1]["mlp_spearman"], time.time() - t0), flush=True)
            if regime == "block":
                # abstention: likelihood score against the hidden-space density score (same predictor, the flow posterior mean)
                H = lambda Zx: mlp[:5](Zx).detach().numpy()
                nbrs = NearestNeighbors(n_neighbors=15).fit(H(Z[train]))
                dist = lambda Zx: nbrs.kneighbors(H(Zx))[0].mean(1)
                Zs = torch.tensor(np.clip((Xs - mu) / sd, -10, 10).astype(np.float32))
                d_test, d_val, d_sc = dist(Z[test]), dist(Z[val]), dist(Zs)
                _, ll_val = flow_predict(flow, Z[val], am, asd); chat_sc, ll_sc = flow_predict(flow, Zs, am, asd)
                err = ((y - chat) ** 2).sum(1)
                orders = {"likelihood": np.argsort(-ll_test), "density": np.argsort(d_test), "oracle (by true error)": np.argsort(err), "random": np.random.default_rng(fold).permutation(len(y))}
                for name, order in orders.items():
                    for f, v in zip(fracs, selective_r2(y, chat, order)): abst_rows.append(dict(n=str(n), fold=fold, score=name, retained=round(float(f), 2), selective_r2=v))
                np.savez("cache_r2_block_%s_%d.npz" % (n, fold), test=test, val=val, y=y, chat=chat, mlp_pred=pm, ll_test=ll_test, ll_val=ll_val, ll_sc=ll_sc, d_test=d_test, d_val=d_val, d_sc=d_sc, chat_sc=chat_sc)
                t_ll = np.percentile(-ll_val, 90); t_d = np.percentile(d_val, 90)                                   # flags 10 percent of the in-distribution validation cells
                flag_rows.append(dict(n=str(n), fold=fold, score="likelihood", flag_val=0.10, flag_heldout_xenium=float((-ll_test > t_ll).mean()), flag_scrna=float((-ll_sc > t_ll).mean())))
                flag_rows.append(dict(n=str(n), fold=fold, score="density", flag_val=0.10, flag_heldout_xenium=float((d_test > t_d).mean()), flag_scrna=float((d_sc > t_d).mean())))
pd.DataFrame(rows).to_csv("results_r2_flow_vs_mlp.csv", index=False); pd.DataFrame(abst_rows).to_csv("results_r2_abstention.csv", index=False); pd.DataFrame(flag_rows).to_csv("results_r2_flags.csv", index=False)"""),
("code", """res = pd.DataFrame(rows)
cols = ["flow_r2", "flow_fraction", "flow_spearman", "flow_nll", "gaussian_nll", "mlp_r2", "mlp_fraction", "mlp_spearman"]
print(res.groupby(["regime", "n"])[cols].agg(["mean", "std"]).round(3).T.to_string())"""),
("md", """Block and random holdout, mean over five folds. `flow_*` is the posterior mean of the flow; `mlp_*` is the 9.2 MLP at the same n. NLL is in ALR units, lower is better; `gaussian_nll` is the reference."""),
("code", """ab = pd.DataFrame(abst_rows); fl = pd.DataFrame(flag_rows)
sel = ab.groupby(["n", "score", "retained"]).selective_r2.mean().unstack("retained").round(3); print("selective R2 of retained cells (block holdout, flow posterior mean), by fraction retained:"); print(sel.to_string()); print()
print("flag analysis (threshold flags 10 percent of in-distribution validation cells), mean over folds:"); print(fl.groupby(["n", "score"])[["flag_val", "flag_heldout_xenium", "flag_scrna"]].mean().round(3).to_string()); print()
for n in ["1000", "all"]:
    s = ab[ab.n == n].groupby(["score", "retained"]).selective_r2.mean()
    for f in [0.7, 0.9]:
        print("n = %s, retained %.0f%%: likelihood %.3f, density %.3f, oracle %.3f, all cells %.3f" % (n, 100 * f, s[("likelihood", f)], s[("density", f)], s[("oracle (by true error)", f)], s[("likelihood", 1.0)]))
    ok = all(s[("likelihood", f)] >= s[("density", f)] for f in [0.7, 0.9]); print("  Gate 2 for n = %s: %s" % (n, "PASSED" if ok else "FAILED")); print()"""),
("code", """fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, n in zip(axes, ["all", "1000"]):
    s = ab[ab.n == n].groupby(["score", "retained"]).selective_r2.agg(["mean", "std"])
    for name, color, ls in [("likelihood", "tab:red", "-"), ("density", "tab:blue", "-"), ("oracle (by true error)", "0.5", "--"), ("random", "0.7", ":")]:
        g = s.loc[name]; ax.errorbar(g.index, g["mean"], g["std"], label=name, color=color, ls=ls, marker="o", ms=3, capsize=2)
    ax.set_xlabel("fraction of held-out cells retained"); ax.set_title("n = %s paired cells, block holdout" % n, fontsize=10); ax.invert_xaxis()
axes[0].set_ylabel("R2 of the retained cells (flow posterior mean)"); axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("fig_r2_selective.png", dpi=150); plt.close(fig); print("saved fig_r2_selective.png")"""),
]
build("step9_r2_flow.ipynb", cells)
