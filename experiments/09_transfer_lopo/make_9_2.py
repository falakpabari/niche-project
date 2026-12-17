from nbtools import build
cells = [
("md", """# STEP 9.2: learning curve, paired and semi-supervised

Question: how many Xenium cells with their measured composition does a model need, and does adding the unpaired joint-matching loss (9.1) on all the other training cells help?

- **(a) paired**: the MLP of 8.2 trained with per-cell MSE on n randomly drawn paired cells from the training blocks, n in {50, 200, 1000, 5000, 20000, all}. Scored on the held-out blocks of each of the five block folds.
- **(b) semi-supervised**: the same n paired cells with per-cell MSE, plus the 9.1 joint MMD loss (x = 50 PCs, c = composition, block scaling as in 9.1) on **all remaining training cells as unpaired**. At n = all there are no remaining cells, so (b) equals (a) and is not run. The weight of the MMD term is chosen from {1, 10, 100} on a validation split.

**Validation split (a disclosed choice).** A fixed set of 1,000 labeled cells from the training blocks is held out as validation for early stopping and for choosing the weight, in both curves. These labels are not counted in n, so for n below 1,000 the models get extra label information through model selection. Both curves share it, so their comparison is fair, but the absolute small-n values are optimistic."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; comp = D["composition"].astype(np.float32)
ceiling = D["ceiling"]["composition"]["block"]["mean"]; holdout = D["block_holdout"]

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def mean_sq_dist(a):
    return 2 * a.var(0).sum()

def mmd2(a, b, bandwidths):
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_net():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def run(fold, n, lam, max_steps=3000, lr=5e-4):
    # lam = 0: paired only. lam > 0: paired MSE + lam x joint MMD on the unpaired remainder of the training cells.
    test = np.where(holdout[:, fold])[0]; train = np.where(~holdout[:, fold])[0]
    rng = np.random.default_rng(fold); torch.manual_seed(fold)
    order = np.random.default_rng(1000 + fold).permutation(train); val, rest = order[:1000], order[1000:]       # same validation cells for every n and weight
    paired = rest if n == "all" else np.random.default_rng(100 * fold + (n if n != "all" else 0)).choice(rest, n, replace=False)
    unpaired = np.setdiff1d(rest, paired)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Zn = np.clip((X - mu) / sd, -10, 10).astype(np.float32); Z = torch.tensor(Zn); C = torch.tensor(comp)
    if lam > 0:
        pca = PCA(50, random_state=0).fit(Zn[rest]); xb = pca.transform(Zn).astype(np.float32)
        s_x = 1 / np.sqrt(mean_sq_dist(xb[rest])); s_c = 1 / np.sqrt(mean_sq_dist(comp[rest])); XB = torch.tensor(xb * s_x); scale_c = float(s_c)
        bandwidths = tuple(np.sqrt(2) * np.array([0.25, 0.5, 1.0, 2.0]))
    var_c = float(comp[rest].var(0).sum())                                           # to express the MSE relative to the composition variance
    net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = -1e9, None, 0
    for step in range(max_steps):
        net.train(); b = rng.choice(paired, 128, replace=len(paired) < 128)
        loss = ((F.softmax(net(Z[b]), 1) - C[b]) ** 2).sum(1).mean() / var_c           # paired term
        if lam > 0 and len(unpaired) >= 512:
            p = rng.permutation(unpaired)[:512]; a, c_ = p[:256], p[256:]               # two disjoint sets of unpaired cells
            loss = loss + lam * mmd2(torch.cat([XB[a], F.softmax(net(Z[a]), 1) * scale_c], 1), torch.cat([XB[c_], C[c_] * scale_c], 1), bandwidths)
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
    y = comp[test]; corr = np.nanmean([np.corrcoef(pred[:, j], y[:, j])[0, 1] for j in range(11) if pred[:, j].std() > 1e-6])
    return dict(fold=fold, n=len(paired), lam=lam, val_r2=best, r2=r2(y, pred), fraction=r2(y, pred) / ceiling, mean_corr=corr, steps=step + 1)
"""),
("code", """import os
ns = [50, 200, 1000, 5000, 20000, "all"]; weights = [1.0, 10.0, 100.0]
rows = []
for fold in (range(5) if not os.path.exists("results_9_2_learning_curve.csv") else []):    # the run takes about 30 minutes; if the CSV exists it is reloaded
    for n in ns:
        t0 = time.time(); r = run(fold, n, 0.0); r.update(method="paired"); rows.append(r)
        print("fold", fold, "n", r["n"], "paired      fraction %.3f corr %.3f  steps %d  %.0fs" % (r["fraction"], r["mean_corr"], r["steps"], time.time() - t0))
        if n == "all": continue
        cand = []
        for lam in weights:
            t0 = time.time(); c = run(fold, n, lam); c.update(method="semi_candidate"); rows.append(c); cand.append(c)
        best = max(cand, key=lambda c: c["val_r2"]); b = dict(best); b["method"] = "semi"; rows.append(b)
        print("fold", fold, "n", b["n"], "semi        fraction %.3f corr %.3f  weight %g (chosen on validation)" % (b["fraction"], b["mean_corr"], b["lam"]))
if rows: pd.DataFrame(rows).to_csv("results_9_2_learning_curve.csv", index=False)
res = pd.read_csv("results_9_2_learning_curve.csv")
# n = len(paired set): "all" differs by fold (the training blocks differ in size), so label it
res["n_label"] = res.n.map(lambda v: "all" if v > 20500 else int(v))
print(res[res.method.isin(["paired", "semi"])].sort_values(["fold", "n"])[["fold", "n_label", "method", "lam", "fraction", "mean_corr", "steps"]].round(3).to_string(index=False))"""),
("code", """cur = res[res.method.isin(["paired", "semi"])]
order_n = [50, 200, 1000, 5000, 20000, "all"]
tab = cur.groupby(["method", "n_label"]).fraction.agg(["mean", "std"]).round(3).unstack(0).reindex(order_n); print(tab.to_string())
paired_full = cur[(cur.method == "paired")].groupby("n_label").fraction.mean().reindex(order_n)
full = paired_full["all"]; reach = paired_full[paired_full >= 0.9 * full]
print("\\npaired value with all training cells: %.3f; 90 percent of it: %.3f" % (full, 0.9 * full))
print("smallest tested n at which the paired curve reaches 90 percent of the full-data value:", reach.index[0] if len(reach) else None, "(mean over 5 folds)")
sp = cur[cur.method == "semi"].set_index(["n_label", "fold"]).fraction; pp = cur[cur.method == "paired"].set_index(["n_label", "fold"]).fraction
print("\\nsemi-supervised minus paired, mean over folds and the number of folds (of 5) where semi is higher:")
for n in [50, 200, 1000, 5000, 20000]: d = sp.loc[n] - pp.loc[n]; print("  n = %6d: %+.3f  (%d of 5 folds)" % (n, d.mean(), int((d > 0).sum())))
print("chosen weights per n (grid 1, 10, 100):", cur[cur.method == "semi"].groupby("n_label").lam.agg(lambda s: sorted(set(s))).to_dict())"""),
("code", """f81 = pd.read_csv("../08_supervision/results_8_1_floor.csv"); floor = f81[f81.regime == "block"].fraction.mean()
fig, ax = plt.subplots(figsize=(7, 4.5))
for method, label, color in [("paired", "paired only", "tab:blue"), ("semi", "paired + joint MMD on unpaired cells", "tab:orange")]:
    g = cur[cur.method == method].groupby("n_label").fraction.agg(["mean", "std"]); g = g.reindex([v for v in order_n if v in g.index]); x = np.array([cur[cur.n_label == "all"].n.mean() if v == "all" else v for v in g.index], float)
    ax.errorbar(x * (1.04 if method == "semi" else 1.0), g["mean"], g["std"], marker="o", ms=4, capsize=3, label=label, color=color)
ax.axhline(floor, color="0.5", ls=":", label="floor (subtype mean)"); ax.axhline(0.9 * full, color="tab:blue", ls="--", lw=0.8, label="90% of paired full-data value")
ax.set_xscale("log"); ax.set_xlabel("number of paired training cells n (all = about %d, the training blocks of each fold)" % cur[cur.n_label == "all"].n.mean()); ax.set_ylabel("fraction of composition ceiling (block holdout)"); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("fig_9_2_curve.png", dpi=150); plt.close(fig); print("saved fig_9_2_curve.png")"""),
("md", """## Reading

Mean and s.d. over the five block folds. The validation labels (1,000 cells, shared by both curves) make small-n values optimistic. If the semi-supervised curve is not above the paired one, the unpaired joint loss adds nothing on top of the paired cells; if it is above at small n and the two meet at large n, the unpaired cells help where labels are scarce."""),
]
build("step9_2_learning_curve.ipynb", cells)
