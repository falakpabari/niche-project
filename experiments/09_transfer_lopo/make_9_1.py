from nbtools import build
cells = [
("md", """# STEP 9.1: joint matching with hidden pairs

Same MLP as 8.2 (Xenium inputs, softmax over 11 composition types), same folds, same ceilings. The loss changes from matching p(c | subtype) to matching the **joint** law of (x, c):

MMD between a batch of model pairs **[x, f(x)]** and a batch of true pairs **[x, c]** drawn from **different** training cells. Here x is the expression reduced to 50 principal components (fit on the training cells), and c is the measured composition. No cell is ever matched to its own c.

Block scaling: each block is divided by the square root of its mean squared pairwise distance among training cells, so that every block contributes about 1 to the squared kernel distance and neither x nor c dominates. The scale constants are printed below. The kernel is a sum of four RBF bandwidths relative to the resulting joint scale.

Variants: **pca** (x = 50 PCs) and **subtype** (x replaced by the subtype one-hot; this should behave like 8.2, as a sanity check). Five repeats, block and random holdout."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; comp = D["composition"].astype(np.float32); subtype = D["meta"].subtype.values
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}
subtypes = sorted(set(subtype)); onehot = np.stack([(subtype == s) for s in subtypes], 1).astype(np.float32)

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def mean_sq_dist(a):
    # mean squared pairwise distance of the rows = 2 x total variance
    return 2 * a.var(0).sum()

def mmd2(a, b, bandwidths):
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_net():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def train_joint(regime, rep, variant, max_steps=4000, lr=3e-4, batch=512, verbose=False):
    test = holdout[regime][:, rep]; train = np.where(~test)[0]; test = np.where(test)[0]
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Zn = np.clip((X - mu) / sd, -10, 10).astype(np.float32); Z = torch.tensor(Zn); C = torch.tensor(comp)
    rng = np.random.default_rng(rep); torch.manual_seed(rep)
    order = rng.permutation(train); n_val = len(train) // 10; val, fit = order[:n_val], order[n_val:]
    # the x block of the kernel
    if variant == "pca":
        pca = PCA(50, random_state=0).fit(Zn[fit]); xb = pca.transform(Zn).astype(np.float32)
    else:
        xb = onehot
    s_x = 1 / np.sqrt(mean_sq_dist(xb[fit])); s_c = 1 / np.sqrt(mean_sq_dist(comp[fit]))
    XB = torch.tensor(xb * s_x); scale_c = float(s_c)
    bandwidths = tuple(np.sqrt(2) * np.array([0.25, 0.5, 1.0, 2.0]))             # joint squared distances average about 2

    def loss_on(idx_pool):
        p = rng.permutation(idx_pool); n = min(batch, len(p) // 2); a, b = p[:n], p[n:2 * n]      # two disjoint sets of cells
        joint_model = torch.cat([XB[a], F.softmax(net(Z[a]), 1) * scale_c], 1)                      # [x, f(x)] of cells a
        joint_true = torch.cat([XB[b], C[b] * scale_c], 1)                                          # [x, c] of different cells b
        return mmd2(joint_model, joint_true, bandwidths)

    net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); loss = loss_on(fit); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 100 == 0:
            net.eval()
            with torch.no_grad(): v = np.mean([loss_on(val).item() for _ in range(5)])
            if verbose: print(step + 1, round(loss.item(), 5), round(float(v), 5))
            if v < best - 1e-6: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 5: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): pred = F.softmax(net(Z[test]), 1).numpy()
    y = comp[test]
    corr = np.nanmean([np.corrcoef(pred[:, j], y[:, j])[0, 1] for j in range(11) if pred[:, j].std() > 1e-6 and y[:, j].std() > 1e-6])
    sse = 0.0
    for j in range(11):                                                      # oracle rescaling per dimension (upper bound only)
        A = np.c_[np.ones(len(test)), pred[:, j]]; coef = np.linalg.lstsq(A, y[:, j], rcond=None)[0]; sse += ((y[:, j] - A @ coef) ** 2).sum()
    r2_up = 1 - sse / ((y - y.mean(0)) ** 2).sum()
    return dict(r2=r2(y, pred), fraction=r2(y, pred) / ceiling[regime], mean_corr=corr, fraction_rescaled_upper_bound=r2_up / ceiling[regime], steps=step + 1,
                scale_x=float(s_x), scale_c=float(s_c), mean_sq_dist_x=float(mean_sq_dist(xb[fit])), mean_sq_dist_c=float(mean_sq_dist(comp[fit])))
"""),
("code", """rows = []
for variant in ["pca", "subtype"]:
    for regime in ["block", "random"]:
        for rep in range(5):
            t0 = time.time(); out = train_joint(regime, rep, variant)
            rows.append(dict(variant=variant, regime=regime, repeat=rep, **out))
            print(variant, regime, rep, "R2 %.3f  fraction %.3f  corr %.3f  steps %d  %.0fs" % (out["r2"], out["fraction"], out["mean_corr"], out["steps"], time.time() - t0))
res = pd.DataFrame(rows); res.to_csv("results_9_1_joint.csv", index=False)
print()
print("scale constants (rep 0, block): x block (pca) mean squared distance %.2f -> multiplied by %.3f; c block mean squared distance %.4f -> multiplied by %.2f" % (
    res[(res.variant == "pca") & (res.regime == "block") & (res.repeat == 0)].mean_sq_dist_x.iloc[0], res[(res.variant == "pca") & (res.regime == "block") & (res.repeat == 0)].scale_x.iloc[0],
    res[(res.variant == "pca") & (res.regime == "block") & (res.repeat == 0)].mean_sq_dist_c.iloc[0], res[(res.variant == "pca") & (res.regime == "block") & (res.repeat == 0)].scale_c.iloc[0]))"""),
("code", """f81 = pd.read_csv("../08_supervision/results_8_1_floor.csv").groupby("regime").fraction.mean()
h82 = pd.read_csv("../08_supervision/results_8_2_hidden_pairs.csv"); s82 = h82[h82.version == "stratified"].groupby("regime")[["fraction", "mean_corr"]].mean()
paired = {r: D["baselines"]["regimes"][r]["encoder"]["summary_composition"]["fraction_mean"] for r in ["block", "random"]}
summ = res.groupby(["variant", "regime"])[["r2", "fraction", "mean_corr", "fraction_rescaled_upper_bound"]].agg(["mean", "std"]).round(3)
print(summ.to_string()); print()
for regime in ["block", "random"]:
    print(regime, "floor %.3f | 8.2 stratified %.3f | 9.1 joint (pca) %.3f | 9.1 subtype one-hot %.3f | paired encoder %.3f" % (f81[regime], s82.loc[regime, "fraction"], res[(res.variant == "pca") & (res.regime == regime)].fraction.mean(), res[(res.variant == "subtype") & (res.regime == regime)].fraction.mean(), paired[regime]))
gain = res[(res.variant == "pca") & (res.regime == "block")].fraction.mean() - f81["block"]
print(); print("GATE B: joint (pca) minus floor on block holdout = %+.3f of the ceiling (needs at least +0.10) -> %s" % (gain, "PASSED" if gain >= 0.10 else "FAILED"))"""),
("md", """## Reading

The subtype one-hot variant is the sanity check: with x reduced to the subtype, the joint loss can only match composition distributions per subtype again, so it should land near 8.2 (about -175 percent of the ceiling on block holdout, correlation about 0.12). The pca variant is the test of whether adding the expression to the kernel pins down which cell gets which composition. The mean per-cell correlation is the direct measure of per-cell information."""),
]
build("step9_1_joint.ipynb", cells)
