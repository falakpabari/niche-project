from nbtools import build
cells = [
("md", """# STEP 8.2: hidden-pairs test, Xenium only

Question: if no cell is ever matched to its own target, can a model that only sees the **distribution** of compositions within each subtype learn a per-cell predictor?

Model: MLP from the 347 genes to 11 composition values (softmax). Loss: for each minibatch, the MMD (RBF kernel, four bandwidths) between the model's predicted compositions of a batch of training cells and the **true compositions of different training cells of the same subtype**. The two sets of cells are disjoint in every step, so a cell's own measured composition never enters its prediction's loss.

Two versions: **stratified** (MMD within subtype) and **unstratified** (MMD over all cells, no subtype). Scored per cell on the held-out Xenium cells, whose pairs the model never saw. Five repeats, block and random holdout, the same folds as the paired encoder."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]                                   # log-normalized expression, 347 genes
comp = D["composition"].astype(np.float32)      # measured neighbor-type composition (11 types)
subtype = D["meta"].subtype.values
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def mmd2(a, b, bandwidths=(0.1, 0.2, 0.4, 0.8)):
    # biased MMD^2 with a sum of RBF kernels
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_net():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
"""),
("code", """def train_and_score(regime, rep, stratified, max_steps=4000, lr=3e-4):
    test = holdout[regime][:, rep]; train = np.where(~test)[0]; test = np.where(test)[0]
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = torch.tensor(np.clip((X - mu) / sd, -10, 10).astype(np.float32)); C = torch.tensor(comp)
    rng = np.random.default_rng(rep); torch.manual_seed(rep)
    order = rng.permutation(train); n_val = len(train) // 10; val, fit = order[:n_val], order[n_val:]
    # cells of each subtype (only subtypes with enough cells)
    names = [s for s in np.unique(subtype[fit]) if (subtype[fit] == s).sum() >= 30]
    pool = {s: fit[subtype[fit] == s] for s in names}
    val_pool = {s: val[subtype[val] == s] for s in names if (subtype[val] == s).sum() >= 20}
    prob = np.array([len(pool[s]) ** 0.5 for s in names]); prob /= prob.sum()

    def loss_on(pools, keys, p, n_sub=4):
        if not stratified:                       # one MMD over all cells, no subtype
            idx = rng.permutation(np.concatenate(list(pools.values()))); n = min(256, len(idx) // 2)
            return mmd2(F.softmax(net(Z[idx[:n]]), 1), C[idx[n:2 * n]])
        total = 0.0
        for s in rng.choice(keys, n_sub, p=p):    # a few subtypes per step
            idx = rng.permutation(pools[s]); n = min(64, len(idx) // 2)
            # inputs from one half of the subtype's cells, target compositions from the other half
            total = total + mmd2(F.softmax(net(Z[idx[:n]]), 1), C[idx[n:2 * n]]) / n_sub
        return total

    net = make_net(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); loss = loss_on(pool, names, prob); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 100 == 0:                # early stopping on the same distribution loss, on held-out training cells
            net.eval()
            with torch.no_grad():
                if stratified:
                    vk = list(val_pool); v = np.mean([loss_on(val_pool, vk, np.ones(len(vk)) / len(vk)).item() for _ in range(5)])
                else:
                    v = np.mean([loss_on({"all": val}, ["all"], np.ones(1)).item() for _ in range(5)])
            if v < best - 1e-6: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 5: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): pred = F.softmax(net(Z[test]), 1).numpy()
    corr = np.nanmean([np.corrcoef(pred[:, j], comp[test][:, j])[0, 1] for j in range(11) if pred[:, j].std() > 1e-6 and comp[test][:, j].std() > 1e-6])
    # upper bound: best per-dimension affine rescaling of the predictions, fitted on the held-out truth (not a usable model, only shows how much per-cell signal there is)
    y = comp[test]; sse = 0.0
    for j in range(11):
        A = np.c_[np.ones(len(test)), pred[:, j]]; coef = np.linalg.lstsq(A, y[:, j], rcond=None)[0]; sse += ((y[:, j] - A @ coef) ** 2).sum()
    r2_oracle = 1 - sse / ((y - y.mean(0)) ** 2).sum()
    return dict(r2=r2(comp[test], pred), fraction=r2(comp[test], pred) / ceiling[regime], mean_corr=corr, r2_rescaled_upper_bound=r2_oracle, fraction_rescaled_upper_bound=r2_oracle / ceiling[regime], steps=step + 1)
"""),
("md", """Five repeats, block and random holdout, both versions (20 trainings)."""),
("code", """rows = []
for stratified in [True, False]:
    for regime in ["block", "random"]:
        for rep in range(5):
            t0 = time.time(); out = train_and_score(regime, rep, stratified)
            rows.append(dict(version="stratified" if stratified else "unstratified", regime=regime, repeat=rep, **out))
            print(rows[-1]["version"], regime, rep, "R2 %.3f  fraction %.3f  corr %.3f  steps %d  %.0fs" % (out["r2"], out["fraction"], out["mean_corr"], out["steps"], time.time() - t0))
res = pd.DataFrame(rows); res.to_csv("results_8_2_hidden_pairs.csv", index=False)"""),
("code", """floor = pd.read_csv("results_8_1_floor.csv").groupby("regime").fraction.mean()
paired = {r: D["baselines"]["regimes"][r]["encoder"]["summary_composition"]["fraction_mean"] for r in ["block", "random"]}
summ = res.groupby(["version", "regime"])[["r2", "fraction", "mean_corr", "fraction_rescaled_upper_bound"]].agg(["mean", "std"]).round(3)
print(summ.to_string())
print()
for regime in ["block", "random"]:
    print(regime, "floor %.3f   stratified %.3f   unstratified %.3f   paired encoder %.3f" % (floor[regime], res[(res.version == "stratified") & (res.regime == regime)].fraction.mean(), res[(res.version == "unstratified") & (res.regime == regime)].fraction.mean(), paired[regime]))
gain = res[(res.version == "stratified") & (res.regime == "block")].fraction.mean() - floor["block"]
print()
print("GATE A: stratified minus floor on block holdout = %+.3f of the ceiling (needs at least +0.10) -> %s" % (gain, "PASSED" if gain >= 0.10 else "FAILED"))"""),
("md", """## Reading

R2 is computed against each cell's own measured composition. A model that matched each subtype's composition distribution perfectly but had no link between a cell's expression and its own composition would score an R2 of about -1, because its squared error is the sum of the true variance and its own variance. The numbers above are in that range. The mean per-dimension correlation between predicted and measured composition is the direct measure of per-cell information: about 0.12 with stratification and about 0 without it, so stratification does add something. `fraction_rescaled_upper_bound` is the fraction of the ceiling the predictions would reach if each dimension were rescaled using the held-out truth (an oracle, not a usable model); it is the most this correlation could give, and it is still a few percent of the ceiling, against 83 percent for the paired encoder. Matching distributions inside a subtype does not, by itself, tell a model which cell gets which composition."""),
]
build("step8_2_hidden_pairs.ipynb", cells)
