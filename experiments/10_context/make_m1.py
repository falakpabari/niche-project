from nbtools import build
cells = [
("md", """# STEP 10, M1: multinomial head against MSE and DM

**Question.** Is the Dirichlet-multinomial (DM) head just a multinomial with extra machinery? The **multinomial head** is the same MLP (347-256-128-11), softmax output p(x), trained with the **negative multinomial log-likelihood of the observed neighbor counts**, -sum_j n_j log p_j (the constant log multinomial coefficient is dropped for training and added back for the reported NLL). Same data (SNU21), folds, paired draws (n = 1000 and n = all), 1,000-cell labeled validation set with early stopping on the validation NLL, block and random holdout, five repeats, as STEP9 rungs 2 and 2b. The MSE MLP numbers come from `experiments/09_transfer_lopo/results_r2_flow_vs_mlp.csv`, the DM numbers are **retrained here with identical code** (so the concentrations can be read; the check against `experiments/09_transfer_lopo/results_r2b_dm.csv` is printed).

**Concentration sums.** For the fitted DM, A = sum of alpha_j for each held-out cell. With N labeled neighbors, the DM variance of a count exceeds the multinomial's by the factor (N + A)/(1 + A); at the typical N0 = 6 a median A of 100 gives 1.05, a collapse to the multinomial; A near 3 gives 2.3, real overdispersion. Reported: median and quartiles of A over held-out cells and the overdispersion factor at N0 = 6.

**Abstention test.** Label-free score = log likelihood of the model at its own expected counts N0 * p_hat (N0 = 6): for the DM the log DM pmf (as in 2b/2c), for the multinomial the log multinomial pmf (depends only on how peaked p_hat is). Low score = abstain. Compared two ways, block holdout, 10 paired (n, fold) settings: (1) with the **same predictor** (the MSE MLP's predictions from the 2c cache) ordered by each score, selective R2 of the retained cells at 70% and 90% retained (SST from the global held-out mean, as in 2c); (2) each model's **own predictions** ordered by its own score; plus the Spearman correlation between the score and the per-cell squared error of the MLP, and the share of cells flagged on the held-out blocks and on the SNU21 scRNA cells at the threshold that flags 10% of the 1,000 validation cells."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(4)
D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; Xs = D["scrna_expr"]; comp = D["composition"].astype(np.float32)
counts = np.load("../../notebook_data/snu21/xenium_neighbor_counts.npy").astype(np.float32); total = counts.sum(1)
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
def spearman_mean(p, y): return float(np.nanmean([spearmanr(p[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))
def dm_logpmf(alpha, n, N):
    A = alpha.sum(1); return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))
def mult_logpmf(p, n, N):
    return torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + (n * torch.log(p.clamp_min(1e-12))).sum(1)
def make_head(): return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
alpha_of = lambda out: F.softplus(out) + 1e-4
def split(regime, fold, n):
    test = np.where(holdout[regime][:, fold])[0]; train = np.where(~holdout[regime][:, fold])[0]; order = np.random.default_rng(1000 + fold).permutation(train); val, rest = order[:1000], order[1000:]
    paired = rest if n == "all" else np.random.default_rng(100 * fold + n).choice(rest, n, replace = False); return test, train, val, rest, paired, X[train].mean(0), X[train].std(0) + 1e-6
def train_head(Z, paired, val, fold, kind, max_steps = 4000, lr = 5e-4):
    torch.manual_seed(fold); rng = np.random.default_rng(fold); C = torch.tensor(counts); N = torch.tensor(total); net = make_head(); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0
    nll = (lambda out, c, n_: -dm_logpmf(alpha_of(out), c, n_)) if kind == "dm" else (lambda out, c, n_: -(c * F.log_softmax(out, 1)).sum(1))
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(paired, 128, replace = len(paired) < 128)); loss = nll(net(Z[b]), C[b], N[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval(); vi = torch.tensor(val)
            with torch.no_grad(): v = nll(net(Z[vi]), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net, step + 1
def own_dm(alpha, N0 = 6.0): p = alpha / alpha.sum(1, keepdim = True); return dm_logpmf(alpha, N0 * p, torch.full((len(alpha),), N0)).numpy()
def own_mult(p, N0 = 6.0): return mult_logpmf(p, N0 * p, torch.full((len(p),), N0)).numpy()
def const_nll(paired, test, kind):
    C = torch.tensor(counts); N = torch.tensor(total); p_ = torch.tensor(paired); t = torch.tensor(test)
    if kind == "multinomial":
        pbar = (C[p_].sum(0) / C[p_].sum()); return -mult_logpmf(pbar.expand(len(t), 11), C[t], N[t]).mean().item()
    la = torch.zeros(11, requires_grad = True); opt = torch.optim.Adam([la], lr = 0.05)
    for _ in range(400): loss = -dm_logpmf(F.softplus(la + 1.0).expand(len(p_), 11), C[p_], N[p_]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return -dm_logpmf(F.softplus(la + 1.0).expand(len(t), 11), C[t], N[t]).mean().item()
rows = []; conc = []
for regime in ["block", "random"]:
    for n in [1000, "all"]:
        for fold in range(5):
            t0 = time.time(); test, train, val, rest, paired, mu, sd = split(regime, fold, n); Z = torch.tensor(np.clip((X - mu) / sd, -10, 10).astype(np.float32)); Zs = torch.tensor(np.clip((Xs - mu) / sd, -10, 10).astype(np.float32)); ti = torch.tensor(test); vi = torch.tensor(val); y = comp[test]; out = dict(regime = regime, n = str(n), fold = fold); cache = dict(test = test)
            for kind in ["dm", "multinomial"]:
                net, steps = train_head(Z, paired, val, fold, "dm" if kind == "dm" else "mult")
                with torch.no_grad():
                    if kind == "dm":
                        a = alpha_of(net(Z[ti])); pred = (a / a.sum(1, keepdim = True)).numpy(); nll = -dm_logpmf(a, torch.tensor(counts[test]), torch.tensor(total[test])).mean().item(); A = a.sum(1).numpy()
                        if regime == "block": cache.update(dm_pred = pred, dm_ll_test = own_dm(a), dm_ll_val = own_dm(alpha_of(net(Z[vi]))), dm_ll_sc = own_dm(alpha_of(net(Zs))))
                        conc.append(dict(regime = regime, n = str(n), fold = fold, A_median = float(np.median(A)), A_q25 = float(np.percentile(A, 25)), A_q75 = float(np.percentile(A, 75)), A_min = float(A.min()), share_A_gt_50 = float((A > 50).mean()), share_A_gt_100 = float((A > 100).mean()), overdispersion_N6_median = float(np.median((6 + A) / (1 + A))), overdispersion_N6_q25 = float(np.percentile((6 + A) / (1 + A), 25))))
                    else:
                        p = F.softmax(net(Z[ti]), 1); pred = p.numpy(); nll = -mult_logpmf(p, torch.tensor(counts[test]), torch.tensor(total[test])).mean().item()
                        if regime == "block": cache.update(mult_pred = pred, mult_ll_test = own_mult(p), mult_ll_val = own_mult(F.softmax(net(Z[vi]), 1)), mult_ll_sc = own_mult(F.softmax(net(Zs), 1)))
                out.update({kind + "_r2": r2(y, pred), kind + "_fraction": r2(y, pred) / ceiling[regime], kind + "_spearman": spearman_mean(pred, y), kind + "_nll": nll, kind + "_steps": steps, kind + "_const_nll": const_nll(paired, test, kind)})
            rows.append(out); print(regime, n, fold, "DM %.3f | multinomial %.3f | NLL DM %.3f multinomial %.3f | %.0fs" % (out["dm_fraction"], out["multinomial_fraction"], out["dm_nll"], out["multinomial_nll"], time.time() - t0), flush = True)
            if regime == "block": np.savez("cache_m1_block_%s_%d.npz" % (n, fold), **cache)
res = pd.DataFrame(rows); res.to_csv("results_m1.csv", index = False); pd.DataFrame(conc).to_csv("results_m1_concentration.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
mse = pd.read_csv("../09_transfer_lopo/results_r2_flow_vs_mlp.csv"); mse["n"] = mse.n.astype(str); old = pd.read_csv("../09_transfer_lopo/results_r2b_dm.csv"); old["n"] = old.n.astype(str)
m = res.merge(mse[["regime", "n", "fold", "mlp_r2", "mlp_fraction", "mlp_spearman"]], on = ["regime", "n", "fold"]).merge(old[["regime", "n", "fold", "dm_fraction", "dm_nll"]].rename(columns = {"dm_fraction": "dm_fraction_step9", "dm_nll": "dm_nll_step9"}), on = ["regime", "n", "fold"]); m.to_csv("results_m1_merged.csv", index = False)
print("check: retrained DM against the stored STEP9 DM (mean abs difference in fraction of ceiling, NLL):", round((m.dm_fraction - m.dm_fraction_step9).abs().mean(), 4), round((m.dm_nll - m.dm_nll_step9).abs().mean(), 4)); print()
cols = ["mlp_fraction", "dm_fraction", "multinomial_fraction", "mlp_spearman", "dm_spearman", "multinomial_spearman", "dm_nll", "multinomial_nll", "dm_const_nll", "multinomial_const_nll"]
T = m.groupby(["regime", "n"])[cols].mean(); T.to_csv("results_m1_table.csv"); print("mean over five folds (fraction = R2 / ceiling; NLL in nats per cell, lower is better; const = a constant model fitted on the same paired cells):"); print(T.round(3).T.to_string()); print()
print("paired difference multinomial - DM in the fraction of ceiling (points), mean and sd over the five folds, and folds where the multinomial is higher:")
dd = (m.multinomial_fraction - m.dm_fraction).groupby([m.regime, m.n]); print(pd.DataFrame({"mean_points": 100 * dd.mean(), "sd_points": 100 * dd.std(), "folds_multinomial_higher": dd.apply(lambda s: int((s > 0).sum()))}).round(2).to_string()); print()
print("paired difference multinomial - DM in NLL (nats per cell; negative = multinomial better):"); dn = (m.multinomial_nll - m.dm_nll).groupby([m.regime, m.n]); print(pd.DataFrame({"mean": dn.mean(), "sd": dn.std()}).round(3).to_string())"""),
("code", """cc = pd.read_csv("results_m1_concentration.csv"); C = cc.groupby(["regime", "n"]).mean(numeric_only = True).drop(columns = "fold"); C.to_csv("results_m1_concentration_table.csv")
print("fitted DM concentration sum A over the held-out cells (mean over folds of per-fold statistics) and the overdispersion factor (N0 + A)/(1 + A) at N0 = 6:"); print(C.round(3).T.to_string())"""),
("code", """fracs = [0.7, 0.9]; rows_a = []; fl = []
def sel_r2(y, p, order, f):
    k = max(int(round(f * len(y))), 2); idx = order[:k]; return 1 - ((y[idx] - p[idx]) ** 2).sum() / ((y[idx] - y.mean(0)) ** 2).sum()
for n in ["1000", "all"]:
    for fold in range(5):
        a = np.load("../09_transfer_lopo/cache_r2_block_%s_%d.npz" % (n, fold)); b = np.load("cache_m1_block_%s_%d.npz" % (n, fold)); assert (a["test"] == b["test"]).all(); y = comp[a["test"]]; pm = a["mlp_pred"]; err = ((y - pm) ** 2).sum(1)
        for f in fracs:
            rec = dict(n = n, fold = fold, retained = f)
            for nm, ll in [("DM", b["dm_ll_test"]), ("multinomial", b["mult_ll_test"])]: rec["same predictor (MSE MLP), score " + nm] = sel_r2(y, pm, np.argsort(-ll), f)
            rec["oracle (MSE MLP)"] = sel_r2(y, pm, np.argsort(err), f); rec["random (MSE MLP)"] = sel_r2(y, pm, np.random.default_rng(fold).permutation(len(y)), f)
            rec["own predictions, DM"] = sel_r2(y, b["dm_pred"], np.argsort(-b["dm_ll_test"]), f); rec["own predictions, multinomial"] = sel_r2(y, b["mult_pred"], np.argsort(-b["mult_ll_test"]), f); rows_a.append(rec)
        rec = dict(n = n, fold = fold)
        for nm, k_ in [("DM", "dm"), ("multinomial", "mult")]:
            rec["spearman(-score, MLP squared error), " + nm] = float(spearmanr(-b[k_ + "_ll_test"], err).correlation); thr = np.percentile(-b[k_ + "_ll_val"], 90); rec["flag held-out Xenium, " + nm] = float((-b[k_ + "_ll_test"] > thr).mean()); rec["flag scRNA, " + nm] = float((-b[k_ + "_ll_sc"] > thr).mean())
        fl.append(rec)
SA = pd.DataFrame(rows_a); FL = pd.DataFrame(fl); SA.to_csv("results_m1_selective.csv", index = False); FL.to_csv("results_m1_flags.csv", index = False)
print("selective R2 of the retained cells (mean over five folds):"); print(SA.groupby(["n", "retained"]).mean(numeric_only = True).drop(columns = "fold").round(3).T.to_string()); print()
print("paired difference DM - multinomial in selective R2 (same predictor), mean (sd) over 5 folds and folds where DM is higher:")
for n in ["1000", "all"]:
    for f in fracs:
        s = SA[(SA.n == n) & (SA.retained == f)]; d = s["same predictor (MSE MLP), score DM"] - s["same predictor (MSE MLP), score multinomial"]; d2 = s["own predictions, DM"] - s["own predictions, multinomial"]
        print("n = %s, %d%% retained: same predictor %.4f (%.4f), DM higher in %d of 5 | own predictions %.4f (%.4f), DM higher in %d of 5" % (n, 100 * f, d.mean(), d.std(), (d > 0).sum(), d2.mean(), d2.std(), (d2 > 0).sum()))
print(); print("score vs error and flag rates (mean over folds):"); print(FL.groupby("n").mean(numeric_only = True).drop(columns = "fold").round(3).T.to_string())"""),
]
build("m1_multinomial_head.ipynb", cells)
