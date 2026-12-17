from nbtools import build
cells = [
("md", """# STEP 9 rung 3: the production model, DM head plus MMD alignment to scRNA

The Dirichlet-multinomial head of 2b, trained on paired Xenium cells (n = 1000 and n = all) with the STEP6 domain term added: the MMD (multi-bandwidth RBF, features scaled by sqrt(d), as in STEP6) between the 128-dimensional hidden features of a batch of Xenium cells and of a batch of SNU21 scRNA cells (1,287 myeloid cells, standardized with the Xenium training statistics, as in STEP7). Loss = DM negative log-likelihood + lambda x MMD. lambda = 0 is the head without alignment (reproduces 2b), lambda = 1 is the STEP6 setting, lambda = 10 is a sensitivity check. Folds, paired draws and the 1,000-cell labeled validation set are as in 9.2 and 2b; early stopping on the validation DM NLL.

Reported: **(a)** held-out Xenium R2, fraction of the composition ceiling and Spearman with and without alignment (block and random), and a hidden-space domain AUC (how well a logistic regression separates held-out Xenium from scRNA in hidden space; 0.5 = aligned); **(b)** within-subtype and all-cell distance between the predicted scRNA compositions and the held-out Xenium compositions, STEP6 definition; **(c)** abstention with the DM log-likelihood score (the log DM likelihood at the model's own expected counts for N0 = 6): flag rate on held-out blocks and on scRNA at the threshold that flags 10 percent of the validation cells, and the subtype breakdown of flagged scRNA cells; **(d)** a conformal interval from the DM predictive variance, with coverage on held-out blocks. (b) to (d) use block holdout."""),
("code", """import sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
torch.set_num_threads(6)

D = load_snu21("../../notebook_data/snu21")
X = D["expr"]; Xs = D["scrna_expr"]; comp = D["composition"].astype(np.float32)
counts = np.load("../../notebook_data/snu21/xenium_neighbor_counts.npy").astype(np.float32); total = counts.sum(1)
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
sub_x = np.array([norm(s) for s in D["meta"].subtype]); sub_s = np.array([norm(s) for s in D["scrna_meta"].subtype])
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}; N0 = 6.0

def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(p, y):
    return float(np.nanmean([spearmanr(p[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def dm_logpmf(alpha, n, N):
    A = alpha.sum(1)
    return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))

def mmd_features(a, b, scales=(0.5, 1.0, 2.0, 4.0)):
    # the STEP6 term: multi-bandwidth RBF MMD^2 between hidden features, scaled by sqrt(d)
    d = a.shape[1]; a = a / d ** 0.5; b = b / d ** 0.5; x = torch.cat([a, b]); D2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-D2 / (2 * s * s)) for s in scales); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_head():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

alpha_of = lambda out: F.softplus(out) + 1e-4
hidden = lambda net, Zx: net[:5](Zx)                         # the 128-dim hidden layer

def agree(pred, ref, sub_p, sub_r):
    # STEP6 definition (as in 8.3): per-dimension 1-D Wasserstein distance over the reference s.d., averaged over dimensions;
    # matched-subtype version over subtypes in both (>= 20 reference and >= 10 predicted cells), weighted by predicted cell count
    sd = ref.std(0) + 1e-9; all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in range(pred.shape[1])])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]
    w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in range(pred.shape[1])] for t in ts])
    return float(all_cells), float((w[:, None] * per).sum(0).mean())
"""),
("code", """def split(regime, fold, n):
    test = np.where(holdout[regime][:, fold])[0]; train = np.where(~holdout[regime][:, fold])[0]
    order = np.random.default_rng(1000 + fold).permutation(train); val, rest = order[:1000], order[1000:]
    paired = rest if n == "all" else np.random.default_rng(100 * fold + n).choice(rest, n, replace=False)
    return test, train, val, rest, paired, X[train].mean(0), X[train].std(0) + 1e-6

def train_dm_aligned(Z, Zs, paired, val, fold, lam, max_steps=4000, lr=5e-4):
    torch.manual_seed(fold); rng = np.random.default_rng(fold); C = torch.tensor(counts); N = torch.tensor(total)
    net = make_head(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(paired, 128, replace=len(paired) < 128)); loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean()
        if lam > 0:
            bs = torch.tensor(rng.integers(0, len(Zs), 128)); loss = loss + lam * mmd_features(hidden(net, Z[b]), hidden(net, Zs[bs]))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval(); vi = torch.tensor(val)
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net, step + 1

def own_score(alpha):
    # log DM likelihood at the model's own expected counts, N0 = 6 (low = abstain)
    phat = alpha / alpha.sum(1, keepdim=True); return dm_logpmf(alpha, N0 * phat, torch.full((len(alpha),), N0)).numpy()

def predictive_sd(alpha):
    # sd of the neighbor-type fraction n_j / N0 under the DM: p(1-p)(N0 + A) / (N0 (1 + A))
    A = alpha.sum(1, keepdim=True); p = alpha / A; return torch.sqrt(p * (1 - p) * (N0 + A) / (N0 * (1 + A))).numpy()

def domain_auc(h_x, h_s, seed=0):
    m = min(len(h_s), 1500); rng = np.random.default_rng(seed); hx = h_x[rng.choice(len(h_x), m, replace=False)]; hs = h_s[rng.choice(len(h_s), m, replace=False)]
    Zd = np.vstack([hx, hs]); y = np.r_[np.zeros(m), np.ones(m)]
    return roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=500), (Zd - Zd.mean(0)) / (Zd.std(0) + 1e-6), y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
"""),
("code", """indist, dist_rows, flag_rows, sub_rows, conf_rows = [], [], [], [], []
lams = [0.0, 1.0, 10.0]
for regime in ["block", "random"]:
    for n in [1000, "all"]:
        for fold in range(5):
            test, train, val, rest, paired, mu, sd = split(regime, fold, n)
            Z = torch.tensor(np.clip((X - mu) / sd, -10, 10).astype(np.float32)); Zs = torch.tensor(np.clip((Xs - mu) / sd, -10, 10).astype(np.float32)); y = comp[test]
            for lam in lams:
                t0 = time.time(); net, steps = train_dm_aligned(Z, Zs, paired, val, fold, lam)
                with torch.no_grad():
                    a_test = alpha_of(net(Z[test])); pred = (a_test / a_test.sum(1, keepdim=True)).numpy(); nll = -dm_logpmf(a_test, torch.tensor(counts[test]), torch.tensor(total[test])).mean().item()
                    a_sc = alpha_of(net(Zs)); pred_sc = (a_sc / a_sc.sum(1, keepdim=True)).numpy(); h_t = hidden(net, Z[test]).numpy(); h_s = hidden(net, Zs).numpy()
                    a_val = alpha_of(net(Z[val]))
                row = dict(regime=regime, n=str(n), lam=lam, fold=fold, r2=r2(y, pred), fraction=r2(y, pred) / ceiling[regime], spearman=spearman_mean(pred, y), nll=nll, domain_auc=domain_auc(h_t, h_s), steps=steps)
                indist.append(row)
                if regime == "block":
                    # (b) distance of predicted scRNA compositions from the held-out Xenium compositions
                    d_all, d_sub = agree(pred_sc, y, sub_s, sub_x[test]); dist_rows.append(dict(n=str(n), lam=lam, fold=fold, w1_all_cells=d_all, w1_within_matched_subtypes=d_sub))
                    # (c) abstention with the DM log-likelihood
                    thr = np.percentile(-own_score(a_val), 90); s_test = -own_score(a_test); s_sc = -own_score(a_sc); fl_sc = s_sc > thr
                    flag_rows.append(dict(n=str(n), lam=lam, fold=fold, flag_validation=0.10, flag_heldout_xenium=float((s_test > thr).mean()), flag_scrna=float(fl_sc.mean())))
                    for t in sorted(set(sub_s)): sub_rows.append(dict(n=str(n), lam=lam, fold=fold, subtype=t, n_cells=int((sub_s == t).sum()), flagged=int(fl_sc[sub_s == t].sum())))
                    # (d) conformal interval from the DM predictive variance: per type, calibrate |y - p| / sd on the validation cells, 90 percent nominal
                    sd_val = predictive_sd(a_val); p_val = (a_val / a_val.sum(1, keepdim=True)).numpy(); sd_test = predictive_sd(a_test); score = np.abs(comp[val] - p_val) / sd_val
                    q = np.array([np.quantile(score[:, j], min(1.0, np.ceil((len(val) + 1) * 0.9) / len(val))) for j in range(11)]); lo = np.clip(pred - q * sd_test, 0, 1); hi = np.clip(pred + q * sd_test, 0, 1)
                    cov = ((y >= lo) & (y <= hi)); conf_rows.append(dict(n=str(n), lam=lam, fold=fold, coverage_mean_over_types=float(cov.mean()), coverage_all_types_in_interval=float(cov.all(1).mean()), mean_width=float((hi - lo).mean()),
                                                                          **{"coverage_%d" % j: float(cov[:, j].mean()) for j in range(11)}))
                print(regime, n, fold, "lambda %g: R2 %.3f fraction %.3f Spearman %.3f | domain AUC %.3f | %.0fs" % (lam, row["r2"], row["fraction"], row["spearman"], row["domain_auc"], time.time() - t0), flush=True)
pd.DataFrame(indist).to_csv("results_r3_indist.csv", index=False); pd.DataFrame(dist_rows).to_csv("results_r3_distance.csv", index=False); pd.DataFrame(flag_rows).to_csv("results_r3_flags.csv", index=False)
pd.DataFrame(sub_rows).to_csv("results_r3_subtypes.csv", index=False); pd.DataFrame(conf_rows).to_csv("results_r3_conformal.csv", index=False)"""),
("code", """ind = pd.DataFrame(indist)
old = pd.read_csv("results_r2b_dm.csv"); old["n"] = old.n.astype(str)
chk = ind[ind.lam == 0].merge(old, on=["regime", "n", "fold"]); print("lambda = 0 reproduces 2b (max abs difference in the fraction): %.2e" % np.abs(chk.fraction - chk.dm_fraction).max()); print()
print("(a) held-out Xenium, mean over five folds (fraction of the composition ceiling, Spearman, R2, hidden-space domain AUC):")
print(ind.groupby(["regime", "n", "lam"])[["fraction", "spearman", "r2", "domain_auc"]].mean().round(3).to_string())"""),
("code", """dd = pd.DataFrame(dist_rows)
print("(b) distance of predicted scRNA compositions from held-out Xenium compositions (STEP6 definition, sd units; block holdout):")
print(dd.groupby(["n", "lam"])[["w1_all_cells", "w1_within_matched_subtypes"]].mean().round(3).to_string())
st6 = pd.read_csv("../../results/step10_scrna_shift_e100_all.csv"); st6 = st6[(st6.patient == "SNU21") & (st6.target == "composition")].groupby("variant")[["w1norm_sub_mean", "w1_subnorm_sub_mean"]].mean().round(3)
print("\\nfor reference, STEP6 paired encoder (composition): no domain term %.3f / %.3f, MMD term %.3f / %.3f (all cells / within matched subtypes)" % (st6.loc["none", "w1norm_sub_mean"], st6.loc["none", "w1_subnorm_sub_mean"], st6.loc["mmd", "w1norm_sub_mean"], st6.loc["mmd", "w1_subnorm_sub_mean"]))
print("and 8.3 scRNA-first: 0.727 / 0.745")"""),
("code", """fg = pd.DataFrame(flag_rows); sb = pd.DataFrame(sub_rows)
print("(c) flag rate at the threshold that flags 10 percent of the validation cells (DM log-likelihood), mean over five block folds:")
print(fg.groupby(["n", "lam"])[["flag_validation", "flag_heldout_xenium", "flag_scrna"]].mean().round(3).to_string()); print()
agg = sb.groupby(["n", "lam", "subtype"])[["flagged", "n_cells"]].sum(); agg["flag_rate"] = agg.flagged / agg.n_cells
print("scRNA flag rate by subtype (summed over folds):"); print(agg.flag_rate.unstack("lam").round(3).to_string())"""),
("code", """cf = pd.DataFrame(conf_rows)
print("(d) conformal interval from the DM predictive variance, 90 percent nominal, calibrated on the 1,000 validation cells, evaluated on held-out blocks:")
print(cf.groupby(["n", "lam"])[["coverage_mean_over_types", "coverage_all_types_in_interval", "mean_width"]].agg(["mean", "std"]).round(3).to_string())
print("\\nper-type coverage (lambda = 0, n = all, mean over folds):", cf[(cf.n == "all") & (cf.lam == 0)][["coverage_%d" % j for j in range(11)]].mean().round(2).tolist())"""),
("code", """fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.9]))
colors = {0.0: "tab:blue", 1.0: "tab:orange", 10.0: "tab:red"}; labs = {0.0: "no alignment", 1.0: "MMD, lambda = 1", 10.0: "MMD, lambda = 10"}
for ax, key, title in [(axes[0], "flag_heldout_xenium", "held-out Xenium blocks"), (axes[1], "flag_scrna", "SNU21 scRNA")]:
    g = fg.groupby(["n", "lam"])[key].agg(["mean", "std"])
    for k, lam in enumerate(lams):
        vals = [g.loc[(n, lam), "mean"] for n in ["1000", "all"]]; errs = [g.loc[(n, lam), "std"] for n in ["1000", "all"]]
        ax.bar(np.arange(2) + (k - 1) * 0.27, vals, 0.27, yerr=errs, color=colors[lam], label=labs[lam], capsize=2)
    ax.axhline(0.10, color="k", ls="--", lw=0.8); ax.set_xticks([0, 1]); ax.set_xticklabels(["n = 1000", "n = all"]); ax.set_ylabel("fraction of cells flagged"); ax.set_title(title, fontsize=10); ax.set_ylim(0, 1.0)
axes[0].legend(fontsize=8, frameon=False); axes[0].text(0.02, 0.12, "nominal 10%", fontsize=7)
a = agg.flag_rate.unstack("lam").loc["all"]; tot = agg.n_cells.unstack("lam").loc["all"][0.0] / 5
order = a.sort_values(0.0, ascending=False).index.tolist(); x = np.arange(len(order))
for k, lam in enumerate(lams): axes[2].bar(x + (k - 1) * 0.27, a.loc[order, lam], 0.27, color=colors[lam], label=labs[lam])
axes[2].set_xticks(x); axes[2].set_xticklabels(["%s\\n(n=%d)" % (t, tot.loc[t]) for t in order], rotation=45, ha="right", fontsize=8); axes[2].set_ylabel("fraction of the subtype flagged"); axes[2].set_title("scRNA flag rate by subtype (n = all)", fontsize=10); axes[2].set_ylim(0, 1.0)
fig.tight_layout(); fig.savefig("fig_r3_flags.png", dpi=150); plt.close(fig); print("saved fig_r3_flags.png")"""),
]
build("step9_r3_production.ipynb", cells)
