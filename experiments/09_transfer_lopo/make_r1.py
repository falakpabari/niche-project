from nbtools import build
cells = [
("md", """# STEP 9 R1: leave-one-patient-out

The composition target (neighbor type counts) does not depend on a per-patient SIMVI model, so the Dirichlet-multinomial head can be trained on three patients and tested on the fourth.

**Patients.** SNU18 (section S6), SNU21, SNU25 (section S34, as in the per-patient analyses), SNU33; Xenium myeloid cells on the 347 shared genes, neighbor counts from the all-cell Delaunay-50 graph (exact for every cell), composition ceilings per patient (split-half Spearman-Brown, block holdout, from `results/noise_ceiling_*.csv`).

**Leave-one-patient-out (LOPO).** For each unseen patient (four folds) and repeat r = 0..4: train on **all cells of the other three patients** (1,000 of them held out as a labeled validation set for early stopping), standardize genes with the training-pool mean and s.d., test on the unseen patient's **held-out blocks of its own fold r** (the same cells as its within-patient evaluation, so the comparison is paired). Each patient's own ceiling is used. A second scaling variant standardizes the unseen patient with its own mean and s.d. (statistics only), because patients differ in scale.

**Comparators**, trained and scored on the same test cells: within-patient DM (trained on the patient's own training blocks, n = all, the 2b recipe), LOPO kNN and within-patient kNN (PCA-30, k = 15, kNN regression of the composition), and the LOPO subtype-mean floor.

**False-alarm rate.** The DM log-likelihood score at the model's own expected counts (N0 = 6); the threshold flags 10 percent of the validation cells; the share flagged on the unseen patient's held-out blocks is the false-alarm rate (nominal 0.10)."""),
("code", """import sys, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
torch.set_num_threads(6)

ROOT = "../../notebook_data/patients/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
P = {}
for p in PATS:
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); c = json.load(open(ROOT + p + "/ceiling.json"))["composition"]
    P[p] = dict(X=np.load(ROOT + p + "/xenium_expr.npy"), comp=np.load(ROOT + p + "/xenium_composition.npy"), counts=np.load(ROOT + p + "/xenium_neighbor_counts.npy").astype(np.float32),
                sub=np.array([norm(s) for s in m.subtype]), hold=np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1), ceil=c["block"]["mean"])
    P[p]["total"] = P[p]["counts"].sum(1)
    print(p, P[p]["X"].shape, "block ceiling %.3f" % P[p]["ceil"], "mean labeled neighbors %.2f" % P[p]["total"].mean())
N0 = 6.0

def r2(y, p_):
    return 1 - ((y - p_) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(p_, y):
    return float(np.nanmean([spearmanr(p_[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p_[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def dm_logpmf(alpha, n, N):
    A = alpha.sum(1)
    return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))

def make_head():
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

alpha_of = lambda out: F.softplus(out) + 1e-4

def own_score(alpha):
    phat = alpha / alpha.sum(1, keepdim=True); return dm_logpmf(alpha, N0 * phat, torch.full((len(alpha),), N0)).numpy()
"""),
("code", """def train_dm(Z, C, N, fit, val, seed, max_steps=4000, lr=5e-4):
    # Z, C, N: torch tensors of the pooled training data (standardized expression, counts, totals); fit/val index arrays
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0
    vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128)); loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net

def stats(X):
    return X.mean(0), X.std(0) + 1e-6

def zs(X, mu, sd):
    return np.clip((X - mu) / sd, -10, 10).astype(np.float32)

def evaluate(net, Zte, y, ceil, val_scores):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(Zte))); pred = (a / a.sum(1, keepdim=True)).numpy(); s = -own_score(a)
    thr = np.percentile(val_scores, 90)
    return dict(r2=r2(y, pred), fraction=r2(y, pred) / ceil, spearman=spearman_mean(pred, y), false_alarm=float((s > thr).mean()))

def val_unconf(net, Zv):
    with torch.no_grad(): return -own_score(alpha_of(net(torch.tensor(Zv))))

def knn_predict(Xtr, Ctr, Xte, k=15):
    pca = PCA(30, random_state=0).fit(Xtr); nb = NearestNeighbors(n_neighbors=k).fit(pca.transform(Xtr)).kneighbors(pca.transform(Xte))[1]; return Ctr[nb].mean(1)
"""),
("code", """rows = []
for unseen in PATS:
    others = [q for q in PATS if q != unseen]
    Xo = np.vstack([P[q]["X"] for q in others]); Co = np.vstack([P[q]["comp"] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); So = np.concatenate([P[q]["sub"] for q in others])
    U = P[unseen]
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; train_u = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]; ceil = U["ceil"]
        # ---- LOPO DM
        rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
        mu, sd = stats(Xo[fit]); Zo = torch.tensor(zs(Xo, mu, sd)); net = train_dm(Zo, torch.tensor(Cnt), torch.tensor(No), fit, val, rep)
        vu = val_unconf(net, zs(Xo[val], mu, sd))
        r_pool = evaluate(net, zs(U["X"][test], mu, sd), y, ceil, vu)                                              # pooled-training scaling
        mu_u, sd_u = stats(U["X"][train_u]); r_self = evaluate(net, zs(U["X"][test], mu_u, sd_u), y, ceil, vu)       # unseen patient scaled with its own statistics
        # ---- within-patient DM (the unseen patient's own training blocks, n = all)
        o = np.random.default_rng(1000 + rep).permutation(train_u); wval, wfit = o[:1000], o[1000:]; mu_w, sd_w = stats(U["X"][train_u])
        Zw = torch.tensor(zs(U["X"], mu_w, sd_w)); netw = train_dm(Zw, torch.tensor(U["counts"]), torch.tensor(U["total"]), wfit, wval, rep)
        r_within = evaluate(netw, zs(U["X"][test], mu_w, sd_w), y, ceil, val_unconf(netw, zs(U["X"][wval], mu_w, sd_w)))
        # ---- kNN and the floor
        p_lopo = knn_predict(zs(Xo, mu, sd), Co, zs(U["X"][test], mu, sd)); p_within = knn_predict(zs(U["X"][train_u], mu_w, sd_w), U["comp"][train_u], zs(U["X"][test], mu_w, sd_w))
        sm = {s: Co[So == s].mean(0) for s in np.unique(So)}; g = Co.mean(0); p_floor = np.stack([sm.get(s, g) for s in U["sub"][test]])
        for name, r in [("DM, leave-one-patient-out (pooled scaling)", r_pool), ("DM, leave-one-patient-out (own-statistics scaling)", r_self), ("DM, within patient", r_within)]:
            rows.append(dict(unseen=unseen, repeat=rep, model=name, **r))
        for name, pr in [("kNN, leave-one-patient-out", p_lopo), ("kNN, within patient", p_within), ("subtype mean, leave-one-patient-out", p_floor)]:
            rows.append(dict(unseen=unseen, repeat=rep, model=name, r2=r2(y, pr), fraction=r2(y, pr) / ceil, spearman=spearman_mean(pr, y), false_alarm=np.nan))
        print(unseen, rep, "LOPO DM fraction %.3f (own scaling %.3f) | within DM %.3f | LOPO kNN %.3f, within kNN %.3f | floor %.3f | false alarm %.3f | %.0fs" % (
            r_pool["fraction"], r_self["fraction"], r_within["fraction"], rows[-3]["fraction"], rows[-2]["fraction"], rows[-1]["fraction"], r_pool["false_alarm"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_r1_lopo.csv", index=False)"""),
("code", """pd.set_option("display.width", 220)
t = res.groupby(["unseen", "model"])[["fraction", "spearman", "r2", "false_alarm"]].mean().round(3); print("mean over five repeats (fraction of the unseen patient's own block ceiling):"); print(t.to_string()); print()
sd_ = res.groupby(["unseen", "model"]).fraction.std().round(3); print("sd of the fraction over repeats:"); print(sd_.unstack("model").to_string()); print()
print("ceilings:", {p: round(P[p]["ceil"], 3) for p in PATS})"""),
("code", """order = ["DM, within patient", "DM, leave-one-patient-out (pooled scaling)", "DM, leave-one-patient-out (own-statistics scaling)", "kNN, within patient", "kNN, leave-one-patient-out", "subtype mean, leave-one-patient-out"]
colors = ["tab:green", "tab:blue", "tab:cyan", "tab:orange", "tab:red", "0.6"]
fig, ax = plt.subplots(figsize=(10, 4.4)); g = res.groupby(["unseen", "model"]).fraction.agg(["mean", "std"])
for k, (m, c) in enumerate(zip(order, colors)): ax.bar(np.arange(4) + (k - 2.5) * 0.14, [g.loc[(p, m), "mean"] for p in PATS], 0.14, yerr=[g.loc[(p, m), "std"] for p in PATS], color=c, capsize=2, label=m)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(["%s\\n(ceiling %.2f)" % (p, P[p]["ceil"]) for p in PATS]); ax.set_ylabel("fraction of the patient's own block ceiling"); ax.legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig("fig_r1_lopo.png", dpi=150); plt.close(fig); print("saved fig_r1_lopo.png")"""),
]
build("step9_r1_lopo.ipynb", cells)
