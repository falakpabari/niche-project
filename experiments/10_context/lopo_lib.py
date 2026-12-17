"""Shared helpers for the STEP9 LOPO analyses (copied from make_r1.py): data loading, DM head, training with early stopping, scoring."""
import sys, time, json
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
    pass
N0 = 6.0
D_IN = 347

def r2(y, p_):
    return 1 - ((y - p_) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

def spearman_mean(p_, y):
    return float(np.nanmean([spearmanr(p_[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p_[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))

def dm_logpmf(alpha, n, N):
    A = alpha.sum(1)
    return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))

def make_head():
    return nn.Sequential(nn.Linear(D_IN, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

alpha_of = lambda out: F.softplus(out) + 1e-4

def own_score(alpha):
    phat = alpha / alpha.sum(1, keepdim=True); return dm_logpmf(alpha, N0 * phat, torch.full((len(alpha),), N0)).numpy()
def train_dm(Z, C, N, fit, val, seed, max_steps=4000, lr=5e-4):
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

def train_mlp_mse(Z, Y, fit, val, seed, max_steps=4000, lr=5e-4):
    """Same 347-256-128-11 head as the DM head, MSE on a (standardized) target Y (torch tensor), early stopping on val."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128)); loss = ((net(Z[b]) - Y[b]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = ((net(Z[vi]) - Y[vi]) ** 2).mean().item()
            if v < best - 1e-5: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net

def predict_dm(net, Z):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(Z))); return (a / a.sum(1, keepdim=True)).numpy()
