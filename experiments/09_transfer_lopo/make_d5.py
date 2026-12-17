from nbtools import build
cells = [
("md", """# STEP 9 D5: cross-patient integration with Harmony, then the DM head, leave-one-patient-out

Harmony across the four Xenium patients: the myeloid cells of all four patients (the same cells as in R1), 347 shared genes standardized with the pooled mean and sd (clipped at 10), PCA to 50 components, Harmony with the patient as the batch (theta 2, up to 20 iterations). This step uses expression only, never composition or labels, but it does see the unseen patient's expression (transductive on expression), as the request specifies. The DM head (same architecture and training as R1 with a 50-dimensional input; each embedding dimension standardized with the training cells' mean and sd) is then trained on the other three patients and scored on the unseen patient's held-out blocks, five repeats, as in R1 (pooled-training scaling; 1,000 cells held out for early stopping).

Two arms with identical heads: Harmony-corrected embedding, and the same 50 PCs without Harmony (control, separates the effect of Harmony from the effect of the 50-PC bottleneck). R1 numbers (347 genes) are read from `results_r1_lopo.csv`."""),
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
D_IN = 50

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
("code", """import harmonypy as hm
pats_all = np.concatenate([[p] * len(P[p]["X"]) for p in PATS]); Xall = np.vstack([P[p]["X"] for p in PATS])
mu_a, sd_a = Xall.mean(0), Xall.std(0) + 1e-6; Za = np.clip((Xall - mu_a) / sd_a, -10, 10)
pcs = PCA(50, random_state=0).fit_transform(Za)
ho = hm.run_harmony(pcs, pd.DataFrame({"patient": pats_all}), "patient", max_iter_harmony=20, verbose=False); E = np.asarray(ho.Z_corr); E = E.T if E.shape[0] == pcs.shape[1] else E
print("cells", len(pcs), "PCs", pcs.shape[1], "harmony iterations run", getattr(ho, "n_iter_harmony", "n/a") if hasattr(ho, "n_iter_harmony") else "n/a")
off = 0
for p in PATS: n = len(P[p]["X"]); P[p]["E0"] = pcs[off:off + n].astype(np.float32); P[p]["E1"] = E[off:off + n].astype(np.float32); off += n
# how well does each embedding separate patients (domain AUC, cross-validated logistic regression, one-vs-rest on a 20,000-cell sample)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
rs = np.random.default_rng(0).choice(len(pcs), 20000, replace=False); aucs = {}
for name, M in [("PCs without Harmony", pcs), ("Harmony-corrected", E)]:
    ys = pats_all[rs]; pr = cross_val_predict(LogisticRegression(max_iter=500), M[rs], ys, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba"); cls = sorted(set(ys))
    aucs[name] = float(np.mean([roc_auc_score(ys == c, pr[:, k]) for k, c in enumerate(cls)]))
print("patient separability in the embedding (mean one-vs-rest AUC; 0.5 = none):", {k: round(v, 3) for k, v in aucs.items()})
json.dump(aucs, open("results_d5_separability.json", "w"))"""),
("code", """rows = []
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); U = P[unseen]
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; ceil = U["ceil"]; rng = np.random.default_rng(1000 * rep + 7)
        out = {}
        for arm, key in [("DM on Harmony embedding, leave-one-patient-out", "E1"), ("DM on 50 PCs without Harmony, leave-one-patient-out", "E0")]:
            Eo = np.vstack([P[q][key] for q in others]); order = rng.permutation(len(Eo)) if arm.startswith("DM on Harmony") else np.random.default_rng(1000 * rep + 7).permutation(len(Eo)); val, fit = order[:1000], order[1000:]
            mu, sd = Eo[fit].mean(0), Eo[fit].std(0) + 1e-6; Zo = torch.tensor(np.clip((Eo - mu) / sd, -10, 10).astype(np.float32)); net = train_dm(Zo, torch.tensor(Cnt), torch.tensor(No), fit, val, rep)
            vu = val_unconf(net, np.clip((Eo[val] - mu) / sd, -10, 10).astype(np.float32)); r = evaluate(net, np.clip((U[key][test] - mu) / sd, -10, 10).astype(np.float32), y, ceil, vu); out[arm] = r
            rows.append(dict(unseen=unseen, repeat=rep, model=arm, **r))
        print(unseen, rep, " | ".join("%s %.3f" % (k.split(",")[0][:28], v["fraction"]) for k, v in out.items()), "| %.0fs" % (time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_d5_harmony.csv", index=False)"""),
("code", """r1 = pd.read_csv("results_r1_lopo.csv"); r1 = r1[r1.model.isin(["DM, within patient", "DM, leave-one-patient-out (pooled scaling)"])]
allr = pd.concat([r1, res]); g = allr.groupby(["unseen", "model"])[["fraction", "spearman", "false_alarm"]].mean()
order = ["DM, within patient", "DM, leave-one-patient-out (pooled scaling)", "DM on 50 PCs without Harmony, leave-one-patient-out", "DM on Harmony embedding, leave-one-patient-out"]
pd.set_option("display.width", 220)
print("fraction of ceiling (mean of five repeats):"); print(g.fraction.unstack("model")[order].round(3).to_string()); print("\\nSpearman:"); print(g.spearman.unstack("model")[order].round(3).to_string())
print("\\nfalse-alarm rate:"); print(g.false_alarm.unstack("model")[order[1:]].round(3).to_string())
d = (g.fraction.unstack("model")["DM on Harmony embedding, leave-one-patient-out"] - g.fraction.unstack("model")["DM, leave-one-patient-out (pooled scaling)"]); print("\\nHarmony minus R1 LOPO (fraction of ceiling):"); print(d.round(3).to_string())
sdv = allr.groupby(["unseen", "model"]).fraction.std().unstack("model")[order].round(3); print("\\nsd over repeats:"); print(sdv.to_string())"""),
]
build("step9_d5_harmony.ipynb", cells)
