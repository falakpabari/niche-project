from nbtools import build
cells = [
("md", """# STEP 9 R4 and R5: label-shift correction and why SNU18 was not flagged

The LOPO models are retrained exactly as in R1 (pooled-training scaling, same seeds and splits), now also predicting for **all** of the unseen patient's myeloid cells.

**R4, label-shift correction.** Using only the unseen patient's **cell-type frequencies from the cell labels** (the share of each of the 11 types among the labeled cells of its Xenium section, no neighbor information), one multiplicative factor per composition type is fitted (iterative proportional fitting) so that the mean predicted composition over the patient's myeloid cells equals those frequencies, with each cell's corrected composition renormalized to the simplex. The factors are applied to the held-out-block predictions of the LOPO DM, and fraction of ceiling and Spearman are reported next to the uncorrected LOPO and within-patient numbers. As a reference only, an oracle prior (the factors fitted to the **measured** mean neighbor composition of the patient's myeloid cells, which uses neighbor information and is not deployable) shows how much of the loss a perfect prior correction could remove. Also the KL divergence between each patient's type frequencies and the pooled frequencies of the other three patients.

**R5.** For each LOPO fold: the hidden-space domain AUC (a logistic regression separating 1,500 training-patient cells from 1,500 cells of the unseen patient in the model's 128-dim hidden layer), next to the false-alarm rate of the DM likelihood flag on the unseen patient (from R1) and the accuracy loss (within-patient minus LOPO fraction)."""),
("code", """import sys, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
from scipy.special import rel_entr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
torch.set_num_threads(6)

ROOT = "../../notebook_data/patients/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
P = {}
for p in PATS:
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); c = json.load(open(ROOT + p + "/ceiling.json"))["composition"]
    cnt = np.array([TF["xenium"][p][t] for t in TYPES]); P[p] = dict(X=np.load(ROOT + p + "/xenium_expr.npy"), comp=np.load(ROOT + p + "/xenium_composition.npy"), counts=np.load(ROOT + p + "/xenium_neighbor_counts.npy").astype(np.float32),
        hold=np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1), ceil=c["block"]["mean"], type_counts=cnt, freq=cnt / cnt.sum())
    P[p]["total"] = P[p]["counts"].sum(1)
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

def train_dm(Z, C, N, fit, val, seed, max_steps=4000, lr=5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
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

def ipf(pred, target, iters=2000, tol=1e-10):
    # one multiplicative factor per type so that the mean of the renormalized predictions equals the target
    w = np.ones(pred.shape[1])
    for _ in range(iters):
        c = pred * w; c = c / c.sum(1, keepdims=True); m = c.mean(0)
        if np.abs(m - target).max() < tol: break
        w = w * target / np.maximum(m, 1e-12)
    return w

def apply_w(pred, w):
    c = pred * w; return c / c.sum(1, keepdims=True)

def domain_auc(h_a, h_b, seed=0):
    m = min(len(h_a), len(h_b), 1500); rng = np.random.default_rng(seed); a = h_a[rng.choice(len(h_a), m, replace=False)]; b = h_b[rng.choice(len(h_b), m, replace=False)]
    Zd = np.vstack([a, b]); y = np.r_[np.zeros(m), np.ones(m)]
    return roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=500), (Zd - Zd.mean(0)) / (Zd.std(0) + 1e-6), y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
"""),
("code", """# KL between each patient's type frequencies and the pooled frequencies of the other three patients
kl = []
for p in PATS:
    pooled = sum(P[q]["type_counts"] for q in PATS if q != p); fp = pooled / pooled.sum(); f = P[p]["freq"]
    kl.append(dict(patient=p, kl_patient_vs_pooled=float(rel_entr(f, np.maximum(fp, 1e-9)).sum()), kl_pooled_vs_patient=float(rel_entr(fp, np.maximum(f, 1e-9)).sum()), neoplastic_share=float(f[TYPES.index("neoplastic")]), pooled_neoplastic_share=float(fp[TYPES.index("neoplastic")]), myeloid_share=float(f[TYPES.index("myeloid")])))
kl = pd.DataFrame(kl); kl.to_csv("results_r4_kl.csv", index=False); print(kl.round(3).to_string(index=False))"""),
("code", """rows = []
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; Xo = np.vstack([P[q]["X"] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); U = P[unseen]
    target = U["freq"]; oracle_target = U["comp"].mean(0)                                   # label frequencies (deployable) and the measured mean neighbor composition (oracle, for reference)
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; ceil = U["ceil"]
        rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
        mu, sd = Xo[fit].mean(0), Xo[fit].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
        Zo = torch.tensor(z(Xo)); net = train_dm(Zo, torch.tensor(Cnt), torch.tensor(No), fit, val, rep)
        with torch.no_grad():
            a_all = alpha_of(net(torch.tensor(z(U["X"])))); pred_all = (a_all / a_all.sum(1, keepdim=True)).numpy()
            h_train = net[:5](Zo[fit[:3000]]).numpy(); h_unseen = net[:5](torch.tensor(z(U["X"]))).numpy()
        pred = pred_all[test]; w = ipf(pred_all, target); corr = apply_w(pred, w); w_o = ipf(pred_all, oracle_target); corr_o = apply_w(pred, w_o)
        auc = domain_auc(h_train, h_unseen)
        for name, pr in [("LOPO DM, uncorrected", pred), ("LOPO DM, label-shift corrected", corr), ("LOPO DM, oracle prior (uses measured neighbor composition)", corr_o)]:
            rows.append(dict(unseen=unseen, repeat=rep, model=name, r2=r2(y, pr), fraction=r2(y, pr) / ceil, spearman=spearman_mean(pr, y)))
        rows.append(dict(unseen=unseen, repeat=rep, model="_domain", domain_auc=auc, mean_pred_before_neoplastic=float(pred_all.mean(0)[TYPES.index("neoplastic")]), target_neoplastic=float(target[TYPES.index("neoplastic")]), measured_mean_neoplastic=float(oracle_target[TYPES.index("neoplastic")]), max_log_factor=float(np.abs(np.log(w)).max())))
        print(unseen, rep, "uncorrected %.3f | label-shift %.3f | oracle prior %.3f | domain AUC %.3f | %.0fs" % (rows[-4]["fraction"], rows[-3]["fraction"], rows[-2]["fraction"], auc, time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_r4_labelshift.csv", index=False)"""),
("code", """r1 = pd.read_csv("results_r1_lopo.csv"); within = r1[r1.model == "DM, within patient"].groupby("unseen")[["fraction", "spearman"]].mean(); lopo_r1 = r1[r1.model == "DM, leave-one-patient-out (pooled scaling)"].groupby("unseen")[["fraction", "spearman", "false_alarm"]].mean()
m = res[res.model != "_domain"].groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
chk = np.abs(m.xs("LOPO DM, uncorrected", level="model").fraction - lopo_r1.fraction).max(); print("retrained uncorrected LOPO reproduces R1 (max abs difference in the fraction): %.2e" % chk); print()
tab = pd.DataFrame({"within-patient DM": within.fraction, "LOPO DM uncorrected": m.xs("LOPO DM, uncorrected", level="model").fraction, "LOPO DM label-shift corrected": m.xs("LOPO DM, label-shift corrected", level="model").fraction,
                    "oracle prior (reference)": m.xs("LOPO DM, oracle prior (uses measured neighbor composition)", level="model").fraction})
tab["loss (within - LOPO)"] = tab["within-patient DM"] - tab["LOPO DM uncorrected"]; tab["gain from label-shift"] = tab["LOPO DM label-shift corrected"] - tab["LOPO DM uncorrected"]; tab["KL(patient || pooled)"] = kl.set_index("patient").kl_patient_vs_pooled
print("fraction of the patient's own ceiling (mean over five repeats):"); print(tab.round(3).to_string()); print()
sp = pd.DataFrame({"within-patient DM": within.spearman, "LOPO DM uncorrected": m.xs("LOPO DM, uncorrected", level="model").spearman, "LOPO DM label-shift corrected": m.xs("LOPO DM, label-shift corrected", level="model").spearman}); print("Spearman:"); print(sp.round(3).to_string())
tab.to_csv("results_r4_table.csv"); sp.to_csv("results_r4_spearman.csv")"""),
("code", """dom = res[res.model == "_domain"].groupby("unseen")[["domain_auc", "mean_pred_before_neoplastic", "target_neoplastic", "measured_mean_neoplastic", "max_log_factor"]].mean()
r5 = pd.DataFrame({"hidden-space domain AUC (train patients vs unseen)": dom.domain_auc, "DM flag rate on the unseen patient (nominal 0.10)": lopo_r1.false_alarm, "accuracy loss (within - LOPO, fraction of ceiling)": tab["loss (within - LOPO)"],
                   "KL(patient || pooled)": tab["KL(patient || pooled)"]})
print("R5 per patient (mean over the five LOPO folds):"); print(r5.round(3).to_string()); print()
print("R5 per LOPO fold:"); print(res[res.model == "_domain"][["unseen", "repeat", "domain_auc"]].merge(r1[r1.model == "DM, leave-one-patient-out (pooled scaling)"][["unseen", "repeat", "false_alarm", "fraction"]], on=["unseen", "repeat"]).merge(r1[r1.model == "DM, within patient"][["unseen", "repeat", "fraction"]].rename(columns={"fraction": "within_fraction"}), on=["unseen", "repeat"]).assign(loss=lambda d: d.within_fraction - d.fraction).round(3).to_string(index=False))
print(); print("neoplastic share: mean prediction before correction vs label frequency vs measured mean neighbor composition:"); print(dom[["mean_pred_before_neoplastic", "target_neoplastic", "measured_mean_neoplastic"]].round(3).to_string())
r5.to_csv("results_r5_table.csv")"""),
]
build("step9_r4_labelshift.ipynb", cells)
