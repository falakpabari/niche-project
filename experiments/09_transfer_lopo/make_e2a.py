from nbtools import build
cells = [
("md", """# STEP 9 E2a: DM + MMD model with the in-panel marker genes removed from the input

The per-patient aligned DM + MMD model of R3 (lambda = 1, five block folds, scRNA of the same patient as the MMD target), retrained with every marker gene that is in the 347-gene panel **removed from the model input**: hypoxia (VEGFA, SLC2A1, HILPDA, BNIP3, NDRG1, CA9), perivascular (LYVE1, CD163, MRC1, F13A1), homeostatic microglia (P2RY12, CX3CR1, TMEM119), whichever are in the panel (the notebook prints which). Order SNU21 first, then SNU18, SNU25, SNU33. Saved: scRNA predictions (mean of five fold models), flags (at least 3 of 5), and the model's predictions on held-out Xenium blocks (mean over the folds in which a cell was held out). Used by E2b."""),
("code", """import sys, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
torch.set_num_threads(6)

ROOT = "../../notebook_data/patients/"
GENES = open(ROOT + "SNU18/genes.txt").read().split("\\n")
MARKERS = ["VEGFA", "SLC2A1", "HILPDA", "BNIP3", "NDRG1", "CA9", "LYVE1", "CD163", "MRC1", "F13A1", "P2RY12", "CX3CR1", "TMEM119"]
REMOVED = [g for g in MARKERS if g in GENES]; KEEP = np.array([k for k, g in enumerate(GENES) if g not in REMOVED]); print("marker genes in the panel and removed from the model input:", REMOVED, "| not in panel:", [g for g in MARKERS if g not in GENES], "| genes kept:", len(KEEP))
PATS = ["SNU21", "SNU18", "SNU25", "SNU33"]
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
P = {}
for p in PATS:
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); sm = pd.read_csv(ROOT + p + "/scrna_meta.csv")
    P[p] = dict(X=np.load(ROOT + p + "/xenium_expr.npy")[:, KEEP], comp=np.load(ROOT + p + "/xenium_composition.npy"), counts=np.load(ROOT + p + "/xenium_neighbor_counts.npy").astype(np.float32),
                sub=np.array([norm(s) for s in m.subtype]), hold=np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1), Xs=np.load(ROOT + p + "/scrna_expr.npy")[:, KEEP],
                sub_s=np.array([norm(s) for s in sm.subtype]), cell_id_s=sm.cell_id.values)
    P[p]["total"] = P[p]["counts"].sum(1)
N0 = 6.0

def dm_logpmf(alpha, n, N):
    A = alpha.sum(1)
    return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))

def mmd_features(a, b, scales=(0.5, 1.0, 2.0, 4.0)):
    d = a.shape[1]; a = a / d ** 0.5; b = b / d ** 0.5; x = torch.cat([a, b]); D2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-D2 / (2 * s * s)) for s in scales); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def make_head():
    return nn.Sequential(nn.Linear(len(KEEP), 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

alpha_of = lambda out: F.softplus(out) + 1e-4
hidden = lambda net, Zx: net[:5](Zx)

def own_score(alpha):
    phat = alpha / alpha.sum(1, keepdim=True); return dm_logpmf(alpha, N0 * phat, torch.full((len(alpha),), N0)).numpy()

def agree(pred, ref, sub_p, sub_r):
    sd = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd[j] > 1e-6]            # composition types that are constant in the reference have no scale and are left out
    all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in dims])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]
    if not ts: return float(all_cells), np.nan
    w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in dims] for t in ts])
    return float(all_cells), float((w[:, None] * per).sum(0).mean())

def train(Z, Zs, C, N, fit, val, seed, lam, max_steps=4000, lr=5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128)); loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean()
        if lam > 0:
            bs = torch.tensor(rng.integers(0, len(Zs), 128)); loss = loss + lam * mmd_features(hidden(net, Z[b]), hidden(net, Zs[bs]))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
"""),
("code", """dist_rows, flag_rows = [], []
for p in PATS:
    d = P[p]; ens, flg = [], []; hold_pred = np.zeros((len(d["X"]), 11)); hold_n = np.zeros(len(d["X"]))
    for rep in range(5):
        test = np.where(d["hold"][:, rep])[0]; train_i = np.where(~d["hold"][:, rep])[0]; o = np.random.default_rng(1000 + rep).permutation(train_i); val, fit = o[:1000], o[1000:]
        mu, sd = d["X"][train_i].mean(0), d["X"][train_i].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
        Z = torch.tensor(z(d["X"])); Zs = torch.tensor(z(d["Xs"])); C = torch.tensor(d["counts"]); N = torch.tensor(d["total"]); y = d["comp"][test]
        t0 = time.time(); net = train(Z, Zs, C, N, fit, val, rep, 1.0)
        with torch.no_grad():
            a_test = alpha_of(net(Z[test])); a_sc = alpha_of(net(Zs)); a_val = alpha_of(net(Z[val])); pred_sc = (a_sc / a_sc.sum(1, keepdim=True)).numpy()
        pt = (a_test / a_test.sum(1, keepdim=True)).numpy(); hold_pred[test] += pt; hold_n[test] += 1
        d_all, d_sub = agree(pred_sc, y, d["sub_s"], d["sub"][test]); dist_rows.append(dict(patient=p, fold=rep, w1_all_cells=d_all, w1_within_matched_subtypes=d_sub))
        thr = np.percentile(-own_score(a_val), 90); fl_sc = (-own_score(a_sc)) > thr; fl_te = (-own_score(a_test)) > thr
        flag_rows.append(dict(patient=p, fold=rep, flag_heldout_xenium=float(fl_te.mean()), flag_scrna=float(fl_sc.mean()))); ens.append(pred_sc); flg.append(fl_sc)
        print(p, rep, "w1 all %.3f matched %.3f | flag held-out %.3f scRNA %.3f | held-out R2 %.3f | %.0fs" % (d_all, d_sub, fl_te.mean(), fl_sc.mean(), 1 - ((y - pt) ** 2).sum() / ((y - y.mean(0)) ** 2).sum(), time.time() - t0), flush=True)
    np.savez("cache_e2_%s.npz" % p, pred_aligned=np.mean(ens, 0), flagged_aligned=np.sum(flg, 0) >= 3, cell_id=d["cell_id_s"], subtype=d["sub_s"], hold_pred=hold_pred / np.maximum(hold_n, 1)[:, None], hold_n=hold_n)
pd.DataFrame(dist_rows).to_csv("results_e2_distance.csv", index=False); pd.DataFrame(flag_rows).to_csv("results_e2_flags.csv", index=False)"""),
("code", """dd = pd.DataFrame(dist_rows); fg = pd.DataFrame(flag_rows); r3d = pd.read_csv("results_r3p_distance.csv"); r3f = pd.read_csv("results_r3p_flags.csv")
t = dd.groupby("patient").mean(numeric_only=True)[["w1_all_cells", "w1_within_matched_subtypes"]].join(r3d[r3d.lam == 1.0].groupby("patient")[["w1_within_matched_subtypes"]].mean().rename(columns={"w1_within_matched_subtypes": "R3 with all genes: within-subtype"}))
t = t.join(fg.groupby("patient")[["flag_heldout_xenium", "flag_scrna"]].mean()).join(r3f[r3f.lam == 1.0].groupby("patient")[["flag_scrna"]].mean().rename(columns={"flag_scrna": "R3 with all genes: scRNA flag"}))
pd.set_option("display.width", 220); print("marker-free model (aligned, lambda = 1) against the all-gene model of R3:"); print(t.round(3).to_string())"""),
]
build("step9_e2a_markerfree_model.ipynb", cells)
