from nbtools import build
cells = [
("md", """# STEP 9 R3: per-patient scRNA transfer with the DM + MMD model

For each patient (SNU18, SNU21, SNU25, SNU33): the Dirichlet-multinomial head trained on the patient's own Xenium training blocks (n = all, five block folds, 1,000-cell labeled validation set) with the STEP6 MMD alignment term to **that patient's own scRNA myeloid cells** (lambda = 1), and without alignment (lambda = 0) for comparison. Reported per patient:

- **within-subtype distance** between the predicted scRNA compositions and the held-out Xenium compositions (STEP6 definition, sd units; all cells and within matched subtypes);
- **novelty flag rate**: the DM log-likelihood score at the model's own expected counts (N0 = 6), threshold flagging 10 percent of the validation cells, share flagged on the held-out Xenium blocks (false-alarm rate) and on the scRNA cells, and the **subtype breakdown** of the flagged scRNA cells;
- **Xenium counterpart**: the share of scRNA cells whose subtype has at least 20 Xenium cells (STEP7 matched-subtype rule) and the share of scRNA subtypes with a Xenium counterpart.

The predictions on the scRNA cells (mean of the five fold models) and the flags (flagged in at least 3 of 5 models) are cached for R2. SNU25 uses section S34 for Xenium and all of the patient's scRNA."""),
("code", """import sys, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
torch.set_num_threads(6)

ROOT = "../../notebook_data/patients/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
P = {}
for p in PATS:
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); sm = pd.read_csv(ROOT + p + "/scrna_meta.csv")
    P[p] = dict(X=np.load(ROOT + p + "/xenium_expr.npy"), comp=np.load(ROOT + p + "/xenium_composition.npy"), counts=np.load(ROOT + p + "/xenium_neighbor_counts.npy").astype(np.float32),
                sub=np.array([norm(s) for s in m.subtype]), hold=np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1), Xs=np.load(ROOT + p + "/scrna_expr.npy"),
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
    return nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))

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
("code", """dist_rows, flag_rows, sub_rows, share_rows = [], [], [], []; cache = {}
for p in PATS:
    d = P[p]; ens = {0.0: [], 1.0: []}; flg = {0.0: [], 1.0: []}
    for rep in range(5):
        test = np.where(d["hold"][:, rep])[0]; train_i = np.where(~d["hold"][:, rep])[0]; o = np.random.default_rng(1000 + rep).permutation(train_i); val, fit = o[:1000], o[1000:]
        mu, sd = d["X"][train_i].mean(0), d["X"][train_i].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
        Z = torch.tensor(z(d["X"])); Zs = torch.tensor(z(d["Xs"])); C = torch.tensor(d["counts"]); N = torch.tensor(d["total"]); y = d["comp"][test]
        for lam in [0.0, 1.0]:
            t0 = time.time(); net = train(Z, Zs, C, N, fit, val, rep, lam)
            with torch.no_grad():
                a_test = alpha_of(net(Z[test])); a_sc = alpha_of(net(Zs)); a_val = alpha_of(net(Z[val])); pred_sc = (a_sc / a_sc.sum(1, keepdim=True)).numpy()
            d_all, d_sub = agree(pred_sc, y, d["sub_s"], d["sub"][test]); dist_rows.append(dict(patient=p, lam=lam, fold=rep, w1_all_cells=d_all, w1_within_matched_subtypes=d_sub))
            thr = np.percentile(-own_score(a_val), 90); fl_sc = (-own_score(a_sc)) > thr; fl_te = (-own_score(a_test)) > thr
            flag_rows.append(dict(patient=p, lam=lam, fold=rep, flag_heldout_xenium=float(fl_te.mean()), flag_scrna=float(fl_sc.mean())))
            for t in sorted(set(d["sub_s"])): sub_rows.append(dict(patient=p, lam=lam, fold=rep, subtype=t, n_cells=int((d["sub_s"] == t).sum()), flagged=int(fl_sc[d["sub_s"] == t].sum()), xenium_cells=int((d["sub"][train_i] == t).sum())))
            ens[lam].append(pred_sc); flg[lam].append(fl_sc)
            print(p, rep, "lambda %g: w1 all %.3f matched %.3f | flag held-out %.3f scRNA %.3f | %.0fs" % (lam, d_all, d_sub, fl_te.mean(), fl_sc.mean(), time.time() - t0), flush=True)
    for lam in [0.0, 1.0]: cache[(p, lam)] = (np.mean(ens[lam], 0), np.sum(flg[lam], 0) >= 3)
    np.savez("cache_r3_%s.npz" % p, pred_aligned=cache[(p, 1.0)][0], flagged_aligned=cache[(p, 1.0)][1], pred_unaligned=cache[(p, 0.0)][0], flagged_unaligned=cache[(p, 0.0)][1], cell_id=d["cell_id_s"], subtype=d["sub_s"])
    # Xenium counterpart (all Xenium cells of the patient)
    n_per = {t: int((d["sub"] == t).sum()) for t in set(d["sub_s"])}; cells_in = np.mean([n_per.get(t, 0) >= 20 for t in d["sub_s"]]); subs_in = np.mean([n_per.get(t, 0) >= 20 for t in sorted(set(d["sub_s"]))])
    share_rows.append(dict(patient=p, scrna_cells=len(d["sub_s"]), scrna_subtypes=len(set(d["sub_s"])), share_cells_with_xenium_counterpart=cells_in, share_subtypes_with_xenium_counterpart=subs_in))
pd.DataFrame(dist_rows).to_csv("results_r3p_distance.csv", index=False); pd.DataFrame(flag_rows).to_csv("results_r3p_flags.csv", index=False); pd.DataFrame(sub_rows).to_csv("results_r3p_subtypes.csv", index=False); pd.DataFrame(share_rows).to_csv("results_r3p_counterpart.csv", index=False)"""),
("code", """dd = pd.DataFrame(dist_rows); fg = pd.DataFrame(flag_rows); sb = pd.DataFrame(sub_rows); sh = pd.DataFrame(share_rows)
print("Xenium counterpart:"); print(sh.round(3).to_string(index=False)); print()
print("within-subtype and all-cell distance (STEP6 definition, sd units; mean over five folds):"); print(dd.groupby(["patient", "lam"])[["w1_all_cells", "w1_within_matched_subtypes"]].mean().round(3).to_string()); print()
print("flag rate at the 10 percent validation threshold (DM log-likelihood):"); print(fg.groupby(["patient", "lam"])[["flag_heldout_xenium", "flag_scrna"]].mean().round(3).to_string())"""),
("code", """agg = sb[sb.lam == 1.0].groupby(["patient", "subtype"])[["flagged", "n_cells"]].sum(); agg["flag_rate"] = agg.flagged / agg.n_cells; agg["cells"] = agg.n_cells / 5
xc = sb[(sb.lam == 1.0)].groupby(["patient", "subtype"]).xenium_cells.mean(); agg["xenium_cells_train"] = xc
print("scRNA flag rate by subtype with alignment (lambda = 1), per patient:")
for p in PATS: print(p); print(agg.loc[p][["cells", "xenium_cells_train", "flag_rate"]].round(2).sort_values("flag_rate", ascending=False).to_string()); print()
agg.reset_index().to_csv("results_r3p_subtype_breakdown.csv", index=False)"""),
("code", """fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
for ax, p in zip(axes, PATS):
    a = agg.loc[p].sort_values("flag_rate", ascending=False); x = np.arange(len(a)); ax.bar(x, a.flag_rate, color=["tab:red" if v < 20 else "tab:blue" for v in a.xenium_cells_train])
    ax.set_xticks(x); ax.set_xticklabels(["%s\\n(n=%d, Xen %d)" % (t, c, v) for t, c, v in zip(a.index, a.cells, a.xenium_cells_train)], rotation=60, ha="right", fontsize=6); ax.set_title(p + " (red: fewer than 20 Xenium training cells)", fontsize=9)
axes[0].set_ylabel("fraction of the subtype flagged (aligned model)"); fig.tight_layout(); fig.savefig("fig_r3p_flags.png", dpi=150); plt.close(fig); print("saved fig_r3p_flags.png")"""),
]
build("step9_r3p_patients.ipynb", cells)
