"""Step 6a: map the matched scRNA myeloid cells of one patient onto that patient's Xenium myeloid cells (fused GW, one fixed config, no tuning).
Reports predicted niche distribution of the scRNA cells vs the true niche distribution of the Xenium cells, overall and per subtype, and how many cells would abstain
at niche-entropy thresholds 0.5, 1.0, 1.5 nats; a reference run maps held-out Xenium cells (spatial-block repeat 0) the same way.
Usage: 12_scrna_to_xenium.py --section SNU21 --patient SNU21 --ids SNU21 SNU21accutase --alpha 0.1 --eps 0.1 --tau 0.1 --method hier"""
import sys, os, time, argparse, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, harmonypy as hm
import jax.numpy as jnp
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from ott.geometry import geometry
from ott.problems.quadratic import quadratic_problem
from ott.solvers.quadratic import gromov_wasserstein as gw
from ott.solvers.linear import sinkhorn
sys.path.insert(0, os.path.dirname(__file__))
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--section", required=True); ap.add_argument("--patient", required=True); ap.add_argument("--ids", nargs="+", required=True)
ap.add_argument("--alpha", type=float, required=True); ap.add_argument("--eps", type=float, required=True); ap.add_argument("--tau", type=float, required=True); ap.add_argument("--method", default="hier"); ap.add_argument("--tag", default=""); a_ = ap.parse_args()
cfg = load_config(); S4 = cfg["step4"]; S5 = cfg["step5"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); MODE = cfg["reporting"]["default_unlabeled_mode"]; KS = S4["fixed_k"]; R = cfg["paths"]["root"]
H = S4["holdout"]; G = H["grid"]
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); sub = tab[tab.section == a_.section].reset_index(drop=True); n = len(sub)
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{a_.section}_{HD}.h5ad")); ad = ad[sub.cell.values].copy(); ad.X = ad.layers["counts"].copy(); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
genes_x = list(ad.var_names); X = np.asarray(ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32); xy = sub[["x", "y"]].to_numpy(); niche = {k: sub[f"niche_{MODE}_k{k}"].values for k in KS}
# ---- scRNA side
SD = os.path.join(R, "data", "scrna"); M = sp.load_npz(os.path.join(SD, "scrna_subset.npz")).tocsr(); genes_s = open(os.path.join(SD, "genes.txt")).read().split("\n"); meta = pd.read_csv(os.path.join(SD, "meta.csv"), index_col=0)
myel = {"microglia", "macrophage", "monocyte", "DC", "granulocyte"}; keep = np.where(meta.ID1.isin(a_.ids).values & meta["Major.celltype"].isin(myel).values)[0]; meta = meta.iloc[keep]; M = M[keep]
shared = [g for g in genes_x if g in set(genes_s)]; gi_x = [genes_x.index(g) for g in shared]; gi_s = [genes_s.index(g) for g in shared]
Ms = M[:, gi_s].toarray(); cpm = np.where(Ms > 0, np.power(2.0, Ms), 0.0); cpm = cpm / np.maximum(cpm.sum(1, keepdims=True), 1e-9) * 1e4; Xs = np.log1p(cpm).astype(np.float32)   # renormalize over the shared panel genes like the Xenium side
Xx = X[:, gi_x]; print(f"patient {a_.patient}: Xenium myeloid cells {n}, scRNA myeloid cells {len(meta)}, shared genes {len(shared)}", flush=True)

def entropy(Pm): Pm = np.clip(Pm, 1e-12, None); return -(Pm * np.log(Pm)).sum(1)
def solve_fgw(Cx, Cy, Cxy, a, b, alpha, eps, tau):
    Cx = Cx / Cx.mean(); Cy = Cy / Cy.mean(); Cxy = Cxy / Cxy.mean()
    prob = quadratic_problem.QuadraticProblem(geometry.Geometry(cost_matrix=jnp.asarray(Cx)), geometry.Geometry(cost_matrix=jnp.asarray(Cy)), geom_xy=geometry.Geometry(cost_matrix=jnp.asarray(Cxy)), fused_penalty=(1 - alpha) / alpha, a=jnp.asarray(a), b=jnp.asarray(b), tau_a=1.0, tau_b=tau)
    out = gw.GromovWasserstein(linear_solver=sinkhorn.Sinkhorn(max_iterations=S5["sinkhorn_max_iterations"], threshold=1e-3), epsilon=eps / alpha, max_iterations=S5["max_iterations"], threshold=1e-3)(prob)
    return np.asarray(out.matrix, dtype=np.float32), bool(out.converged)
def map_cells(E_src, E_lm, xy_lm, nich_lm, alpha, eps, tau, method):
    """E_src: source embedding (n_s x d), E_lm: landmark embedding, nich_lm: landmark niche labels at coarse k. Returns row-normalized plan (n_s x n_lm)."""
    ns, nl = len(E_src), len(E_lm); Cx = cdist(E_src, E_src).astype(np.float32); Cxy = cdist(E_src, E_lm, "sqeuclidean").astype(np.float32); Cy = cdist(xy_lm, xy_lm).astype(np.float32)
    if method == "flat": T, _ = solve_fgw(Cx, Cy, Cxy, np.ones(ns, np.float32) / ns, np.ones(nl, np.float32) / nl, alpha, eps, tau); return T / T.sum(1, keepdims=True)
    meta_id = np.zeros(nl, int); nxt = 0
    for c in sorted(set(nich_lm)):
        idx = np.where(nich_lm == c)[0]; kc = max(1, int(round(S5["n_metacells"] * len(idx) / nl))); meta_id[idx] = KMeans(kc, n_init=3, random_state=0).fit(xy_lm[idx]).labels_ + nxt; nxt += kc
    Mn = nxt; mn = np.array([nich_lm[meta_id == m][0] for m in range(Mn)]); mE = np.stack([E_lm[meta_id == m].mean(0) for m in range(Mn)]); mxy = np.stack([xy_lm[meta_id == m].mean(0) for m in range(Mn)])
    T1, _ = solve_fgw(Cx, cdist(mxy, mxy).astype(np.float32), cdist(E_src, mE, "sqeuclidean").astype(np.float32), np.ones(ns, np.float32) / ns, np.ones(Mn, np.float32) / Mn, alpha, eps, tau)
    cl = sorted(set(nich_lm)); p = np.stack([T1[:, mn == c].sum(1) for c in cl], 1); p = p / p.sum(1, keepdims=True); T = np.zeros((ns, nl), np.float32)
    for ci, c in enumerate(cl):
        S = np.where(p[:, ci] >= S5["soft_niche_threshold"])[0]; Lc = np.where(nich_lm == c)[0]
        if len(S) == 0 or len(Lc) == 0: continue
        T2, _ = solve_fgw(Cx[np.ix_(S, S)], Cy[np.ix_(Lc, Lc)], Cxy[np.ix_(S, Lc)], (p[S, ci] / p[S, ci].sum()).astype(np.float32), np.ones(len(Lc), np.float32) / len(Lc), alpha, eps, tau)
        T[np.ix_(S, Lc)] += (T2 / T2.sum(1, keepdims=True)) * p[S, ci][:, None]
    return T / np.maximum(T.sum(1, keepdims=True), 1e-12)
def niche_dist(T, nich_lm, k_labels):
    cl = sorted(set(k_labels)); return np.stack([T[:, k_labels == c].sum(1) for c in cl], 1), cl

rng = np.random.default_rng(7); rows = []
def run(src_X, tr_idx, lm_seed, label, src_meta=None):
    """Embed (PCA on training Xenium, Harmony platform alignment) and map src_X onto 6000 random landmarks of tr_idx."""
    mu, sd = Xx[tr_idx].mean(0), Xx[tr_idx].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10); pca = PCA(S4["n_pcs"], random_state=0).fit(z(Xx[tr_idx]))
    P_all = np.vstack([pca.transform(z(Xx[tr_idx])), pca.transform(z(src_X))]); batch = np.array(["xenium"] * len(tr_idx) + ["source"] * len(src_X))
    ho = hm.run_harmony(P_all, pd.DataFrame({"batch": batch}), "batch", max_iter_harmony=10, verbose=False); Eh = np.asarray(ho.Z_corr); Eh = Eh.T if Eh.shape[0] == P_all.shape[1] else Eh
    Etr, Esrc = Eh[:len(tr_idx)], Eh[len(tr_idx):]; lm = np.sort(np.random.default_rng(lm_seed).choice(len(tr_idx), min(S5["landmarks"], len(tr_idx)), replace=False))
    t0 = time.time(); T = map_cells(Esrc, Etr[lm], xy[tr_idx][lm], niche[S5["coarse_k"]][tr_idx][lm], a_.alpha, a_.eps, a_.tau, a_.method); print(f"  {label}: mapped {len(src_X)} cells in {time.time()-t0:.0f}s", flush=True)
    out = {}
    for k in KS:
        D, cl = niche_dist(T, None, niche[k][tr_idx][lm]); out[k] = (D, cl)
    return T, out, tr_idx[lm]
all_idx = np.arange(n)
T_s, out_s, lm_s = run(Xs, all_idx, 11, "scRNA -> Xenium")
# reference: held-out Xenium cells (spatial-block repeat 0), same code path
tile_my = np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1) * G + np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1)
rr = np.random.default_rng(H["seed"]); held = np.zeros(n, bool)
for t in rr.permutation(G ** 2):
    if (tile_my == t).sum() == 0: continue
    held |= tile_my == t
    if held.mean() >= H["fraction"]: break
T_h, out_h, _ = run(Xx[held], np.where(~held)[0], 12, "held-out Xenium (reference)")
# ---- reports
res = []
for k in KS:
    Ds, cl = out_s[k]; Dh, _ = out_h[k]; true = np.array([(niche[k] == c).mean() for c in cl]); heldtrue = np.array([(niche[k][held] == c).mean() for c in cl])
    pred_s = Ds.mean(0); pred_h = Dh.mean(0)
    tv = lambda p, q: 0.5 * np.abs(p - q).sum()
    res.append(dict(patient=a_.patient, k=k, what="niche distribution", **{f"niche{c}_true_xenium": true[i] for i, c in enumerate(cl)}, **{f"niche{c}_pred_scrna": pred_s[i] for i, c in enumerate(cl)}, tv_scrna_vs_true=tv(pred_s, true),
                    tv_heldout_pred_vs_true=tv(pred_h, heldtrue), mean_entropy_scrna=float(entropy(Ds).mean()), mean_entropy_heldout=float(entropy(Dh).mean()), n_scrna=len(Xs), n_xenium=n,
                    **{f"abstain_scrna_{t}": float((entropy(Ds) > t).mean()) for t in (0.5, 1.0, 1.5)}, **{f"abstain_heldout_{t}": float((entropy(Dh) > t).mean()) for t in (0.5, 1.0, 1.5)}, max_entropy=float(np.log(len(cl)))))
pd.DataFrame(res).to_csv(P(cfg, "results", f"step6_scrna_{a_.patient}{a_.tag}.csv"), index=False)
# per-subtype niche distribution (k = coarse k): scRNA-mapped vs Xenium true
kc = S5["coarse_k"]; Ds, cl = out_s[kc]; sc_type = meta["celltype"].values; xe_type = sub.subtype.astype(str).str.strip().values; r2 = []
for t in sorted(set(sc_type) & set(xe_type)):
    ms = sc_type == t; mx = xe_type == t
    if ms.sum() < 10 or mx.sum() < 20: continue
    r2.append(dict(patient=a_.patient, subtype=t, n_scrna=int(ms.sum()), n_xenium=int(mx.sum()), **{f"pred_scrna_niche{c}": Ds[ms, i].mean() for i, c in enumerate(cl)}, **{f"true_xenium_niche{c}": float((niche[kc][mx] == c).mean()) for c in cl},
                   tv=0.5 * float(np.abs(Ds[ms].mean(0) - np.array([(niche[kc][mx] == c).mean() for c in cl])).sum())))
pd.DataFrame(r2).to_csv(P(cfg, "results", f"step6_scrna_{a_.patient}_by_subtype{a_.tag}.csv"), index=False)
np.savez_compressed(P(cfg, "intermediate", "niches", f"step6_scrna_niche_probs_{a_.patient}{a_.tag}.npz"), k4=out_s[4][0], k5=out_s[5][0] if 5 in out_s else out_s[4][0], cells=np.array(meta.index))
print(pd.DataFrame(res).round(3).T.to_string()); print(pd.DataFrame(r2).round(3).to_string(index=False)); print("STEP6a done")
