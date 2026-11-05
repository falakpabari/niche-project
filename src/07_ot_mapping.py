"""Step 5: map held-out SNU21 myeloid cells onto training landmarks with fused Gromov-Wasserstein optimal transport (OTT-JAX, the solver backend of moscot),
hierarchical (niches first, then cells within niches) and flat. Same 5 spatial-block holdouts as step 4. Primary metrics: R2 of composition, neighbor hit rate.
Usage: 07_ot_mapping.py [--repeats 0 1 ...] [--grid small|test] [--methods hier flat]"""
import sys, os, time, threading, resource, argparse, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, harmonypy as hm
import jax.numpy as jnp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score
from ott.geometry import geometry
from ott.problems.quadratic import quadratic_problem
from ott.solvers.quadratic import gromov_wasserstein as gw
from ott.solvers.linear import sinkhorn
sys.path.insert(0, os.path.dirname(__file__))
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, nargs="*"); ap.add_argument("--grid", default="small"); ap.add_argument("--methods", nargs="*"); ap.add_argument("--configs", default=None, help="explicit configs: alpha,eps,structure,tau;alpha,eps,structure,tau;..."); ap.add_argument("--holdout", default="block", choices=["block", "random"]); ap.add_argument("--tag", default=""); ap.add_argument("--simvi", default=None, help="parquet of SIMVI latents (index = cell id) used as an additional continuous target"); ap.add_argument("--section", default=None); a_ = ap.parse_args()
cfg = load_config(); S4 = cfg["step4"]; S5 = cfg["step5"]; HD = chash(cfg, "data"); HG = chash(cfg, "data", "graph"); HS = chash(cfg, "data", "graph", "niches", "step4"); H5 = chash(cfg, "data", "graph", "niches", "step4", "step5")
SEC_OVERRIDE = a_.section; GR = S4["consensus_graphs"]; MODE = cfg["reporting"]["default_unlabeled_mode"]; KS = S4["fixed_k"]; H = S4["holdout"]; SEC = a_.section or S4["baseline_section"]; HK = S4["hit_k"]
reps = a_.repeats if a_.repeats is not None else list(range(H["repeats"])); methods = a_.methods or S5["methods"]
T1_ = 1.0
grid = [(float(c.split(",")[0]), float(c.split(",")[1]), c.split(",")[2], float(c.split(",")[3])) for c in a_.configs.split(";")] if a_.configs else [(0.5, 0.01, "euclid", T1_), (0.5, 0.01, "spath", T1_)] if a_.grid == "test" else [(0.05, 0.1, "euclid", T1_), (0.1, 0.1, "euclid", T1_), (0.3, 0.1, "euclid", T1_), (0.05, 0.01, "euclid", T1_)] if a_.grid == "diag" else [(al, ep, st, T1_) for st in S5["structure"] for ep in S5["epsilon_expand"] for al in S5["alpha_expand"]] if a_.grid == "expand" else [(al, ep, st, tu) for st in S5["tau_structure"] for tu in S5["tau_values"] for ep in S5["tau_epsilon"] for al in S5["tau_alpha"]] if a_.grid == "tau" else [(al, ep, st, T1_) for st in S5["structure"] for ep in S5["epsilon"] for al in S5["alpha"]]

# ---------------- data (identical construction to step 4)
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); Z = np.load(P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True)
sel = np.where(tab.section.values == SEC)[0]; sub = tab.iloc[sel].reset_index(drop=True)
full = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad")); pos = full.obs_names.get_indexer(sub.cell.values)
ad = full[sub.cell.values].copy(); ad.X = ad.layers["counts"].copy(); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad); X = np.asarray(ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32)
xy = sub[["x", "y"]].to_numpy(); n = len(sub); all_xy = full.obsm["spatial"]
SIM = pd.read_parquet(a_.simvi).reindex(sub.cell.values).to_numpy(dtype=np.float32) if a_.simvi else None
comp = {g: Z[f"{MODE}__{g}"][sel] for g in GR}; niche = {k: sub[f"niche_{MODE}_k{k}"].values for k in KS}
G = H["grid"]; tile = lambda p_: (np.clip(np.floor((p_[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G), 0, G - 1).astype(int) * G + np.clip(np.floor((p_[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G), 0, G - 1).astype(int))
tile_my = tile(xy); tile_all = tile(all_xy)
Gr = sp.load_npz(P(cfg, "intermediate", "graphs", f"{SEC}_delaunay_50_{HG}.npz")).tocoo(); elen = np.linalg.norm(all_xy[Gr.row] - all_xy[Gr.col], axis=1)
def holdout(rep):                                        # identical to step 4
    rng = np.random.default_rng(H["seed"] + rep); held = np.zeros(n, bool); tiles = []
    for t in rng.permutation(G ** 2):
        if (tile_my == t).sum() == 0: continue
        held |= tile_my == t; tiles.append(int(t))
        if held.mean() >= H["fraction"]: break
    return held, tiles
def holdout_any(rep):
    held, tiles = holdout(rep)
    if a_.holdout == "block": return held, tiles
    rng = np.random.default_rng(500 + rep); hr_ = np.zeros(n, bool); hr_[rng.choice(n, int(held.sum()), replace=False)] = True; return hr_, []
def cosine(Y, Yh): return float(np.mean((Y * Yh).sum(1) / np.maximum(np.linalg.norm(Y, axis=1) * np.linalg.norm(Yh, axis=1), 1e-12)))
def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
def hit_rate(true_xy, pred_xy, rng):
    a = cKDTree(true_xy).query(true_xy, k=HK + 1)[1][:, 1:]; pj = pred_xy + rng.normal(0, 1e-6, pred_xy.shape); b = cKDTree(pj).query(pj, k=HK + 1)[1][:, 1:]
    return float(np.mean([len(set(a[i]) & set(b[i])) / HK for i in range(len(a))]))
def entropy(Pm): Pm = np.clip(Pm, 1e-12, None); return -(Pm * np.log(Pm)).sum(1)

class Watchdog:
    def __init__(self, label): self.label = label; self.t = threading.Timer(S5["timeout_min"] * 60, self.fire)
    def fire(self): print(f"TIMEOUT: {self.label} exceeded {S5['timeout_min']} min; stopping the run for reporting", flush=True); os._exit(3)
    def __enter__(self): self.t.start(); return self
    def __exit__(self, *a): self.t.cancel()

def solve_fgw(Cx, Cy, Cxy, a, b, alpha, eps, tau=1.0):
    Cx = Cx / Cx.mean(); Cy = Cy / Cy.mean(); Cxy = Cxy / Cxy.mean()
    prob = quadratic_problem.QuadraticProblem(geometry.Geometry(cost_matrix=jnp.asarray(Cx)), geometry.Geometry(cost_matrix=jnp.asarray(Cy)), geom_xy=geometry.Geometry(cost_matrix=jnp.asarray(Cxy)),
                                              fused_penalty=(1 - alpha) / alpha, a=jnp.asarray(a), b=jnp.asarray(b), tau_a=1.0, tau_b=tau)   # source (held-out cells) fully conserved; target (landmarks) relaxed when tau < 1
    out = gw.GromovWasserstein(linear_solver=sinkhorn.Sinkhorn(max_iterations=S5["sinkhorn_max_iterations"], threshold=1e-3), epsilon=eps / alpha, max_iterations=S5["max_iterations"], threshold=1e-3)(prob)   # eps is defined on the convex cost alpha*GW + (1-alpha)*linear; OTT's fused cost is GW + penalty*linear = convex cost / alpha
    return np.asarray(out.matrix, dtype=np.float32), bool(out.converged)

# ---------------- results store (resumable)
suffix = ("_" + a_.tag) if a_.tag else ""; res_path = P(cfg, "results", f"step5_ot_{H5}{suffix}.csv"); done = set()
if os.path.exists(res_path):
    d0 = pd.read_csv(res_path)
    if "tau" not in d0: d0["tau"] = 1.0
    done = set(zip(d0.repeat, d0.method, d0.alpha, d0.epsilon, d0.structure, d0.tau, d0.metric.where(d0.metric == "seconds")))
def have(rep, m, al, ep, st, tu): return (rep, m, al, ep, st, tu, "seconds") in done
def write(rows): pd.DataFrame([{**r, "holdout": a_.holdout} for r in rows]).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)

for rep in reps:
    held, tiles = holdout_any(rep); tr = np.where(~held)[0]; te = np.where(held)[0]; rng = np.random.default_rng(100 + rep)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xs = np.clip((X - mu) / sd, -10, 10); pcs = PCA(S4["n_pcs"], random_state=0).fit(Xs[tr]).transform(Xs)
    ho = hm.run_harmony(pcs, pd.DataFrame({"batch": np.where(held, "heldout", "train")}), "batch", max_iter_harmony=10, verbose=False)
    E = np.asarray(ho.Z_corr); E = E.T if E.shape[0] == pcs.shape[1] and E.shape[1] == n else E
    lm = np.sort(np.random.default_rng(1000 + rep).choice(tr, min(S5["landmarks"], len(tr)), replace=False)); nl = len(lm)
    print(f"repeat {rep}: held-out {len(te)}, landmarks {nl} (of {len(tr)} training), tiles {tiles}", flush=True)
    Cx_all = cdist(E[te], E[te]).astype(np.float32); Cxy = cdist(E[te], E[lm], "sqeuclidean").astype(np.float32)
    # structure among landmarks
    Cy = {"euclid": cdist(xy[lm], xy[lm]).astype(np.float32)}
    need_spath = any(g_[2] == "spath" for g_ in grid)
    if need_spath:
        t0 = time.time(); keep = ~np.isin(tile_all, np.unique(tile_my[held])); em = keep[Gr.row] & keep[Gr.col]
        A = sp.csr_matrix((elen[em], (Gr.row[em], Gr.col[em])), shape=(len(all_xy),) * 2); A = A.maximum(A.T)
        cap = S5["geodesic_cap_um"]; D = np.empty((nl, nl), np.float32)
        for i0 in range(0, nl, 500):
            d_ = dijkstra(A, directed=False, indices=pos[lm[i0:i0 + 500]], limit=cap); D[i0:i0 + 500] = d_[:, pos[lm]]
        fin = np.isfinite(D); unreach = (~fin).mean(); D[~fin] = D[fin].max() * 1.3; Cy["spath"] = D; print(f"  geodesic distances among landmarks: {time.time()-t0:.0f}s, {unreach:.1%} unreachable (set to 1.3 x max), max finite {D[fin].max():.0f} um", flush=True)
    comp_l = {g: comp[g][lm] for g in GR}; lab_l = {k: niche[k][lm] for k in KS}; nich_l = lab_l[S5["coarse_k"]]; kcoarse = S5["coarse_k"]
    # metacells for hierarchical stage 1
    meta_id = np.zeros(nl, int); nxt = 0
    for c in sorted(set(nich_l)):
        idx = np.where(nich_l == c)[0]; kc = max(1, int(round(S5["n_metacells"] * len(idx) / nl))); km = KMeans(kc, n_init=3, random_state=0).fit(xy[lm[idx]]); meta_id[idx] = km.labels_ + nxt; nxt += kc
    M = nxt; meta_niche = np.array([nich_l[meta_id == m][0] for m in range(M)]); meta_E = np.stack([E[lm][meta_id == m].mean(0) for m in range(M)]); meta_xy = np.stack([xy[lm][meta_id == m].mean(0) for m in range(M)])
    meta_rep = np.array([np.where(meta_id == m)[0][np.argmin(((xy[lm][meta_id == m] - meta_xy[m]) ** 2).sum(1))] for m in range(M)])
    Cxy_meta = cdist(E[te], meta_E, "sqeuclidean").astype(np.float32); Cy_meta = {"euclid": cdist(meta_xy, meta_xy).astype(np.float32)}
    if need_spath: Cy_meta["spath"] = D[np.ix_(meta_rep, meta_rep)]
    # kNN-regression reference on the same landmark set
    nn = NearestNeighbors(n_neighbors=S4["knn_regression_k"]).fit(E[lm]); nb = nn.kneighbors(E[te])[1]
    def evaluate(T, label, extra):
        Tn = T / T.sum(1, keepdims=True); rows = []
        def rec(metric, v, graph="all", k=""): rows.append(dict(repeat=rep, **label, graph=graph, k=k, metric=metric, value=v))
        loc = Tn @ xy[lm]; rec("neighbor_hit_rate", hit_rate(xy[te], loc, rng)); rec("neighbor_hit_rate_argmax", hit_rate(xy[te], xy[lm][Tn.argmax(1)], rng))
        rec("loc_err_median_um", float(np.median(np.linalg.norm(loc - xy[te], axis=1)))); rec("loc_err_median_argmax_um", float(np.median(np.linalg.norm(xy[lm][Tn.argmax(1)] - xy[te], axis=1))))
        if SIM is not None: rec("r2_simvi_s", r2(SIM[te], Tn @ SIM[lm]))
        for g in GR:
            Y = comp[g][te]; Yh = Tn @ comp_l[g]; rec("r2", r2(Y, Yh), g); rec("cosine", cosine(Y, Yh), g)
        for k in KS:
            ks_ = sorted(set(lab_l[k])); Pk = np.stack([Tn[:, lab_l[k] == c].sum(1) for c in ks_], 1); pred = np.array(ks_)[Pk.argmax(1)]; yt = niche[k][te]
            rec("niche_accuracy", accuracy_score(yt, pred), "all", k); rec("niche_macro_f1", f1_score(yt, pred, average="macro"), "all", k); rec("niche_entropy_mean", float(entropy(Pk).mean()), "all", k)
        rec("row_entropy_mean", float(entropy(Tn).mean())); return rows
    knn_key = (rep, "knn-regression-landmarks", 0, 0, "none", 1.0, "seconds")
    if knn_key not in done:
        Tk = np.zeros((len(te), nl), np.float32); np.put_along_axis(Tk, nb, 1.0, axis=1)
        write(evaluate(Tk, dict(method="knn-regression-landmarks", alpha=0, epsilon=0, structure="none", tau=1.0), {}) + [dict(repeat=rep, method="knn-regression-landmarks", alpha=0, epsilon=0, structure="none", tau=1.0, graph="all", k="", metric="seconds", value=0.0)]); done.add(knn_key)
    ref_key = (rep, "permuted-landmarks", 0, 0, "none", 1.0, "seconds")
    if ref_key not in done:
        Tp = np.zeros((len(te), nl), np.float32); Tp[np.arange(len(te)), rng.integers(0, nl, len(te))] = 1.0
        write(evaluate(Tp, dict(method="permuted-landmarks", alpha=0, epsilon=0, structure="none", tau=1.0), {}) + [dict(repeat=rep, method="permuted-landmarks", alpha=0, epsilon=0, structure="none", tau=1.0, graph="all", k="", metric="seconds", value=0.0)]); done.add(ref_key)
    full_key = (rep, "knn-regression-full", 0, 0, "none", 1.0, "seconds")
    if full_key not in done:
        nbf = NearestNeighbors(n_neighbors=S4["knn_regression_k"]).fit(E[tr]).kneighbors(E[te])[1]; nbf = tr[nbf]; rows_ = []
        def rec_(metric, v, graph="all", k=""): rows_.append(dict(repeat=rep, method="knn-regression-full", alpha=0, epsilon=0, structure="none", tau=1.0, graph=graph, k=k, metric=metric, value=v))
        locf = xy[nbf].mean(1); rec_("neighbor_hit_rate", hit_rate(xy[te], locf, rng)); rec_("loc_err_median_um", float(np.median(np.linalg.norm(locf - xy[te], axis=1))))
        for g in GR: rec_("r2", r2(comp[g][te], comp[g][nbf].mean(1)), g)
        if SIM is not None: rec_("r2_simvi_s", r2(SIM[te], SIM[nbf].mean(1)))
        rows_.append(dict(repeat=rep, method="knn-regression-full", alpha=0, epsilon=0, structure="none", tau=1.0, graph="all", k="", metric="seconds", value=0.0)); write(rows_); done.add(full_key)
    # ---------------- sweep
    for (alpha, eps, st, tu) in grid:
        for meth in methods:
            if have(rep, meth, alpha, eps, st, tu): continue
            lab = dict(method=meth, alpha=alpha, epsilon=eps, structure=st, tau=tu); t1 = time.time(); conv = True
            with Watchdog(f"rep {rep} {meth} alpha={alpha} eps={eps} {st} tau={tu}"):
                if meth == "flat":
                    T, conv = solve_fgw(Cx_all, Cy[st], Cxy, np.ones(len(te), np.float32) / len(te), np.ones(nl, np.float32) / nl, alpha, eps, tu)
                else:
                    T1, c1 = solve_fgw(Cx_all, Cy_meta[st], Cxy_meta, np.ones(len(te), np.float32) / len(te), np.ones(M, np.float32) / M, alpha, eps, tu); conv = c1
                    cl = sorted(set(nich_l)); p = np.stack([T1[:, meta_niche == c].sum(1) for c in cl], 1); p = p / p.sum(1, keepdims=True); T = np.zeros((len(te), nl), np.float32)
                    for ci, c in enumerate(cl):
                        S = np.where(p[:, ci] >= S5["soft_niche_threshold"])[0]; Lc = np.where(nich_l == c)[0]
                        if len(S) == 0 or len(Lc) == 0: continue
                        a = (p[S, ci] / p[S, ci].sum()).astype(np.float32); T2, c2 = solve_fgw(Cx_all[np.ix_(S, S)], Cy[st][np.ix_(Lc, Lc)], Cxy[np.ix_(S, Lc)], a, np.ones(len(Lc), np.float32) / len(Lc), alpha, eps, tu); conv &= c2
                        T[np.ix_(S, Lc)] += (T2 / T2.sum(1, keepdims=True)) * p[S, ci][:, None]
                    T = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
            secs = time.time() - t1; rows = evaluate(T, lab, {}); mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            rows += [dict(repeat=rep, **lab, graph="all", k="", metric=m_, value=v_) for m_, v_ in [("seconds", secs), ("converged", float(conv)), ("peak_rss_gb", mem)]]
            write(rows); done.add((rep, meth, alpha, eps, st, tu, "seconds"))
            r2v = [r["value"] for r in rows if r["metric"] == "r2" and r["graph"] == GR[0]][0]; hv = [r["value"] for r in rows if r["metric"] == "neighbor_hit_rate"][0]
            print(f"  rep {rep} {meth:4s} alpha={alpha} eps={eps} {st:6s} tau={tu}: {secs:6.0f}s conv={conv} R2={r2v:.3f} hit={hv:.4f} rss={mem:.1f}GB", flush=True)
print("STEP5 done")
