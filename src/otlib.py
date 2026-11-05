"""OT helpers (fused Gromov-Wasserstein with OTT-JAX, flat and hierarchical), extracted from 12_scrna_to_xenium.py so that other scripts can import them."""
import numpy as np, jax.numpy as jnp
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from ott.geometry import geometry
from ott.problems.quadratic import quadratic_problem
from ott.solvers.quadratic import gromov_wasserstein as gw
from ott.solvers.linear import sinkhorn
S5 = None
def configure(cfg): global S5; S5 = cfg["step5"]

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
