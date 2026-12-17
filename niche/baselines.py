"""Baselines: kNN regression, ridge, subtype-mean floor, Tangram-style mapping and fused Gromov-Wasserstein OT mapping."""

import numpy as np, torch, torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from niche.model import stats, zs

S5 = None


def knn_predict(Xtr, Ytr, Xte, k=15, n_pcs=30, seed=0):
    mu, sd = stats(Xtr)
    p = PCA(n_pcs, random_state=seed).fit(zs(Xtr, mu, sd))
    Ptr, Pte = p.transform(zs(Xtr, mu, sd)), p.transform(zs(Xte, mu, sd))
    idx = NearestNeighbors(n_neighbors=k).fit(Ptr).kneighbors(Pte)[1]
    return Ytr[idx].mean(1)


# PCA on raw (unstandardized) expression with a fixed seed: the variant used by the LOPO notebooks (E9/E10 lopo_lib); knn_predict is the standardized variant of the external pipelines.


def knn_predict_raw(Xtr, Ctr, Xte, k=15):
    pca = PCA(30, random_state=0).fit(Xtr)
    nb = (
        NearestNeighbors(n_neighbors=k)
        .fit(pca.transform(Xtr))
        .kneighbors(pca.transform(Xte))[1]
    )
    return Ctr[nb].mean(1)


def ridge_predict(Xtr, Ytr, Xte, fit, val, alphas=(10, 100, 1000, 1e4, 1e5)):
    mu, sd = stats(Xtr[fit])
    best = max(
        alphas,
        key=lambda a: -(
            (
                Ridge(alpha=a)
                .fit(zs(Xtr[fit], mu, sd), Ytr[fit])
                .predict(zs(Xtr[val], mu, sd))
                - Ytr[val]
            )
            ** 2
        ).sum(),
    )
    m = Ridge(alpha=best).fit(zs(Xtr, mu, sd), Ytr)
    return m.predict(zs(Xte, mu, sd)), best


def floor_predict(
    sub_tr: np.ndarray, Ytr: np.ndarray, sub_te: np.ndarray
) -> np.ndarray:
    means = {s: Ytr[sub_tr == s].mean(0) for s in set(sub_tr)}
    g = Ytr.mean(0)
    return np.array([means.get(s, g) for s in sub_te])


def tangram_map(Sq, G, seed, steps=200, lr=0.1, lam_d=1.0):
    """Tangram objective (Biancalani et al. 2021, cells mode): gene-wise and cell-wise cosine similarity plus a uniform-density KL term; M is a softmax over the reference cells"""
    torch.manual_seed(seed)
    S = torch.tensor(Sq)
    Gt = torch.tensor(G)
    W = torch.randn(len(S), len(Gt), requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    d = torch.full((len(Gt),), 1.0 / len(Gt))
    for it in range(steps):
        M = torch.softmax(W, dim=1)
        Gp = M.T @ S
        g1 = F.cosine_similarity(Gp, Gt, dim=0).mean()
        g2 = F.cosine_similarity(Gp, Gt, dim=1).mean()
        m = M.mean(0)
        kl = (m * (torch.log(m + 1e-12) - torch.log(d))).sum()
        loss = -g1 - g2 + lam_d * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.softmax(W, dim=1).numpy()


def tangram_predict(Xq, Xref, Yref, seed, chunk=2000, n_ref=5000):
    rng = np.random.default_rng(seed)
    ref = rng.choice(len(Xref), min(n_ref, len(Xref)), replace=False)
    out = np.zeros((len(Xq), Yref.shape[1]), np.float32)
    for s in range(0, len(Xq), chunk):
        M = tangram_map(Xq[s : s + chunk], Xref[ref], seed)
        out[s : s + chunk] = M @ Yref[ref]
    return out


def configure(cfg):
    global S5
    S5 = cfg["step5"]


def solve_fgw(Cx, Cy, Cxy, a, b, alpha, eps, tau):
    import jax.numpy as jnp
    from ott.geometry import geometry
    from ott.problems.quadratic import quadratic_problem
    from ott.solvers.quadratic import gromov_wasserstein as gw
    from ott.solvers.linear import sinkhorn

    Cx = Cx / Cx.mean()
    Cy = Cy / Cy.mean()
    Cxy = Cxy / Cxy.mean()
    prob = quadratic_problem.QuadraticProblem(
        geometry.Geometry(cost_matrix=jnp.asarray(Cx)),
        geometry.Geometry(cost_matrix=jnp.asarray(Cy)),
        geom_xy=geometry.Geometry(cost_matrix=jnp.asarray(Cxy)),
        fused_penalty=(1 - alpha) / alpha,
        a=jnp.asarray(a),
        b=jnp.asarray(b),
        tau_a=1.0,
        tau_b=tau,
    )
    out = gw.GromovWasserstein(
        linear_solver=sinkhorn.Sinkhorn(
            max_iterations=S5["sinkhorn_max_iterations"], threshold=1e-3
        ),
        epsilon=eps / alpha,
        max_iterations=S5["max_iterations"],
        threshold=1e-3,
    )(prob)
    return np.asarray(out.matrix, dtype=np.float32), bool(out.converged)


def map_cells(E_src, E_lm, xy_lm, nich_lm, alpha, eps, tau, method):
    """E_src: source embedding (n_s x d), E_lm: landmark embedding, nich_lm: landmark niche labels at coarse k. Returns row-normalized plan (n_s x n_lm)."""
    ns, nl = len(E_src), len(E_lm)
    Cx = cdist(E_src, E_src).astype(np.float32)
    Cxy = cdist(E_src, E_lm, "sqeuclidean").astype(np.float32)
    Cy = cdist(xy_lm, xy_lm).astype(np.float32)
    if method == "flat":
        T, _ = solve_fgw(
            Cx,
            Cy,
            Cxy,
            np.ones(ns, np.float32) / ns,
            np.ones(nl, np.float32) / nl,
            alpha,
            eps,
            tau,
        )
        return T / T.sum(1, keepdims=True)
    meta_id = np.zeros(nl, int)
    nxt = 0
    for c in sorted(set(nich_lm)):
        idx = np.where(nich_lm == c)[0]
        kc = max(1, int(round(S5["n_metacells"] * len(idx) / nl)))
        meta_id[idx] = (
            KMeans(kc, n_init=3, random_state=0).fit(xy_lm[idx]).labels_ + nxt
        )
        nxt += kc
    Mn = nxt
    mn = np.array([nich_lm[meta_id == m][0] for m in range(Mn)])
    mE = np.stack([E_lm[meta_id == m].mean(0) for m in range(Mn)])
    mxy = np.stack([xy_lm[meta_id == m].mean(0) for m in range(Mn)])
    T1, _ = solve_fgw(
        Cx,
        cdist(mxy, mxy).astype(np.float32),
        cdist(E_src, mE, "sqeuclidean").astype(np.float32),
        np.ones(ns, np.float32) / ns,
        np.ones(Mn, np.float32) / Mn,
        alpha,
        eps,
        tau,
    )
    cl = sorted(set(nich_lm))
    p = np.stack([T1[:, mn == c].sum(1) for c in cl], 1)
    p = p / p.sum(1, keepdims=True)
    T = np.zeros((ns, nl), np.float32)
    for ci, c in enumerate(cl):
        S = np.where(p[:, ci] >= S5["soft_niche_threshold"])[0]
        Lc = np.where(nich_lm == c)[0]
        if len(S) == 0 or len(Lc) == 0:
            continue
        T2, _ = solve_fgw(
            Cx[np.ix_(S, S)],
            Cy[np.ix_(Lc, Lc)],
            Cxy[np.ix_(S, Lc)],
            (p[S, ci] / p[S, ci].sum()).astype(np.float32),
            np.ones(len(Lc), np.float32) / len(Lc),
            alpha,
            eps,
            tau,
        )
        T[np.ix_(S, Lc)] += (T2 / T2.sum(1, keepdims=True)) * p[S, ci][:, None]
    return T / np.maximum(T.sum(1, keepdims=True), 1e-12)
