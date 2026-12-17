"""Context features: ring composition builders, Harmony shared space with OT coupling, affinity-availability pi estimation."""

import numpy as np, torch
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA


def rings(xy, A, code, focal, K, r_in=50.0, r_mid=100.0, r_out=200.0):
    A1 = A[focal]
    A2 = (A1 @ A) > 0
    tree = cKDTree(xy)
    ann = np.zeros((len(focal), K), np.float32)
    rng_ = np.zeros_like(ann)
    for r, q in enumerate(focal):
        d = np.array(tree.query_ball_point(xy[q], r_out))
        dist = np.linalg.norm(xy[d] - xy[q], axis=1)
        excl = set(A1[r].indices) | set(A2[r].indices) | {q}
        inner = np.array(
            [c for c, dd in zip(d, dist) if r_in < dd <= r_mid and c not in excl], int
        )
        outer = d[dist > r_mid]
        for arr, M in ((inner, ann), (outer, rng_)):
            t = code[arr] if len(arr) else np.zeros(0, int)
            t = t[t >= 0]
            if len(t):
                M[r] = np.bincount(t, minlength=K) / len(t)
    return ann, rng_


def shared_space(X_ref, X_tgt, batch_ref=None, batch_tgt=None, n_pcs=50, seed=0):
    """Harmony on n_pcs PCs of the standardized expression; batch = patient (LOPO) or reference-vs-target (within patient). Returns (Z_ref, Z_tgt)."""
    import harmonypy as hm

    Xall = np.vstack([X_ref, X_tgt])
    pcs = PCA(n_pcs, random_state=seed).fit_transform(Xall)
    b = np.concatenate([batch_ref, batch_tgt])
    import pandas as pd

    ho = hm.run_harmony(
        pcs, pd.DataFrame({"batch": b}), "batch", max_iter_harmony=20, verbose=False
    )
    Z = np.asarray(ho.Z_corr)
    Z = Z.T if Z.shape[0] == pcs.shape[1] else Z
    return Z[: len(X_ref)].astype(np.float32), Z[len(X_ref) :].astype(np.float32)


def couple(
    Z_ref,
    Z_tgt,
    comp_ref,
    tot_ref,
    mode="balanced",
    eps=0.02,
    reg_m=1.0,
    chunk=2000,
    n_ref=8000,
    seed=0,
):
    """Entropic OT of target cells onto a reference subsample in the shared space; returns inherited composition and total."""
    import ot

    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Z_ref), min(n_ref, len(Z_ref)), replace=False)
    R = Z_ref[sub].astype(np.float64)
    C = comp_ref[sub].astype(np.float64)
    T = tot_ref[sub].astype(np.float64)
    out = np.zeros((len(Z_tgt), comp_ref.shape[1]))
    tout = np.zeros(len(Z_tgt))
    perm = rng.permutation(len(Z_tgt))
    a_ref = np.ones(len(R)) / len(R)
    for s in range(0, len(Z_tgt), chunk):
        idx = perm[s : s + chunk]
        Q = Z_tgt[idx].astype(np.float64)
        M = ot.dist(Q, R)
        M = M / M.mean()
        a = np.ones(len(idx)) / len(idx)
        if mode == "balanced":
            pi = ot.sinkhorn(a, a_ref, M, eps, numItermax=2000, stopThr=1e-7)
        else:
            pi = ot.unbalanced.sinkhorn_unbalanced(
                a, a_ref, M, eps, reg_m, numItermax=2000, stopThr=1e-7
            )
        w = pi.sum(1, keepdims=True)
        w = np.maximum(w, 1e-300)
        out[idx] = (pi @ C) / w
        tout[idx] = (pi @ T[:, None])[:, 0] / w[:, 0]
    return out.astype(np.float32), tout.astype(np.float32)


def log_affinity(net, Z):
    with torch.no_grad():
        return net.out(net.body(torch.as_tensor(Z)))[:, :11].numpy()


def predict_p(log_a, log_pi):
    z = log_a + log_pi
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def estimate_pi(log_a, pi0, iters=2000, tol=1e-10, damping=1.0):
    """transductive estimate of pi, labels unused: iterate pi <- mean over the target cells of softmax(log a + log pi) (the implied contact frequencies) until the mean predicted composition equals pi"""
    pi = pi0.copy()
    hist = []
    for it in range(iters):
        new = predict_p(log_a, np.log(np.maximum(pi, 1e-12))).mean(0)
        new = damping * new + (1 - damping) * pi
        d = np.abs(new - pi).max()
        pi = new
        hist.append(d)
        if d < tol:
            break
    return pi, it + 1, hist[-1]
