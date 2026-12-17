"""Noise ceiling of the neighbor-composition target: split-half correlation with Spearman-Brown correction."""

import numpy as np


def split_half_ceiling(
    A,
    code: np.ndarray,
    focal: np.ndarray,
    K: int,
    hold: np.ndarray,
    nsplit: int = 20,
    seed: int = 0,
) -> list:
    """per repeat ceiling (list of floats) for the focal cells; hold = (n_focal, repeats) bool"""
    rng = np.random.default_rng(seed)
    nf = len(focal)
    HA = np.zeros((nsplit, nf, K), np.float32)
    HB = np.zeros_like(HA)
    ok = np.zeros(nf, bool)
    for i, c in enumerate(focal):
        nb = A.indices[A.indptr[c] : A.indptr[c + 1]]
        t = code[nb]
        t = t[t >= 0]
        m = len(t)
        if m < 2:
            continue
        ok[i] = True
        h = m // 2
        for s in range(nsplit):
            p = rng.permutation(m)
            np.add.at(HA[s, i], t[p[:h]], 1.0 / h)
            np.add.at(HB[s, i], t[p[h : 2 * h]], 1.0 / h)
    out = []
    for r in range(hold.shape[1]):
        sel = hold[:, r] & ok
        rs = []
        for s in range(nsplit):
            a, b = (HA[s][sel] - HA[s][sel].mean(0)).ravel(), (
                HB[s][sel] - HB[s][sel].mean(0)
            ).ravel()
            rs.append(float(np.corrcoef(a, b)[0, 1]))
        rh = float(np.mean(rs))
        out.append(2 * rh / (1 + rh))
    return out
