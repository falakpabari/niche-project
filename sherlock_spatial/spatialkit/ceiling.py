"""Noise ceiling of a neighborhood-derived target: split each cell's neighbors at random into two disjoint halves, compute the target from each half, and measure
how well one half predicts the other (R2) and their pooled correlation r; the Spearman-Brown correction 2r/(1+r) estimates the reliability of the full neighborhood.
A model's R2 is reported as a fraction of this ceiling (in the 4480 results: composition 0.41 block / 0.43 random; SIMVI shift 0.80 / 0.82)."""
import numpy as np

def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
def spearman_brown(r): return 2 * r / (1 + r)

def split_half_ceiling(neighbor_lists, labels, n_types, n_splits=20, seed=0, held=None):
    """neighbor_lists: list (per cell) of neighbor index arrays; labels: int array (-1 = unannotated). Returns dict(r2, r, spearman_brown) on cells with >= 2 annotated neighbors
    (restricted to the boolean mask `held` if given)."""
    rng = np.random.default_rng(seed); n = len(neighbor_lists); HA = np.zeros((n_splits, n, n_types)); HB = np.zeros_like(HA); ok = np.zeros(n, bool)
    for i, nb in enumerate(neighbor_lists):
        t = labels[nb]; t = t[t >= 0]
        if len(t) < 2: continue
        ok[i] = True
        for s in range(n_splits):
            p = rng.permutation(len(t)); a, b = t[p[: len(t) // 2]], t[p[len(t) // 2: 2 * (len(t) // 2)]]
            HA[s, i] = np.bincount(a, minlength=n_types) / len(a); HB[s, i] = np.bincount(b, minlength=n_types) / len(b)
    m = ok if held is None else ok & held
    r2s = np.mean([(r2(HB[s][m], HA[s][m]) + r2(HA[s][m], HB[s][m])) / 2 for s in range(n_splits)])
    r = float(np.mean([np.corrcoef((HA[s][m] - HA[s][m].mean(0)).ravel(), (HB[s][m] - HB[s][m].mean(0)).ravel())[0, 1] for s in range(n_splits)]))
    return dict(r2=float(r2s), r=r, spearman_brown=spearman_brown(r), n_cells=int(m.sum()))
