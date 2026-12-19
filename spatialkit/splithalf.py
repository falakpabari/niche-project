"""Noise ceilings: split-half reliability with Spearman-Brown, matched to the score type. The single source for both repos.

ONE ceiling function, two outputs:   ceiling(rho, score="r2")  -> reliability  2 rho / (1 + rho)         (Spearman-Brown)
                                     ceiling(rho, score="r")   -> sqrt(reliability)
rho = split-half correlation of the noisy target (mean over random half-splits). 2 rho / (1 + rho) is the reliability of the full-sample target, i.e. the share of its
variance that is signal. A score that is a variance explained (R2, R2-like fractions) is bounded by the reliability; a score that is a correlation with the truth
(Pearson/Spearman r, contrast r) is bounded by its square root. legacy=True returns the reliability for every score type (the pre-matching behaviour; r / reliability).

Two estimators of rho live here:
  * neighborhood composition target (4480): each cell's annotated neighbors are split at random into two disjoint halves, the composition is computed from each half, and
    rho is the correlation of the two (centered) composition matrices over the held-out cells  -> split_half_ceiling, split_half_reliability
  * label-effect contrast (sherlock-spatial): cells are split at random into two halves, label-minus-NTC effects computed on each, rho = correlation of the two effect
    matrices (contrast: columns centered across labels; pooled: not)  -> half_rho, ceilings_int, ceilings
"""
import numpy as np, scipy.sparse as sp

N_HALF = 50          # random cell half-splits of the contrast ceiling (sherlock-spatial default; the committed 'paper' scripts pass n=20 where they were run with 20)


# ---------------- the ceiling function
def reliability(rho):
    """Spearman-Brown: reliability of the full-sample target from the split-half correlation rho. NaN if rho <= 0. Scalars or arrays."""
    if np.ndim(rho) == 0:
        rho = float(rho); return 2 * rho / (1 + rho) if rho > 0 else float("nan")
    rho = np.asarray(rho, float); return np.where(rho > 0, 2 * rho / (1 + np.where(rho > 0, rho, 0.0)), np.nan)

def ceiling(rho, score="r2", legacy=False):
    """Matched noise ceiling for a score type. score='r2' (variance explained) -> reliability; score='r' (correlation) -> sqrt(reliability).
    legacy=True: reliability for any score (what a correlation divided by the reliability used to do)."""
    s = reliability(rho)
    if legacy or score == "r2": return s
    if score == "r": return float(np.sqrt(s)) if np.ndim(s) == 0 else np.sqrt(s)
    raise ValueError("score must be 'r2' or 'r', got %r" % (score,))

def ceiling_bound(rho): return ceiling(rho, "r")                       # score-type r, as used by every sherlock-spatial script
def bound_from_reliability(sb):                                        # re-score a stored Spearman-Brown reliability (e.g. from a SHERLOCK run) with the matched r bound
    return float(np.sqrt(sb)) if sb == sb and sb > 0 else float("nan")
def spearman_brown(r): return 2 * r / (1 + r)                          # raw formula, no NaN guard (kept for the legacy 4480 call sites)
def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


# ---------------- neighborhood-composition target (4480)
def split_half_halves(neighbor_lists, labels, n_types, n_splits, seed, order, dtype):
    """Disjoint random neighbor halves for every cell with >= 2 annotated neighbors. order='cell': cells outer, splits inner (spatialkit / niche.evaluate default);
    order='split': splits outer, cells inner (the draw order of the 4480 prepare_gbm noise_ceiling step; same distribution, different random numbers)."""
    labels = np.asarray(labels); rng = np.random.default_rng(seed); n = len(neighbor_lists)
    HA = np.zeros((n_splits, n, n_types), dtype); HB = np.zeros_like(HA); ok = np.zeros(n, bool)
    T = []
    for i, nb in enumerate(neighbor_lists):
        t = labels[nb]; t = t[t >= 0]; T.append(t); ok[i] = len(t) >= 2
    def draw(s, i):
        t = T[i]; h = len(t) // 2; p = rng.permutation(len(t)); np.add.at(HA[s, i], t[p[:h]], 1.0 / h); np.add.at(HB[s, i], t[p[h: 2 * h]], 1.0 / h)
    if order == "cell":
        for i in np.where(ok)[0]:
            for s in range(n_splits): draw(s, i)
    elif order == "split":
        for s in range(n_splits):
            for i in np.where(ok)[0]: draw(s, i)
    else: raise ValueError(order)
    return HA, HB, ok

def split_half_stats(HA, HB, m):
    """dict(r2, r, spearman_brown, n_cells) of the half compositions HA, HB (n_splits x n x K) over the cells selected by the bool mask m (r2 symmetrized, r = mean split correlation)."""
    r = _mean_r(HA, HB, m); r2s = np.mean([(r2(HB[s][m], HA[s][m]) + r2(HA[s][m], HB[s][m])) / 2 for s in range(len(HA))])
    return dict(r2=float(r2s), r=r, spearman_brown=spearman_brown(r), n_cells=int(m.sum()))

def _mean_r(HA, HB, m):
    return float(np.mean([np.corrcoef((HA[s][m] - HA[s][m].mean(0)).ravel(), (HB[s][m] - HB[s][m].mean(0)).ravel())[0, 1] for s in range(len(HA))]))

def split_half_ceiling(neighbor_lists, labels, n_types, n_splits=20, seed=0, held=None, order="cell", dtype=np.float64):
    """neighbor_lists: list (per cell) of neighbor index arrays; labels: int array (-1 = unannotated). Returns dict(r2, r, spearman_brown, n_cells) on cells with >= 2 annotated
    neighbors (restricted to the boolean mask `held` if given). r = mean split-half correlation; spearman_brown = reliability(r) (the R2 ceiling); sqrt of it is the r ceiling."""
    HA, HB, ok = split_half_halves(neighbor_lists, labels, n_types, n_splits, seed, order, dtype); return split_half_stats(HA, HB, ok if held is None else ok & held)

def split_half_reliability(neighbor_lists, labels, n_types, holds, n_splits=20, seed=0, order="cell", dtype=np.float32, score="r2", legacy=False):
    """One ceiling per column of `holds` (bool, n_cells x repeats): ceiling(mean split-half r over held-out cells with >= 2 annotated neighbors, score). Default dtype float32 and
    order='cell' reproduce niche.ceiling (the in-memory section build); order='split', dtype float64 reproduces the prepare_gbm noise_ceiling tables."""
    HA, HB, ok = split_half_halves(neighbor_lists, labels, n_types, n_splits, seed, order, dtype); holds = np.asarray(holds)
    return [ceiling(_mean_r(HA, HB, holds[:, r] & ok), score, legacy) for r in range(holds.shape[1])]


# ---------------- label-effect contrast target (sherlock-spatial)
def effects(Y, lab, labels):  # string labels. rows = labels, cols = genes: mean of label cells minus mean of NTC cells
    c = Y[lab == "NTC"].mean(0); return np.stack([Y[lab == l].mean(0) - c for l in labels])
def flat_r(a, b): a = a.ravel(); b = b.ravel(); ok = np.isfinite(a) & np.isfinite(b); return float(np.corrcoef(a[ok], b[ok])[0, 1]) if a[ok].std() > 1e-12 and b[ok].std() > 1e-12 else float("nan")
def cen(E): return E - E.mean(0, keepdims=True)
def effects_int(Y, l, nl):  # integer labels 0..nl-1, NTC = nl: rows = labels, label mean minus NTC mean
    M = np.asarray(sp.csr_matrix((np.ones(len(l)), (np.arange(len(l)), l)), shape=(len(l), nl + 1)).T @ Y) / np.maximum(np.bincount(l, minlength=nl + 1), 1)[:, None]; return M[:nl] - M[nl]

def half_rho(Y, l, nl, rng, gsets, n_half=N_HALF):
    """Mean split-half correlation (contrast = columns centered across labels, pooled = not) over n_half random cell halves; same halves for all gene sets. {gene_set: (rho_contrast, rho_pooled)}."""
    n = len(l); Y = np.asarray(Y, np.float64); rows = np.arange(n); S_all = np.asarray(sp.csr_matrix((np.ones(n), (rows, l)), shape=(n, nl + 1)).T @ Y); N_all = np.bincount(l, minlength=nl + 1); rc = {g: [] for g in gsets}; rp = {g: [] for g in gsets}
    for _ in range(n_half):
        half = rng.random(n) < 0.5; S1 = np.asarray(sp.csr_matrix((half.astype(float), (rows, l)), shape=(n, nl + 1)).T @ Y); N1 = np.bincount(l[half], minlength=nl + 1); S2 = S_all - S1; N2 = N_all - N1
        M1 = S1 / np.maximum(N1, 1)[:, None]; M2 = S2 / np.maximum(N2, 1)[:, None]; E1 = M1[:nl] - M1[nl]; E2 = M2[:nl] - M2[nl]
        for g, m in gsets.items(): rp[g].append(flat_r(E1[:, m], E2[:, m])); rc[g].append(flat_r(cen(E1[:, m]), cen(E2[:, m])))
    return {g: (float(np.nanmean(rc[g])), float(np.nanmean(rp[g]))) for g in gsets}

def ceilings_int(Y, l, nl, rng, gsets, n_half=N_HALF, score="r", legacy=False):
    """{gene_set: (contrast ceiling, pooled ceiling)} = ceiling(mean split-half r, score). Default score='r' (the contrast r is a correlation: sqrt of the Spearman-Brown reliability)."""
    return {g: (ceiling(a, score, legacy), ceiling(b, score, legacy)) for g, (a, b) in half_rho(Y, l, nl, rng, gsets, n_half).items()}

def ceilings(Yh, labh, labels, rng, gsel, n=N_HALF, score="r", legacy=False):  # string labels
    mp = {l: i for i, l in enumerate(labels)}; l = np.array([mp.get(x, len(labels) if x == "NTC" else -1) for x in labh]); ok = l >= 0
    return ceilings_int(Yh[ok], l[ok], len(labels), rng, gsel, n, score, legacy)

def keep_labels(labh, min_cells=200, ntc="NTC"):
    """Labels (excluding NTC) with at least min_cells held-out cells (the label floor); NTC must be present. Floors used: 30 per fold (committed), 200 pooled/cortex."""
    import pandas as pd
    nh = pd.Series(labh).value_counts(); return [l for l in nh.index if l != ntc and nh[l] >= min_cells] if ntc in nh.index else []
