"""Noise ceiling of the neighbor-composition target: split-half correlation with Spearman-Brown correction. The estimator is spatialkit.split_half_reliability; this
wrapper only turns (adjacency, focal cells) into neighbor lists, and keeps the float32 halves of the section build (every score here is an R2, so the ceiling is the reliability)."""

import numpy as np

from spatialkit.splithalf import split_half_reliability


def split_half_ceiling(
    A,
    code: np.ndarray,
    focal: np.ndarray,
    K: int,
    hold: np.ndarray,
    nsplit: int = 20,
    seed: int = 0,
    score: str = "r2",
    legacy: bool = False,
) -> list:
    """per repeat ceiling (list of floats) for the focal cells; hold = (n_focal, repeats) bool. score='r2' (default, every 4480 score) -> reliability 2r/(1+r)"""
    nbl = [A.indices[A.indptr[c] : A.indptr[c + 1]] for c in focal]
    return split_half_reliability(
        nbl, code, K, hold, n_splits=nsplit, seed=seed, order="cell", dtype=np.float32, score=score, legacy=legacy
    )
