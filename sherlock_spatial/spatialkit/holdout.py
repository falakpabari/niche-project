"""Holdouts used throughout 4480: spatial-block (whole tiles of a grid x grid partition of the section are held out until >= fraction of cells is held out) and random-cell
(same number of cells drawn at random). Both are deterministic in (seed, repeat)."""
import numpy as np

def tile_ids(xy, grid):
    xy = np.asarray(xy, float); g = lambda v: np.minimum(((v - v.min()) / max(np.ptp(v), 1e-9) * grid).astype(int), grid - 1)
    return g(xy[:, 0]) * grid + g(xy[:, 1])

def holdout_block(xy, rep, grid=5, fraction=0.2, seed=0):
    t = tile_ids(xy, grid); rng = np.random.default_rng(seed + rep); held = np.zeros(len(xy), bool)
    for tile in rng.permutation(grid ** 2):
        if (t == tile).sum() == 0: continue
        held |= t == tile
        if held.mean() >= fraction: break
    return held

def holdout_random(xy, rep, grid=5, fraction=0.2, seed=0):
    k = int(holdout_block(xy, rep, grid, fraction, seed).sum()); h = np.zeros(len(xy), bool); h[np.random.default_rng(500 + rep).choice(len(xy), k, replace=False)] = True; return h
