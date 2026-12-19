"""Holdouts used throughout 4480: spatial-block (whole tiles of a grid x grid partition of the section are held out until >= fraction of cells is held out) and random-cell
(same number of cells drawn at random). Both are deterministic in (seed, repeat)."""
import numpy as np

def tile_ids(xy, grid, ref=None):
    """Tile index (0..grid^2-1, x-major) of each point on a grid x grid partition of the bounding box of `xy` (or of `ref` if given: points outside the box are clipped to the
    border tiles, used to tile all cells of a section in the frame of its myeloid cells)."""
    xy = np.asarray(xy, float)
    if ref is not None:
        ref = np.asarray(ref, float); lo, ptp = ref.min(0), np.ptp(ref, axis=0)
        g = lambda v, k: np.clip(np.floor((v - lo[k]) / ptp[k] * grid).astype(int), 0, grid - 1); return g(xy[:, 0], 0) * grid + g(xy[:, 1], 1)
    g = lambda v: np.minimum(((v - v.min()) / max(np.ptp(v), 1e-9) * grid).astype(int), grid - 1)
    return g(xy[:, 0]) * grid + g(xy[:, 1])

def holdout_tiles(xy, rep, grid=5, fraction=0.2, seed=0):
    """Block holdout with the tiles in draw order: (bool mask of held-out cells, list of held-out tile ids). Whole tiles are held out until >= fraction of cells is held out."""
    t = tile_ids(xy, grid); rng = np.random.default_rng(seed + rep); held = np.zeros(len(xy), bool); tiles = []
    for tile in rng.permutation(grid ** 2):
        if (t == tile).sum() == 0: continue
        held |= t == tile; tiles.append(int(tile))
        if held.mean() >= fraction: break
    return held, tiles

def holdout_block(xy, rep, grid=5, fraction=0.2, seed=0): return holdout_tiles(xy, rep, grid, fraction, seed)[0]

def holdout_random(xy, rep, grid=5, fraction=0.2, seed=0):
    k = int(holdout_block(xy, rep, grid, fraction, seed).sum()); h = np.zeros(len(xy), bool); h[np.random.default_rng(500 + rep).choice(len(xy), k, replace=False)] = True; return h

def block_folds(xy, repeats=5, grid=5, fraction=0.2, seed=0):
    """The 5 block-holdout folds of the pipelines: bool matrix (n_cells x repeats), column r = holdout_block(xy, r)."""
    return np.stack([holdout_block(xy, r, grid, fraction, seed) for r in range(repeats)], 1)

def leave_one_group_out(groups):
    """LOPO / LODO splits: groups = per-cell group label (patient or donor). Yields (group, train_mask, test_mask); test = all cells of the group, train = all others."""
    groups = np.asarray(groups)
    for g in dict.fromkeys(groups.tolist()): t = groups == g; yield g, ~t, t
