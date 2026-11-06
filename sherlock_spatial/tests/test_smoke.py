"""Smoke test on synthetic data: python3 tests/test_smoke.py"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from spatialkit import *
rng = np.random.default_rng(0); n = 3000; xy = rng.uniform(0, 600, (n, 2)); lab = (np.hypot(xy[:, 0] - 300, xy[:, 1] - 300) < 150).astype(int) + (rng.random(n) < 0.2) * 2; lab[rng.random(n) < 0.1] = -1
for s in ["delaunay_50", "radius_50", "knn_10"]:
    A, D = build_graph(xy, s); print(s, graph_stats(A, D))
A, D = build_graph(xy, "delaunay_50"); F, deg = neighbor_composition(A, lab, 4); assert np.allclose(F[deg > 0].sum(1), 1)
hb = holdout_block(xy, 0); hr = holdout_random(xy, 0); assert hb.sum() == hr.sum() and hb.mean() >= 0.2
nbl = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]; print("ceiling", split_half_ceiling(nbl, lab, 4, n_splits=5, held=hb))
print("OK")
