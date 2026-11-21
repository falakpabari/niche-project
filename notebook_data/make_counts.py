"""Neighbor type counts per SNU21 myeloid cell (11 types, Delaunay-50 neighbors, unlabeled excluded), written to snu21/.
Recovered from the stored composition and the exact myeloid-type neighbor count k_myeloid (from xenium_delaunay_edges.npy): m = k_myeloid / (myeloid + microglia fraction), counts = composition x m.
Exact integers for 32,015 cells (93%); for the 2,306 cells with no myeloid-type neighbor the smallest integer m making all fractions x m integral is used and the cell is flagged False in xenium_neighbor_counts_exact.npy."""
import numpy as np
d = "snu21/"; comp = np.load(d + "xenium_composition.npy").astype(np.float64); E = np.load(d + "xenium_delaunay_edges.npy"); n = len(comp)
k_my = np.bincount(E.ravel(), minlength=n); c_my = comp[:, 5] + comp[:, 6]; exact = c_my > 1e-9
m = np.zeros(n); m[exact] = k_my[exact] / c_my[exact]; m = np.round(m).astype(int)
for i in np.where(~exact)[0]:
    for k in range(1, 21):
        if np.abs(comp[i] * k - np.round(comp[i] * k)).max() < 1e-4: m[i] = k; break
counts = np.round(comp * m[:, None]).astype(np.int16)
assert np.abs(comp[exact] * m[exact, None] - counts[exact]).max() < 1e-6 and (counts.sum(1) == m).all()
np.save(d + "xenium_neighbor_counts.npy", counts); np.save(d + "xenium_neighbor_counts_exact.npy", exact); print("counts", counts.shape, "exact", exact.sum(), "mean total", m.mean().round(2))
