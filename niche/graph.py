"""Spatial graphs. Delaunay triangulation, edge-length cap, adjacency and neighbor counts live in spatialkit (single source, re-exported here under the old names);
only the expression kNN graph of the GCN context route stays in this module."""

import numpy as np, scipy.sparse as sp, torch
from sklearn.neighbors import NearestNeighbors

from spatialkit.graphs import adjacency, choose_cap, delaunay_edges as delaunay  # noqa: F401  (re-exports: delaunay(xy) -> (edges, lengths))
from spatialkit.composition import neighbor_counts  # noqa: F401


def knn_adjacency(Z: np.ndarray, k: int = 15) -> torch.Tensor:
    """symmetric normalized adjacency with self loops of the expression kNN graph of the target population"""
    n = len(Z)
    nb = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[1][:, 1:]
    A = sp.coo_matrix(
        (np.ones(n * k), (np.repeat(np.arange(n), k), nb.ravel())), shape=(n, n)
    )
    A = ((A + A.T) > 0).astype(np.float32) + sp.eye(n, dtype=np.float32)
    d = np.asarray(A.sum(1)).ravel() ** -0.5
    A = sp.diags(d) @ A @ sp.diags(d)
    A = A.tocoo()
    return torch.sparse_coo_tensor(
        np.vstack([A.row, A.col]), A.data.astype(np.float32), (n, n)
    ).coalesce()
