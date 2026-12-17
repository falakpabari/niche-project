"""Spatial graphs: Delaunay triangulation, edge-length cap, adjacency, neighbor counts and expression kNN graphs."""

import numpy as np, pandas as pd, scipy.sparse as sp, torch
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors


def delaunay(xy: np.ndarray) -> tuple:
    tri = Delaunay(xy)
    S = tri.simplices
    E = np.sort(np.vstack([S[:, [0, 1]], S[:, [1, 2]], S[:, [0, 2]]]), 1)
    E = np.unique(E, axis=0)
    L = np.linalg.norm(xy[E[:, 0]] - xy[E[:, 1]], axis=1)
    return E, L


def choose_cap(xy, grid=(15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200), keep=0.97):
    E, L = delaunay(xy)
    rows = [
        dict(
            cap_um=c,
            edges_kept=float((L <= c).mean()),
            mean_degree=float(2 * (L <= c).sum() / len(xy)),
        )
        for c in grid
    ]
    cap = next((r["cap_um"] for r in rows if r["edges_kept"] >= keep), grid[-1])
    return cap, pd.DataFrame(rows), float(2 * len(E) / len(xy))


def adjacency(xy: np.ndarray, cap: float) -> tuple:
    E, L = delaunay(xy)
    E = E[L <= cap]
    n = len(xy)
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).astype(np.float32).tocsr(), len(E)


def neighbor_counts(
    A: sp.csr_matrix, code: np.ndarray, focal: np.ndarray, K: int
) -> np.ndarray:
    O = sp.csr_matrix(
        (np.ones((code >= 0).sum()), (np.where(code >= 0)[0], code[code >= 0])),
        shape=(A.shape[0], K),
    )
    return np.asarray((A[focal] @ O).todense()).astype(np.float32)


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
