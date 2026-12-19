"""Spatial neighbor graphs on cell centroids (microns). Same settings as the 4480 pipeline: 'delaunay_<cap>' (Delaunay triangulation, edges longer than cap removed;
the pipeline default is 50 um), 'radius_<r>', 'knn_<k>'. Returns a binary CSR adjacency (no self loops) and a CSR matrix of edge lengths."""
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree

def delaunay_edges(xy):
    """Unique undirected Delaunay edges (i < j, sorted rows) and their lengths."""
    xy = np.asarray(xy); S = Delaunay(xy).simplices
    E = np.unique(np.sort(np.vstack([S[:, [0, 1]], S[:, [1, 2]], S[:, [0, 2]]]), 1), axis=0)
    return E, np.linalg.norm(xy[E[:, 0]] - xy[E[:, 1]], axis=1)

def choose_cap(xy, grid=(15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200), keep=0.97):
    """Smallest edge-length cap (um) of the grid that keeps >= `keep` of the Delaunay edges. Returns (cap, table, unpruned mean degree)."""
    E, L = delaunay_edges(xy)
    rows = [dict(cap_um=c, edges_kept=float((L <= c).mean()), mean_degree=float(2 * (L <= c).sum() / len(xy))) for c in grid]
    cap = next((r["cap_um"] for r in rows if r["edges_kept"] >= keep), grid[-1]); return cap, pd.DataFrame(rows), float(2 * len(E) / len(xy))

def adjacency(xy, cap):
    """Symmetric binary float32 CSR adjacency of the Delaunay graph with edges longer than cap removed, and the number of kept edges (4480 pipeline form of build_graph)."""
    E, L = delaunay_edges(xy); E = E[L <= cap]; n = len(xy)
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr(); return ((A + A.T) > 0).astype(np.float32).tocsr(), len(E)

def build_graph(xy, setting="delaunay_50"):
    kind, _, v = setting.partition("_"); n = len(xy); xy = np.asarray(xy, float)
    if kind == "radius":
        pairs = cKDTree(xy).query_pairs(float(v), output_type="ndarray"); r, c = pairs[:, 0], pairs[:, 1]
    elif kind == "knn":
        d, idx = cKDTree(xy).query(xy, k=int(v) + 1); r = np.repeat(np.arange(n), int(v)); c = idx[:, 1:].ravel()
    elif kind == "delaunay":
        e, _ = delaunay_edges(xy); r, c = e[:, 0], e[:, 1]
        if v: keep = np.linalg.norm(xy[r] - xy[c], axis=1) <= float(v); r, c = r[keep], c[keep]
    else: raise ValueError(setting)
    dist = np.linalg.norm(xy[r] - xy[c], axis=1)
    if kind in ("radius", "delaunay"):    # undirected: store both directions
        r, c, dist = np.r_[r, c], np.r_[c, r], np.r_[dist, dist]
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); A.data[:] = 1; D = sp.csr_matrix((dist, (r, c)), shape=(n, n)); return A, D

def graph_stats(A, D, long_edge_um=50.0):
    deg = np.diff(A.indptr); ncomp = sp.csgraph.connected_components(A.maximum(A.T), directed=False)[0]
    return dict(deg_mean=float(deg.mean()), deg_median=float(np.median(deg)), frac_zero_neighbors=float((deg == 0).mean()), n_components=int(ncomp), frac_edges_gt_long=float((D.data > long_edge_um).mean()) if D.nnz else 0.0)
