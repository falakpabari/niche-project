"""Spatial neighbor graphs on cell centroids (microns). Same settings as the 4480 pipeline: 'delaunay_<cap>' (Delaunay triangulation, edges longer than cap removed;
the pipeline default is 50 um), 'radius_<r>', 'knn_<k>'. Returns a binary CSR adjacency (no self loops) and a CSR matrix of edge lengths."""
import numpy as np, scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree

def build_graph(xy, setting="delaunay_50"):
    kind, _, v = setting.partition("_"); n = len(xy); xy = np.asarray(xy, float)
    if kind == "radius":
        pairs = cKDTree(xy).query_pairs(float(v), output_type="ndarray"); r, c = pairs[:, 0], pairs[:, 1]
    elif kind == "knn":
        d, idx = cKDTree(xy).query(xy, k=int(v) + 1); r = np.repeat(np.arange(n), int(v)); c = idx[:, 1:].ravel()
    elif kind == "delaunay":
        tri = Delaunay(xy).simplices; e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]); e = np.unique(np.sort(e, axis=1), axis=0); r, c = e[:, 0], e[:, 1]
        if v: keep = np.linalg.norm(xy[r] - xy[c], axis=1) <= float(v); r, c = r[keep], c[keep]
    else: raise ValueError(setting)
    dist = np.linalg.norm(xy[r] - xy[c], axis=1)
    if kind in ("radius", "delaunay"):    # undirected: store both directions
        r, c, dist = np.r_[r, c], np.r_[c, r], np.r_[dist, dist]
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); A.data[:] = 1; D = sp.csr_matrix((dist, (r, c)), shape=(n, n)); return A, D

def graph_stats(A, D, long_edge_um=50.0):
    deg = np.diff(A.indptr); ncomp = sp.csgraph.connected_components(A.maximum(A.T), directed=False)[0]
    return dict(deg_mean=float(deg.mean()), deg_median=float(np.median(deg)), frac_zero_neighbors=float((deg == 0).mean()), n_components=int(ncomp), frac_edges_gt_long=float((D.data > long_edge_um).mean()) if D.nnz else 0.0)
