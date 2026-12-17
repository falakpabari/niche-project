"""STEP 8.5c reference: stress majorization of the true Delaunay-50 graph of ALL cells of the window (the graph used in 8.5a), 2D and 3D, appended to results_8_5c_stress.csv.
Same definitions as make_8_5c_stress.py (hop distances on the largest connected component, SMACOF, n_init 8)."""
import sys, numpy as np, pandas as pd, networkx as nx
from sklearn.manifold import smacof
from scipy.spatial.distance import pdist
sys.path.insert(0, "../../notebook_data"); from load import load_snu21_window
W = load_snu21_window("../../notebook_data/snu21"); edges = W["edges"]; n_all = len(W["meta"])
G = nx.Graph(); G.add_nodes_from(range(n_all)); G.add_edges_from(edges.tolist())
comps = sorted(nx.connected_components(G), key=len, reverse=True); H = G.subgraph(comps[0]).copy(); nodes = sorted(H.nodes()); idx = {v: i for i, v in enumerate(nodes)}; n = len(nodes)
sp = dict(nx.all_pairs_shortest_path_length(H)); D = np.zeros((n, n))
for u, dd in sp.items():
    for v, d in dd.items(): D[idx[u], idx[v]] = d
iu = np.triu_indices(n, 1); delta = D[iu]
out = dict(graph="true Delaunay-50 graph (all %d cells of the window, as in 8.5a)" % n_all, kind="reference", nodes_in_window=n_all, edges=G.number_of_edges(), components=len(comps), largest_component_nodes=n, largest_component_share=n / n_all, largest_component_edges=H.number_of_edges(), diameter=int(D.max()), mean_hop_distance=float(delta.mean()), planar=bool(nx.check_planarity(H)[0]))
for dim in (2, 3):
    X, _ = smacof(D, n_components=dim, metric=True, n_init=4, max_iter=2000, eps=1e-9, random_state=0, normalized_stress=False); d = pdist(X); raw = float(((d - delta) ** 2).sum())
    out["raw_stress_%dD" % dim] = raw; out["normalized_stress_%dD" % dim] = float(np.sqrt(raw / (delta ** 2).sum())); out["raw_stress_per_pair_%dD" % dim] = raw / len(delta)
res = pd.read_csv("results_8_5c_stress.csv"); res = res[~res.graph.str.contains("all ")]; res = pd.concat([res.iloc[:1], pd.DataFrame([out]), res.iloc[1:]], ignore_index=True); res.to_csv("results_8_5c_stress.csv", index=False)
print(pd.DataFrame([out]).T.to_string())
