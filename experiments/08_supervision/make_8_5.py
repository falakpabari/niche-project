from nbtools import build
cells = [
("md", """# STEP 8.5: graph and layout on the 2,000-cell window

Independent of Gate A. Two parts, one figure each.

**a. How much does a graph determine geometry?** Take the window's true Delaunay-50 graph, throw the coordinates away, lay the graph out, align the layout to the true coordinates (rotation, reflection, scale, translation), and measure the error. Then do the same starting from a kNN graph built from expression only. Everything is on the largest connected component of the true graph (1,999 of 2,000 cells).

**b. Generated tissue from predicted niches.** From the 8.3 scRNA-first model's predicted compositions and the Xenium subtype contact matrix, build a graph of the window's myeloid cells, lay it out, rebuild a Delaunay-50 graph on the layout and compare **statistics only** with the real tissue. Per-cell adjacency is not identifiable from aggregate supervision and is not scored here."""),
("code", """import sys, time
import numpy as np, pandas as pd
import networkx as nx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import cKDTree, Delaunay
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, "../../notebook_data")
from load import load_snu21, load_snu21_window
torch.set_num_threads(6)

W = load_snu21_window("../../notebook_data/snu21"); D = load_snu21("../../notebook_data/snu21")
meta, edges = W["meta"], W["edges"]
xy = meta[["x", "y"]].values; n_all = len(meta)
G_all = nx.Graph(); G_all.add_nodes_from(range(n_all)); G_all.add_edges_from(edges.tolist())
keep = np.array(sorted(max(nx.connected_components(G_all), key=len)))          # largest connected component
G = nx.convert_node_labels_to_integers(G_all.subgraph(keep).copy(), ordering="sorted")
xy_c = xy[keep]; ctype = meta.cell_type.values[keep]; n = len(keep)
true_nbrs = [np.array(sorted(G.neighbors(i))) for i in range(n)]
print("cells", n_all, "largest component", n, "mean degree", round(2 * G.number_of_edges() / n, 3))
"""),
("code", """def align(layout, true):
    # similarity Procrustes: rotation or reflection, one scale, translation
    A = layout - layout.mean(0); B = true - true.mean(0)
    R, _ = orthogonal_procrustes(A, B); s = ((A @ R) * B).sum() / (A ** 2).sum()
    return s * A @ R + true.mean(0)

def position_error(aligned, true):
    return np.linalg.norm(aligned - true, axis=1).mean()          # mean position error in um

def neighbor_hit_rate(points, nbrs):
    # for each cell, its true Delaunay neighbors that are among its k nearest cells in `points` (k = true degree)
    tree = cKDTree(points); hits = []
    for i, nb in enumerate(nbrs):
        if len(nb) == 0: continue
        idx = tree.query(points[i], k=len(nb) + 1)[1][1:]
        hits.append(len(set(idx) & set(nb)) / len(nb))
    return float(np.mean(hits))

def score(layout, name):
    a = align(layout, xy_c)
    return a, dict(layout=name, position_error_um=position_error(a, xy_c), neighbor_hit_rate=neighbor_hit_rate(a, true_nbrs))

results, layouts = [], {}
# reference: the true coordinates, and a random layout in the same box
rng = np.random.default_rng(0)
layouts["true coordinates"] = (xy_c, dict(layout="true coordinates", position_error_um=0.0, neighbor_hit_rate=neighbor_hit_rate(xy_c, true_nbrs)))
rand = rng.uniform(xy_c.min(0), xy_c.max(0), size=xy_c.shape); layouts["random layout"] = score(rand, "random layout")
"""),
("code", """# Fruchterman-Reingold (networkx spring_layout, fixed seed) on the true Delaunay-50 graph, coordinates removed
# 100 iterations: the sparse networkx implementation takes about 4 s per iteration on 2,000 nodes
t0 = time.time(); fr = nx.spring_layout(G, seed=0, iterations=100); layouts["FR, true Delaunay graph"] = score(np.array([fr[i] for i in range(n)]), "FR, true Delaunay graph"); print("FR true graph %.0fs" % (time.time() - t0))
# Kamada-Kawai (stress on shortest-path distances; networkx has this instead of SMACOF stress majorization)
t0 = time.time(); kk = nx.kamada_kawai_layout(G); layouts["Kamada-Kawai, true Delaunay graph"] = score(np.array([kk[i] for i in range(n)]), "Kamada-Kawai, true Delaunay graph"); print("KK %.0fs" % (time.time() - t0))"""),
("code", """# kNN graph (k = 6) from expression only: PCA of the z-scored log expression, Euclidean neighbors, symmetrized
Z = W["expr"][keep]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6); Zp = PCA(30, random_state=0).fit_transform(np.clip(Z, -10, 10))
nbr = NearestNeighbors(n_neighbors=7).fit(Zp).kneighbors(Zp)[1][:, 1:]
Gk = nx.Graph(); Gk.add_nodes_from(range(n)); Gk.add_edges_from([(i, j) for i in range(n) for j in nbr[i]])
print("expression kNN graph: mean degree %.2f, components %d" % (2 * Gk.number_of_edges() / n, nx.number_connected_components(Gk)))
t0 = time.time(); frk = nx.spring_layout(Gk, seed=0, iterations=100); layouts["FR, expression kNN graph (k=6)"] = score(np.array([frk[i] for i in range(n)]), "FR, expression kNN graph (k=6)"); print("FR expression graph %.0fs" % (time.time() - t0))
res_a = pd.DataFrame([v[1] for v in layouts.values()]); res_a.to_csv("results_8_5a_layout.csv", index=False); print(res_a.round(3).to_string(index=False))"""),
("code", """colors = {t: plt.cm.tab20(i) for i, t in enumerate(sorted(set(ctype)))}
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
for ax, (name, (pts, sc)) in zip(axes, layouts.items()):
    P = pts if name == "true coordinates" else pts
    ax.scatter(P[:, 0], P[:, 1], s=3, c=[colors[t] for t in ctype], linewidths=0)
    ax.set_title("%s\\nerror %.0f um, neighbor hit %.2f" % (name, sc["position_error_um"], sc["neighbor_hit_rate"]), fontsize=9); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
handles = [plt.Line2D([0], [0], marker="o", ls="", color=c, label=t, markersize=5) for t, c in colors.items()]
fig.legend(handles=handles, loc="lower center", ncol=11, fontsize=8, frameon=False); fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("fig_8_5a_layout.png", dpi=150); plt.close(fig)
print("saved fig_8_5a_layout.png")"""),
("md", """## 8.5a reading

The error is in micrometers on a window about 1,190 um on a side; a random layout sits near the scale of the window itself. The neighbor hit rate is the fraction of each cell's true Delaunay neighbors found among its k nearest cells in the layout (k = its true degree). A graph that contains the true adjacency recovers the geometry up to a similarity transform much better than a graph built from expression only; whether the expression graph is better than random is read off the table."""),
("md", """## 8.5b Generated tissue from predicted niches

Steps: (1) train the 8.3 scRNA-first model with the window's cells held out of the Xenium composition pool; (2) predict compositions for the window's myeloid cells; (3) from Xenium myeloid-myeloid contacts **outside the window**, estimate the probability that two cells of given subtypes are adjacent; (4) define the affinity of every pair of window myeloid cells as that probability times the inner product of their predicted compositions; (5) keep the top pairs so the mean degree matches the real window's myeloid-only Delaunay-50 graph; (6) lay the graph out with Fruchterman-Reingold, scale the layout so its median nearest-neighbor distance equals the real one, and build the Delaunay-50 graph on it. A second generator uses the subtype contact probability only (no composition) to show what the composition adds."""),
("code", """# ---- the 8.3 model (compact copy), trained with the window cells excluded from the Xenium composition pool
Xx = D["expr"]; Xs = D["scrna_expr"]; comp = D["composition"].astype(np.float32)
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
sub_x = np.array([norm(s) for s in D["meta"].subtype]); sub_s = np.array([norm(s) for s in D["scrna_meta"].subtype])
in_window = D["meta"].cell_id.isin(meta.cell_id).values                  # myeloid cells of the window (458)
print("window myeloid cells in the Xenium table:", int(in_window.sum()))

def mmd2(a, b, bandwidths=(0.1, 0.2, 0.4, 0.8)):
    x = torch.cat([a, b]); d2 = torch.cdist(x, x) ** 2; K = sum(torch.exp(-d2 / (2 * s * s)) for s in bandwidths); m = len(a)
    return K[:m, :m].mean() + K[m:, m:].mean() - 2 * K[:m, m:].mean()

def train_scrna_first(pool_cells, seed=0, max_steps=3000, lr=3e-4):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6; Zs = torch.tensor(np.clip((Xs - mu) / sd, -10, 10).astype(np.float32)); Cx = torch.tensor(comp)
    order = rng.permutation(len(Xs)); nv = int(0.15 * len(Xs)); val, fit = order[:nv], order[nv:]
    shared = [s for s in np.unique(sub_s[fit]) if (sub_s[fit] == s).sum() >= 10 and (sub_x[pool_cells] == s).sum() >= 30]
    ps = {s: fit[sub_s[fit] == s] for s in shared}; pv = {s: val[sub_s[val] == s] for s in shared if (sub_s[val] == s).sum() >= 5}; px = {s: pool_cells[sub_x[pool_cells] == s] for s in shared}
    prob = np.array([len(ps[s]) ** 0.5 for s in shared]); prob /= prob.sum()
    net = nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11)); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    def loss_on(pools, keys, p):
        tot = 0.0
        for s in rng.choice(keys, 4, p=p):
            a = rng.choice(pools[s], 64, replace=True); b = rng.choice(px[s], 64, replace=len(px[s]) < 64); tot = tot + mmd2(F.softmax(net(Zs[a]), 1), Cx[b]) / 4
        return tot
    best, state, bad = 1e9, None, 0
    for step in range(max_steps):
        net.train(); loss = loss_on(ps, shared, prob); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): vk = list(pv); v = np.mean([loss_on(pv, vk, np.ones(len(vk)) / len(vk)).item() for _ in range(10)])
            if v < best - 1e-6: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net, mu, sd

pool = np.where(~in_window)[0]
net, mu_s, sd_s = train_scrna_first(pool)
win_myel = np.where(in_window)[0]                                           # rows of the Xenium table
with torch.no_grad(): pred = F.softmax(net(torch.tensor(np.clip((Xx[win_myel] - mu_s) / sd_s, -10, 10).astype(np.float32))), 1).numpy()
truec = comp[win_myel]
print("per-cell R2 of these predictions on the window myeloid cells: %.3f" % (1 - ((truec - pred) ** 2).sum() / ((truec - truec.mean(0)) ** 2).sum()))
"""),
("code", """# ---- real tissue statistics: window myeloid cells, their coordinates and Delaunay-50 graph among themselves
order_w = {c: i for i, c in enumerate(D["meta"].cell_id.values[win_myel])}                 # cell id -> row in pred
mw = meta[meta.is_myeloid == 1].reset_index(drop=True); idx_in_pred = np.array([order_w[c] for c in mw.cell_id]); pred = pred[idx_in_pred]; truec = truec[idx_in_pred]
sub_w = np.array([norm(s) for s in mw.subtype]); xy_w = mw[["x", "y"]].values; nw = len(mw)

def delaunay50(points):
    tri = Delaunay(points); E = set()
    for s in tri.simplices:
        for u, v in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])): E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E)); L = np.linalg.norm(points[E[:, 0]] - points[E[:, 1]], axis=1); return E[L <= 50.0]

E_real = delaunay50(xy_w); deg_real = np.bincount(E_real.ravel(), minlength=nw); mean_deg = 2 * len(E_real) / nw
print("window myeloid cells %d, real Delaunay-50 among them: %d edges, mean degree %.2f" % (nw, len(E_real), mean_deg))

# subtype contact probability from Xenium myeloid-myeloid contacts outside the window
types = sorted(set(sub_w) | set(sub_x[pool]))
tix = {t: i for i, t in enumerate(types)}; T = len(types)
Eall = D["edges"]; ok = ~in_window[Eall[:, 0]] & ~in_window[Eall[:, 1]]; Eo = Eall[ok]
cnt = np.zeros((T, T)); 
for a, b in zip(sub_x[Eo[:, 0]], sub_x[Eo[:, 1]]): cnt[tix[a], tix[b]] += 1; cnt[tix[b], tix[a]] += 1
n_t = np.array([(sub_x[pool] == t).sum() for t in types], float)
pairs = np.outer(n_t, n_t); np.fill_diagonal(pairs, n_t * (n_t - 1) / 2 * 2)                 # ordered pairs, so cnt counts each edge twice
p_contact = np.divide(cnt, pairs, out=np.zeros_like(cnt), where=pairs > 0)
print("contact probability between subtypes estimated from", len(Eo), "Xenium edges outside the window")

def contact_matrix(E, labels):
    M = np.zeros((T, T))
    for u, v in E: M[tix[labels[u]], tix[labels[v]]] += 1; M[tix[labels[v]], tix[labels[u]]] += 1
    return M / max(M.sum(), 1)

def frob(M1, M2): return float(np.linalg.norm(M1 - M2))
"""),
("code", """def generate(use_composition, rule, seed=0):
    # rule "global": keep the top pairs over all pairs (as specified); rule "per cell": every cell keeps its own top partners,
    # the number drawn from the real degree distribution, so that no cell is left isolated by a global threshold
    rng = np.random.default_rng(seed)
    A = p_contact[np.ix_([tix[s] for s in sub_w], [tix[s] for s in sub_w])]
    if use_composition: A = A * (pred @ pred.T)
    A = A + rng.uniform(0, 1e-12, A.shape); np.fill_diagonal(A, -1)
    Gg = nx.Graph(); Gg.add_nodes_from(range(nw))
    if rule == "global":
        iu = np.triu_indices(nw, 1); top = np.argsort(A[iu])[::-1][: int(round(mean_deg * nw / 2))]; Gg.add_edges_from(zip(iu[0][top], iu[1][top]))
    else:
        d = rng.choice(deg_real, nw)
        for i in range(nw):
            for j in np.argsort(A[i])[::-1][: max(int(d[i]), 0)]: Gg.add_edge(i, int(j))
    pos = nx.spring_layout(Gg, seed=seed, iterations=200); P = np.array([pos[i] for i in range(nw)])
    nn_real = np.median(cKDTree(xy_w).query(xy_w, k=2)[0][:, 1]); nn_gen = np.median(cKDTree(P).query(P, k=2)[0][:, 1]); P = (P - P.mean(0)) * (nn_real / nn_gen)
    return Gg, P, delaunay50(P)

real_M_window = contact_matrix(E_real, sub_w)
M_outside = cnt / cnt.sum()
rng = np.random.default_rng(1); rows = []; gens = {}
for name, use_c, rule in [("composition + contact, global top pairs", True, "global"), ("contact only, global top pairs", False, "global"), ("composition + contact, per-cell top partners", True, "per cell"), ("contact only, per-cell top partners", False, "per cell")]:
    Gg, P, E_gen = generate(use_c, rule); gens[name] = (P, E_gen)
    deg_gen = np.bincount(E_gen.ravel(), minlength=nw); M_gen = contact_matrix(E_gen, sub_w)
    null = np.array([frob(contact_matrix(E_gen, rng.permutation(sub_w)), real_M_window) for _ in range(500)])
    rows.append(dict(generator=name, edges_kept=Gg.number_of_edges(), delaunay_edges=len(E_gen), mean_degree=2 * len(E_gen) / nw, degree_sd=deg_gen.std(), degree_w1_vs_real=wasserstein_distance(deg_gen, deg_real),
                     contact_frobenius_vs_window=frob(M_gen, real_M_window), contact_frobenius_vs_outside=frob(M_gen, M_outside), shuffled_label_null_mean=null.mean(), shuffled_label_null_sd=null.std(), frac_null_below_observed=float((null < frob(M_gen, real_M_window)).mean())))
# reference rows: the real window against its own shuffled-label null
null_real = np.array([frob(contact_matrix(E_real, rng.permutation(sub_w)), real_M_window) for _ in range(500)])
rows.append(dict(generator="real window (reference)", edges_kept=len(E_real), delaunay_edges=len(E_real), mean_degree=mean_deg, degree_sd=deg_real.std(), degree_w1_vs_real=0.0, contact_frobenius_vs_window=0.0, contact_frobenius_vs_outside=frob(real_M_window, M_outside), shuffled_label_null_mean=null_real.mean(), shuffled_label_null_sd=null_real.std(), frac_null_below_observed=0.0))
# composition distribution: predicted vs measured, per dimension, in sd units (the same STEP6-style distance)
sdc = truec.std(0) + 1e-9; comp_w1 = float(np.mean([wasserstein_distance(pred[:, j], truec[:, j]) / sdc[j] for j in range(11)]))
res_b = pd.DataFrame(rows); res_b.to_csv("results_8_5b_generated.csv", index=False)
print(res_b.round(3).T.to_string()); print(); print("distribution of per-cell composition, predicted vs measured (window myeloid cells): normalized W1 = %.3f" % comp_w1)"""),
("code", """fig, axes = plt.subplots(2, 5, figsize=(22, 8.5))
lab_c = {t: plt.cm.tab10(i % 10) for i, t in enumerate(sorted(set(sub_w)))}
def draw(ax, P, E, title):
    for u, v in E: ax.plot(P[[u, v], 0], P[[u, v], 1], color="0.75", lw=0.4, zorder=1)
    ax.scatter(P[:, 0], P[:, 1], s=10, c=[lab_c[t] for t in sub_w], zorder=2, linewidths=0); ax.set_title(title, fontsize=8); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
draw(axes[0, 0], xy_w, E_real, "real window, myeloid cells")
for k, (name, (P, E_gen)) in enumerate(gens.items()): draw(axes[0, 1 + k], P, E_gen, "generated: " + name)
present = [t for t in types if t in set(sub_w)]; ii = [tix[t] for t in present]
mats = [("real window", real_M_window)] + [(n_, contact_matrix(E_gen, sub_w)) for n_, (P, E_gen) in list(gens.items())[::2]]
for ax, (name, M) in zip(axes[1, :3], mats):
    ax.imshow(M[np.ix_(ii, ii)], cmap="viridis"); ax.set_xticks(range(len(ii))); ax.set_xticklabels(present, rotation=90, fontsize=6); ax.set_yticks(range(len(ii))); ax.set_yticklabels(present, fontsize=6); ax.set_title("contact matrix: " + name, fontsize=8)
axes[1, 3].axis("off"); axes[1, 3].legend(handles=[plt.Line2D([0], [0], marker="o", ls="", color=c, label=t) for t, c in lab_c.items()], loc="center", frameon=False, title="subtype")
bins = np.arange(0, max(deg_real.max(), 9) + 2) - 0.5
axes[1, 4].hist(deg_real, bins, alpha=0.5, label="real", density=True)
for name, (P, E_gen) in gens.items(): axes[1, 4].hist(np.bincount(E_gen.ravel(), minlength=nw), bins, histtype="step", label=name, density=True)
axes[1, 4].set_xlabel("degree"); axes[1, 4].legend(fontsize=6); axes[1, 4].set_title("degree distribution", fontsize=8)
fig.suptitle("Per-cell adjacency is not identifiable from aggregate supervision and is not scored; only the statistics are compared", fontsize=10)
fig.tight_layout(); fig.savefig("fig_8_5b_generated.png", dpi=130); plt.close(fig); print("saved fig_8_5b_generated.png")"""),
("md", """## 8.5b reading

The generator is only asked to reproduce statistics of the real window: the subtype contact matrix, the degree distribution and the composition distribution. The shuffled-label null says how far a graph with the same shape but random subtype labels is from the real contact matrix; a generator whose distance is not clearly below that null has not learned subtype structure. Per-cell adjacency is not identifiable from aggregate supervision, so no per-cell edge accuracy is reported."""),
]
build("step8_5_layout.ipynb", cells)
