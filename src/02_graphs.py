"""Spatial graph sweep with squidpy. For each section and setting: build graph, save sparse adjacency, record
degree stats, isolated fraction, connected components, fraction of long edges. Also NN-distance distribution and figures.
Resumable: skips (section, setting) pairs already in results/graph_metrics_{hash}.csv. Usage: 02_graphs.py [section ...]"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, squidpy as sq
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); HD = chash(cfg, "data"); HG = chash(cfg, "data", "graph"); G = cfg["graph"]
secs = sys.argv[1:] or list(cfg["data"]["sections"])
mfile = P(cfg, "results", f"graph_metrics_{HG}.csv")
done = set(map(tuple, pd.read_csv(mfile)[["section", "setting"]].values)) if os.path.exists(mfile) else set()
BLUE = "#12306b"

def build(ad, name):
    kind, v = parse_setting(name)
    kw = dict(coord_type="generic", spatial_key="spatial", key_added="g", set_diag=False)
    if kind == "radius": sq.gr.spatial_neighbors(ad, radius=float(v), **kw)
    elif kind == "knn": sq.gr.spatial_neighbors(ad, n_neighs=int(v), **kw)
    else: sq.gr.spatial_neighbors(ad, delaunay=True, radius=(0, float(v)) if v is not None else None, **kw)
    A = ad.obsp["g_connectivities"].copy(); D = ad.obsp["g_distances"].copy()
    A.data[:] = 1; return A.tocsr(), D.tocsr()

def metrics(A, D):
    deg = np.diff(A.indptr)
    # undirected view for components
    ncomp = connected_components(A.maximum(A.T), directed=False)[0]
    longfrac = float((D.data > G["long_edge_um"]).mean()) if D.nnz else 0.0
    return dict(deg_mean=deg.mean(), deg_median=float(np.median(deg)), deg_sd=deg.std(), frac_zero_neighbors=float((deg == 0).mean()),
                n_components=int(ncomp), frac_edges_gt_long=longfrac, n_edges=int(A.nnz)), deg

for sec in secs:
    f = P(cfg, "intermediate", "h5ad", f"{sec}_{HD}.h5ad")
    if not os.path.exists(f): print("missing", f, "run 01_prepare first"); continue
    ad = sc.read_h5ad(f); xy = ad.obsm["spatial"]; names = setting_names(cfg); degs = {}; rows = []; t0 = time.time()
    # nearest-neighbour distances and cell diameter
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]; diam = np.sqrt(4 * ad.obs["cell_area"].median() / np.pi)
    rows += [dict(step="02_graphs", config_hash=HG, section=sec, setting="", metric=m, value=v) for m, v in
             [("nn_dist_median_um", np.median(nn)), ("nn_dist_q95_um", np.quantile(nn, .95)), ("cell_diameter_um_from_area", diam),
              ("r50_in_cell_diameters", 50 / diam), ("r50_in_nn_distances", 50 / np.median(nn))]]
    for nm in names:
        gpath = P(cfg, "intermediate", "graphs", f"{sec}_{nm}_{HG}.npz")
        if (sec, nm) in done and os.path.exists(gpath):
            A = sp.load_npz(gpath); degs[nm] = np.diff(A.indptr); continue
        t1 = time.time(); A, D = build(ad, nm); m, deg = metrics(A, D); degs[nm] = deg
        sp.save_npz(gpath, A, compressed=True)
        rec = pd.DataFrame([dict(section=sec, setting=nm, **m, seconds=round(time.time() - t1, 1))])
        rec.to_csv(mfile, mode="a", header=not os.path.exists(mfile), index=False)
        rows += [dict(step="02_graphs", config_hash=HG, section=sec, setting=nm, metric=k, value=v) for k, v in m.items()]
        print(sec, nm, {k: round(v, 3) for k, v in m.items()}, f"{time.time()-t1:.1f}s", flush=True)
    if rows: log_runs(cfg, rows)
    # ---- figure per section: degree distributions + graph on a window
    fig = plt.figure(figsize=(17, 9)); gs = fig.add_gridspec(2, 3)
    for j, grp in enumerate(["radius", "knn", "delaunay"]):
        ax = fig.add_subplot(gs[0, j])
        for nm in [n for n in names if n.startswith(grp)]:
            d = degs[nm]; ax.hist(d, bins=np.arange(0, min(d.max(), 120) + 2) - .5, histtype="step", density=True, lw=1.4, label=nm.split("_", 1)[1])
        ax.set_title(f"{sec}: degree, {grp}"); ax.set_xlabel("neighbors per cell"); ax.legend(frameon=False, fontsize=8, title="param")
        ax.spines[["top", "right"]].set_visible(False)
    # window around the densest region
    w = G["draw_window_um"]; H2, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=[np.arange(xy[:, 0].min(), xy[:, 0].max() + w, w / 2), np.arange(xy[:, 1].min(), xy[:, 1].max() + w, w / 2)])
    ix, iy = np.unravel_index(np.argmax(H2), H2.shape); x0, y0 = xe[ix], ye[iy]
    sel = np.where((xy[:, 0] >= x0) & (xy[:, 0] < x0 + w) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + w))[0]
    for j, nm in enumerate(["radius_50", "knn_10", "delaunay_50"]):
        ax = fig.add_subplot(gs[1, j]); A = sp.load_npz(P(cfg, "intermediate", "graphs", f"{sec}_{nm}_{HG}.npz"))[sel][:, sel].tocoo()
        k = A.row < A.col; segs = np.stack([xy[sel[A.row[k]]], xy[sel[A.col[k]]]], axis=1)
        ax.add_collection(LineCollection(segs, colors="#999999", linewidths=0.3, zorder=1))
        ax.scatter(xy[sel, 0], xy[sel, 1], s=3, c=BLUE, zorder=2); ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_title(f"{nm} ({len(sel)} cells, {w:.0f} um window)")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{sec}: median NN distance {np.median(nn):.1f} um, cell diameter ~{diam:.1f} um, 50 um = {50/diam:.1f} cell diameters"); fig.tight_layout()
    save_fig(fig, cfg, f"graphs_{sec}"); plt.close(fig)
    print(sec, "done in", round(time.time() - t0), "s")
