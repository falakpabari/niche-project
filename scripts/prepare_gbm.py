"""Prepare the glioblastoma Xenium inputs: graphs, niches, ceilings, SIMVI targets, optimal transport, controls and the exported per-patient arrays."""

import argparse
import glob
import json
import numpy as np
import os
import pandas as pd
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from niche import baselines as otlib
from niche.data import (
    P,
    chash,
    load_config,
    load_scrna,
    load_xenium,
    log_runs,
    median_depth,
    norm_sub,
    parse_setting,
    save_fig,
    setting_names,
    setup,
)
from niche.evaluate import (
    agree,
    holdout_block,
    holdout_random,
    r2_float as r2,
    tile_ids,
)
from niche.model import predict, train_mlp

NC_DEFAULTS = dict(section=None, tag="")
OT_DEFAULTS = dict(
    repeats=None,
    grid="small",
    methods=None,
    configs=None,
    holdout="block",
    tag="",
    simvi=None,
    section=None,
)
OT_ABLATION = "0.02,0.1,euclid,0.1;0.05,0.1,euclid,0.1;0.1,0.1,euclid,0.05"
OT_FINALISTS = (
    "0.1,0.1,euclid,0.1;0.1,0.1,euclid,0.25;0.3,0.1,euclid,0.1;0.3,0.1,euclid,0.25"
)
OT_CONTROL = "0.02,0.1,euclid,0.1;0.1,0.1,euclid,0.1;0.5,0.1,euclid,0.1;0.02,0.01,euclid,0.1;0.1,0.01,euclid,0.1;0.5,0.01,euclid,0.1"
OT_BEST = "0.1,0.1,euclid,0.1"
MLP_DEFAULTS = dict(
    section=None,
    scrna_ids=["SNU21", "SNU21accutase"],
    out_suffix="",
    repeats=[0, 1, 2, 3, 4],
    variants=["knn", "none", "mmd", "dann"],
    regimes=["block", "random"],
    lam_mmd=1.0,
    lam_dann=0.3,
    epochs=40,
    threads=4,
    genes="all",
)
CONFORMAL_DEFAULTS = dict(
    repeats=5,
    threads=4,
    variants=["none", "mmd"],
    alpha=0.1,
    genes="all",
    thin="none",
    tag="",
    thin_test_only=False,
)


def _prepare(cfg):
    """Write one AnnData per section from the Xenium files and the authors' labels."""
    import scanpy as sc

    H = chash(cfg, "data")
    lab = pd.read_csv(
        os.path.join(cfg["paths"]["root"], cfg["paths"]["labels_csv"]), low_memory=False
    )
    want = list(cfg["data"]["sections"])
    for sec in want:
        sp = cfg["data"]["sections"][sec]
        out = P(cfg, "intermediate", "h5ad", f"{sec}_{H}.h5ad")
        if os.path.exists(out):
            print("skip", out)
            continue
        t0 = time.time()
        d = os.path.join(
            cfg["paths"]["root"], cfg["paths"]["xenium_extracted"], sp["dir"]
        )
        ad = sc.read_10x_h5(os.path.join(d, "cell_feature_matrix.h5"), gex_only=True)
        ad.var_names_make_unique()
        cells = (
            pd.read_csv(os.path.join(d, "cells.csv.gz"))
            .set_index("cell_id")
            .loc[ad.obs_names]
        )
        ad.obs = cells[
            [
                "x_centroid",
                "y_centroid",
                "transcript_counts",
                "cell_area",
                "nucleus_area",
            ]
        ].copy()
        ad.obsm["spatial"] = ad.obs[["x_centroid", "y_centroid"]].to_numpy(
            dtype=np.float64
        )
        L = lab[lab["sample"] == sp["sample"]].set_index("bc")[
            ["celltype", "major", "combine"]
        ]
        ad.obs = ad.obs.join(L)
        ad.obs["annotated"] = ad.obs_names.isin(L.index)
        for c_ in ["celltype", "major", "combine"]:
            ad.obs.loc[ad.obs["annotated"], c_] = ad.obs.loc[
                ad.obs["annotated"], c_
            ].fillna(cfg["data"]["fill_missing_label"])
        n_all = ad.n_obs
        if cfg["data"]["keep_only_annotated"]:
            ad = ad[ad.obs["annotated"]].copy()
        if cfg["data"]["qc_filter"]:
            ad = ad[
                ad.obs["transcript_counts"] >= cfg["data"]["min_total_counts"]
            ].copy()
        ad.obs["section"] = sec
        ad.obs["patient"] = sp["patient"]
        ad.obs["is_myeloid"] = ad.obs["major"].isin(cfg["data"]["myeloid_major"])
        ad.layers["counts"] = ad.X.copy()
        ad.write_h5ad(out, compression="gzip")
        n_my = int(ad.obs["is_myeloid"].sum())
        log_runs(
            cfg,
            [
                dict(
                    step="01_prepare",
                    config_hash=H,
                    section=sec,
                    setting="",
                    metric=m,
                    value=v,
                )
                for m, v in [
                    ("n_cells_file", n_all),
                    ("n_cells_kept", ad.n_obs),
                    ("n_genes", ad.n_vars),
                    ("n_myeloid", n_my),
                    ("seconds", round(time.time() - t0, 1)),
                ]
            ],
        )
        print(sec, "cells", ad.n_obs, "of", n_all, "myeloid", n_my, "->", out)


def _graphs(cfg):
    """Build radius, kNN and Delaunay graphs per section with degree statistics and figures."""
    import scipy.sparse as sp
    import scanpy as sc
    import squidpy as sq
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from matplotlib.collections import LineCollection
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HD = chash(cfg, "data")
    HG = chash(cfg, "data", "graph")
    G = cfg["graph"]
    secs = list(cfg["data"]["sections"])
    mfile = P(cfg, "results", f"graph_metrics_{HG}.csv")
    done = (
        set(map(tuple, pd.read_csv(mfile)[["section", "setting"]].values))
        if os.path.exists(mfile)
        else set()
    )
    BLUE = "#12306b"

    def build(ad, name):
        kind, v = parse_setting(name)
        kw = dict(
            coord_type="generic", spatial_key="spatial", key_added="g", set_diag=False
        )
        if kind == "radius":
            sq.gr.spatial_neighbors(ad, radius=float(v), **kw)
        elif kind == "knn":
            sq.gr.spatial_neighbors(ad, n_neighs=int(v), **kw)
        else:
            sq.gr.spatial_neighbors(
                ad, delaunay=True, radius=(0, float(v)) if v is not None else None, **kw
            )
        A = ad.obsp["g_connectivities"].copy()
        D = ad.obsp["g_distances"].copy()
        A.data[:] = 1
        return A.tocsr(), D.tocsr()

    def metrics(A, D):
        deg = np.diff(A.indptr)
        # undirected view for components
        ncomp = connected_components(A.maximum(A.T), directed=False)[0]
        longfrac = float((D.data > G["long_edge_um"]).mean()) if D.nnz else 0.0
        return (
            dict(
                deg_mean=deg.mean(),
                deg_median=float(np.median(deg)),
                deg_sd=deg.std(),
                frac_zero_neighbors=float((deg == 0).mean()),
                n_components=int(ncomp),
                frac_edges_gt_long=longfrac,
                n_edges=int(A.nnz),
            ),
            deg,
        )

    for sec in secs:
        f = P(cfg, "intermediate", "h5ad", f"{sec}_{HD}.h5ad")
        if not os.path.exists(f):
            print("missing", f, "run 01_prepare first")
            continue
        ad = sc.read_h5ad(f)
        xy = ad.obsm["spatial"]
        names = setting_names(cfg)
        degs = {}
        rows = []
        t0 = time.time()
        # nearest-neighbour distances and cell diameter
        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        diam = np.sqrt(4 * ad.obs["cell_area"].median() / np.pi)
        rows += [
            dict(
                step="02_graphs",
                config_hash=HG,
                section=sec,
                setting="",
                metric=m,
                value=v,
            )
            for m, v in [
                ("nn_dist_median_um", np.median(nn)),
                ("nn_dist_q95_um", np.quantile(nn, 0.95)),
                ("cell_diameter_um_from_area", diam),
                ("r50_in_cell_diameters", 50 / diam),
                ("r50_in_nn_distances", 50 / np.median(nn)),
            ]
        ]
        for nm in names:
            gpath = P(cfg, "intermediate", "graphs", f"{sec}_{nm}_{HG}.npz")
            if (sec, nm) in done and os.path.exists(gpath):
                A = sp.load_npz(gpath)
                degs[nm] = np.diff(A.indptr)
                continue
            t1 = time.time()
            A, D = build(ad, nm)
            m, deg = metrics(A, D)
            degs[nm] = deg
            sp.save_npz(gpath, A, compressed=True)
            rec = pd.DataFrame(
                [dict(section=sec, setting=nm, **m, seconds=round(time.time() - t1, 1))]
            )
            rec.to_csv(mfile, mode="a", header=not os.path.exists(mfile), index=False)
            rows += [
                dict(
                    step="02_graphs",
                    config_hash=HG,
                    section=sec,
                    setting=nm,
                    metric=k,
                    value=v,
                )
                for k, v in m.items()
            ]
            print(
                sec,
                nm,
                {k: round(v, 3) for k, v in m.items()},
                f"{time.time()-t1:.1f}s",
                flush=True,
            )
        if rows:
            log_runs(cfg, rows)
        # ---- figure per section: degree distributions + graph on a window
        fig = plt.figure(figsize=(17, 9))
        gs = fig.add_gridspec(2, 3)
        for j, grp in enumerate(["radius", "knn", "delaunay"]):
            ax = fig.add_subplot(gs[0, j])
            for nm in [n for n in names if n.startswith(grp)]:
                d = degs[nm]
                ax.hist(
                    d,
                    bins=np.arange(0, min(d.max(), 120) + 2) - 0.5,
                    histtype="step",
                    density=True,
                    lw=1.4,
                    label=nm.split("_", 1)[1],
                )
            ax.set_title(f"{sec}: degree, {grp}")
            ax.set_xlabel("neighbors per cell")
            ax.legend(frameon=False, fontsize=8, title="param")
            ax.spines[["top", "right"]].set_visible(False)
        # window around the densest region
        w = G["draw_window_um"]
        H2, xe, ye = np.histogram2d(
            xy[:, 0],
            xy[:, 1],
            bins=[
                np.arange(xy[:, 0].min(), xy[:, 0].max() + w, w / 2),
                np.arange(xy[:, 1].min(), xy[:, 1].max() + w, w / 2),
            ],
        )
        ix, iy = np.unravel_index(np.argmax(H2), H2.shape)
        x0, y0 = xe[ix], ye[iy]
        sel = np.where(
            (xy[:, 0] >= x0)
            & (xy[:, 0] < x0 + w)
            & (xy[:, 1] >= y0)
            & (xy[:, 1] < y0 + w)
        )[0]
        for j, nm in enumerate(["radius_50", "knn_10", "delaunay_50"]):
            ax = fig.add_subplot(gs[1, j])
            A = sp.load_npz(P(cfg, "intermediate", "graphs", f"{sec}_{nm}_{HG}.npz"))[
                sel
            ][:, sel].tocoo()
            k = A.row < A.col
            segs = np.stack([xy[sel[A.row[k]]], xy[sel[A.col[k]]]], axis=1)
            ax.add_collection(
                LineCollection(segs, colors="#999999", linewidths=0.3, zorder=1)
            )
            ax.scatter(xy[sel, 0], xy[sel, 1], s=3, c=BLUE, zorder=2)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_title(f"{nm} ({len(sel)} cells, {w:.0f} um window)")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"{sec}: median NN distance {np.median(nn):.1f} um, cell diameter ~{diam:.1f} um, 50 um = {50/diam:.1f} cell diameters"
        )
        fig.tight_layout()
        save_fig(fig, cfg, f"graphs_{sec}")
        plt.close(fig)
        print(sec, "done in", round(time.time() - t0), "s")


def _consensus_niches(cfg):
    """Compute neighbor compositions, consensus niches at fixed k and their agreement tables."""
    import scipy.sparse as sp
    import scanpy as sc
    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        adjusted_rand_score as ARI,
        normalized_mutual_info_score as NMI,
        silhouette_score,
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S4 = cfg["step4"]
    N = cfg["niches"]
    HD = chash(cfg, "data")
    HG = chash(cfg, "data", "graph")
    HS = chash(cfg, "data", "graph", "niches", "step4")
    secs = list(cfg["data"]["sections"])
    LV = N["label_level"]
    GR = S4["consensus_graphs"]
    MODES = S4["unlabeled_modes"]
    KS = S4["fixed_k"]
    seed = N["seed"]
    pat = {s: cfg["data"]["sections"][s]["patient"] for s in secs}
    OBS = {
        s: sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{s}_{HD}.h5ad"), backed="r")
        .obs[["x_centroid", "y_centroid", LV, "celltype", "is_myeloid"]]
        .copy()
        for s in secs
    }
    types = sorted(set(pd.concat(OBS.values())[LV].astype(str)) - {"unlabeled"}) + [
        "unlabeled"
    ]
    tix = {t: i for i, t in enumerate(types)}

    # ---------- composition
    ids, comp, nnb = (
        [],
        {(m, g): [] for m in MODES for g in GR},
        {(m, g): [] for m in MODES for g in GR},
    )
    for s in secs:
        o = OBS[s]
        my = np.where(o["is_myeloid"].values)[0]
        T = sp.csr_matrix(
            (np.ones(len(o)), (np.arange(len(o)), o[LV].astype(str).map(tix).values)),
            shape=(len(o), len(types)),
        )
        ids += [(s, o.index[i]) for i in my]
        for g in GR:
            G = sp.load_npz(
                P(cfg, "intermediate", "graphs", f"{s}_{g}_{HG}.npz")
            ).tocsr()
            C = (G[my] @ T).toarray()
            with np.errstate(invalid="ignore", divide="ignore"):
                comp[("count", g)].append(C / C.sum(1, keepdims=True))
                nnb[("count", g)].append(C.sum(1))
                Cl = C[:, :-1]
                comp[("exclude", g)].append(Cl / Cl.sum(1, keepdims=True))
                nnb[("exclude", g)].append(Cl.sum(1))
    ids = pd.MultiIndex.from_tuples(ids, names=["section", "cell"])
    comp = {k: np.vstack(v) for k, v in comp.items()}
    nnb = {k: np.concatenate(v) for k, v in nnb.items()}
    valid = np.all([nnb[k] >= 1 for k in nnb], axis=0)
    print(
        "myeloid cells",
        len(ids),
        "valid in all graphs and modes",
        valid.sum(),
        flush=True,
    )
    ids = ids[valid]
    comp = {k: v[valid] for k, v in comp.items()}
    tab = pd.DataFrame(index=ids).reset_index()
    tab["patient"] = tab.section.map(pat)
    sub = pd.concat(
        [
            OBS[s]
            .loc[tab.cell[tab.section == s], ["celltype", "x_centroid", "y_centroid"]]
            .assign(section=s)
            for s in secs
        ]
    )
    tab["subtype"] = sub["celltype"].values
    tab["x"] = sub["x_centroid"].values
    tab["y"] = sub["y_centroid"].values
    tab["unlabeled_frac"] = comp[("count", GR[0])][:, -1]
    types_ex = types[:-1]

    # ---------- anatomical labels (AF)
    meta = pd.read_csv(
        os.path.join(cfg["paths"]["root"], cfg["paths"]["labels_csv"]), low_memory=False
    ).set_index("bc", drop=False)

    def load_bins(f):
        d = pd.read_csv(
            os.path.join(cfg["paths"]["root"], S4["af_dir"], f),
            usecols=lambda c: c in ("geometry", "Assigned_AF", "sample"),
        )
        xy = np.array(
            [[float(v) for v in re.findall(r"-?\d+\.?\d*", g)][:6] for g in d.geometry]
        )
        d["xmin"] = xy[:, 0]
        d["ymin"] = xy[:, 1]
        d["xmax"] = xy[:, 2]
        d["ymax"] = xy[:, 5]
        return d

    def af_lookup(b, x, y):
        w = np.median(b.xmax - b.xmin)
        x0, y0 = b.xmin.min(), b.ymin.min()
        key = lambda i, j: i.astype(np.int64) * 1_000_003 + j.astype(np.int64)
        t = dict(
            zip(
                key(
                    np.floor((b.xmin.values - x0) / w + 0.5),
                    np.floor((b.ymin.values - y0) / w + 0.5),
                ),
                b.Assigned_AF.values,
            )
        )
        return np.array(
            [
                t.get(k, None)
                for k in key(np.floor((x - x0) / w), np.floor((y - y0) / w))
            ],
            dtype=object,
        )

    af = pd.Series(index=range(len(tab)), dtype=object)
    bins = {f: load_bins(f) for f in set(S4["af_files"].values())}
    for s in secs:
        p = pat[s]
        b = bins[S4["af_files"][p]]
        if p in ("SNU18", "SNU25"):
            b = b[b["sample"] == ("SNU18" if s == "S6" else s)]
        m = tab.section == s
        mm = meta[meta["sample"] == cfg["data"]["sections"][s]["sample"]].loc[
            tab.cell[m]
        ]
        cx = ((mm.x1 + mm.x2) / 2).values
        cy = ((mm.y1 + mm.y2) / 2).values
        af[m.values] = af_lookup(b, cx, cy)
    tab["af"] = af.values
    print(
        "AF coverage per section:",
        tab.groupby("section")["af"]
        .apply(lambda v: round(v.notna().mean(), 3))
        .to_dict(),
        flush=True,
    )

    # ---------- consensus + fixed-k clustering
    def km(X, k):
        return KMeans(k, n_init=S4["kmeans_n_init"], random_state=seed).fit(X)

    cons = {m: np.mean([comp[(m, g)] for g in GR], axis=0) for m in MODES}
    lab = {}
    rows_g, rows_p, rows_af, rows_sum = [], [], [], []
    for m in MODES:
        for k in KS:
            L = km(cons[m], k).labels_
            lab[(m, "consensus", k)] = L
            for g in GR:
                lab[(m, g, k)] = km(comp[(m, g)], k).labels_
            # across graphs (fixed k)
            for i, g1 in enumerate(GR):
                rows_g.append(
                    dict(mode=m, k=k, a=g1, b="consensus", ari=ARI(lab[(m, g1, k)], L))
                )
                for g2 in GR[i + 1 :]:
                    rows_g.append(
                        dict(
                            mode=m,
                            k=k,
                            a=g1,
                            b=g2,
                            ari=ARI(lab[(m, g1, k)], lab[(m, g2, k)]),
                        )
                    )
            # across patients: fit on A (consensus composition), assign B by nearest centroid, vs independent clustering of B
            pats = sorted(tab.patient.unique())
            idx = {p: np.where(tab.patient.values == p)[0] for p in pats}
            ind = {p: km(cons[m][idx[p]], k) for p in pats}
            for a in pats:
                for b in pats:
                    if a != b:
                        rows_p.append(
                            dict(
                                mode=m,
                                k=k,
                                fit_on=a,
                                assigned_to=b,
                                ari=ARI(
                                    ind[b].labels_, ind[a].predict(cons[m][idx[b]])
                                ),
                            )
                        )
            # external: authors' anatomical labels
            ok = tab.af.notna().values
            for p in pats + ["all"]:
                sel = ok if p == "all" else ok & (tab.patient.values == p)
                rows_af.append(
                    dict(
                        mode=m,
                        k=k,
                        patient=p,
                        n=int(sel.sum()),
                        ari=ARI(tab.af.values[sel], L[sel]),
                        nmi=NMI(tab.af.values[sel], L[sel]),
                    )
                )
            rows_sum.append(
                dict(
                    mode=m,
                    k=k,
                    silhouette=silhouette_score(
                        cons[m], L, sample_size=20000, random_state=seed
                    ),
                )
            )
            print(m, "k", k, "done", flush=True)
    # across unannotated treatments, and the tissue-edge niche
    rows_t, rows_e = [], []
    for k in KS:
        Lc, Le = lab[("count", "consensus", k)], lab[("exclude", "consensus", k)]
        rows_t.append(dict(k=k, ari_count_vs_exclude=ARI(Lc, Le)))
        mean_unl = pd.Series(tab.unlabeled_frac.values).groupby(Lc).mean()
        e = int(mean_unl.idxmax())
        sel = Lc == e
        ct = pd.crosstab(Lc[sel], Le[sel]).iloc[0] / sel.sum()
        rows_e.append(
            dict(
                k=k,
                edge_niche=e,
                n_cells=int(sel.sum()),
                share_of_all=sel.mean(),
                mean_unlabeled_frac_edge=mean_unl[e],
                mean_unlabeled_frac_other=float(tab.unlabeled_frac.values[~sel].mean()),
                largest_exclude_niche_share=float(ct.max()),
                exclude_niche_of_largest=int(ct.idxmax()),
                cells_with_unl_ge_0_3=float((tab.unlabeled_frac.values >= 0.3).mean()),
                edge_niche_ge_0_3_share=float(
                    (tab.unlabeled_frac.values[sel] >= 0.3).mean()
                ),
            )
        )
    res = {
        n: pd.DataFrame(r)
        for n, r in [
            ("ari_across_graphs_fixed_k", rows_g),
            ("ari_across_patients_fixed_k", rows_p),
            ("ari_vs_anatomical_labels", rows_af),
            ("consensus_silhouette", rows_sum),
            ("ari_count_vs_exclude", rows_t),
            ("edge_niche_dependence", rows_e),
        ]
    }
    for n, d in res.items():
        d.to_csv(P(cfg, "results", f"{n}_{HS}.csv"), index=False)
    # save for the held-out-section step
    out = tab.copy()
    for m in MODES:
        for k in KS:
            out[f"niche_{m}_k{k}"] = lab[(m, "consensus", k)]
    out.to_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet"))
    np.savez_compressed(
        P(cfg, "intermediate", "niches", f"composition_{HS}.npz"),
        types=np.array(types),
        **{f"{m}__{g}": comp[(m, g)] for m in MODES for g in GR},
    )
    log_runs(
        cfg,
        [
            dict(
                step="05_consensus",
                config_hash=HS,
                section="pooled",
                setting=f"{r.mode}_k{r.k}_{r.a}_vs_{r.b}",
                metric="ari",
                value=r.ari,
            )
            for r in res["ari_across_graphs_fixed_k"].itertuples()
        ],
    )

    # ---------- figures (default mode)
    dm = cfg["reporting"]["default_unlabeled_mode"]
    cm = plt.get_cmap("tab10")
    fig, axs = plt.subplots(1, len(KS), figsize=(5.2 * len(KS), 4.6))
    for ax, k in zip(np.atleast_1d(axs), KS):
        L = lab[(dm, "consensus", k)]
        mu = (
            pd.DataFrame(
                comp[(dm, GR[0])], columns=types if dm == "count" else types_ex
            )
            .groupby(L)
            .mean()
        )
        cn = pd.Series(L).value_counts().sort_index()
        ax.imshow(mu.values, cmap="Blues", aspect="auto", vmin=0, vmax=0.5)
        ax.set_xticks(range(mu.shape[1]))
        ax.set_xticklabels(mu.columns, rotation=70, ha="right", fontsize=7)
        ax.set_yticks(range(k))
        ax.set_yticklabels([f"{i} (n={cn[i]:,})" for i in mu.index], fontsize=8)
        ax.set_title(f"consensus niches, k={k} ({dm})", fontsize=10)
        for i in range(mu.shape[0]):
            for j in range(mu.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{mu.values[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if mu.values[i, j] > 0.3 else "black",
                )
    fig.tight_layout()
    save_fig(fig, cfg, "consensus_niche_composition")
    plt.close(fig)
    k = 4
    ok = tab.af.notna().values
    ct = pd.crosstab(
        lab[(dm, "consensus", k)][ok], tab.af.values[ok], normalize="index"
    )
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct.shape[1]))
    ax.set_xticklabels(ct.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"niche {i}" for i in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(
                j,
                i,
                f"{ct.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if ct.values[i, j] > 0.4 else "black",
            )
    ax.set_title(
        "consensus niches (k=4) vs authors' anatomical labels (row-normalized)"
    )
    fig.tight_layout()
    save_fig(fig, cfg, "consensus_niches_vs_anatomical")
    plt.close(fig)
    for s in secs:
        o = OBS[s]
        fig, axs = plt.subplots(
            1,
            len(KS),
            figsize=(
                5.5 * len(KS),
                5 * np.ptp(o.y_centroid) / max(np.ptp(o.x_centroid), 1) + 0.5,
            ),
        )
        for ax, kk in zip(np.atleast_1d(axs), KS):
            ax.scatter(o.x_centroid, o.y_centroid, s=0.2, c="#dddddd", rasterized=True)
            m_ = (tab.section == s).values
            L = lab[(dm, "consensus", kk)][m_]
            ax.scatter(
                tab.x[m_],
                tab.y[m_],
                s=1.2,
                c=[cm(int(i) % 10) for i in L],
                rasterized=True,
            )
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{s}: consensus niches k={kk}")
        fig.tight_layout()
        save_fig(fig, cfg, f"consensus_niches_{s}")
        plt.close(fig)
    print("done")


def _ot_run(cfg, a_):
    """Map held-out cells onto landmarks with fused Gromov-Wasserstein optimal transport and score the maps."""
    import threading
    import resource
    import scipy.sparse as sp
    import scanpy as sc
    import harmonypy as hm
    import jax.numpy as jnp
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import accuracy_score, f1_score
    from ott.geometry import geometry
    from ott.problems.quadratic import quadratic_problem
    from ott.solvers.quadratic import gromov_wasserstein as gw
    from ott.solvers.linear import sinkhorn

    S4 = cfg["step4"]
    S5 = cfg["step5"]
    HD = chash(cfg, "data")
    HG = chash(cfg, "data", "graph")
    HS = chash(cfg, "data", "graph", "niches", "step4")
    GR = S4["consensus_graphs"]
    MODE = cfg["reporting"]["default_unlabeled_mode"]
    KS = S4["fixed_k"]
    H = S4["holdout"]
    SEC = a_.section or S4["baseline_section"]
    HK = S4["hit_k"]
    reps = a_.repeats if a_.repeats is not None else list(range(H["repeats"]))
    methods = a_.methods or S5["methods"]
    T1_ = 1.0
    grid = (
        [
            (
                float(c.split(",")[0]),
                float(c.split(",")[1]),
                c.split(",")[2],
                float(c.split(",")[3]),
            )
            for c in a_.configs.split(";")
        ]
        if a_.configs
        else (
            [(0.5, 0.01, "euclid", T1_), (0.5, 0.01, "spath", T1_)]
            if a_.grid == "test"
            else (
                [
                    (0.05, 0.1, "euclid", T1_),
                    (0.1, 0.1, "euclid", T1_),
                    (0.3, 0.1, "euclid", T1_),
                    (0.05, 0.01, "euclid", T1_),
                ]
                if a_.grid == "diag"
                else (
                    [
                        (al, ep, st, T1_)
                        for st in S5["structure"]
                        for ep in S5["epsilon_expand"]
                        for al in S5["alpha_expand"]
                    ]
                    if a_.grid == "expand"
                    else (
                        [
                            (al, ep, st, tu)
                            for st in S5["tau_structure"]
                            for tu in S5["tau_values"]
                            for ep in S5["tau_epsilon"]
                            for al in S5["tau_alpha"]
                        ]
                        if a_.grid == "tau"
                        else [
                            (al, ep, st, T1_)
                            for st in S5["structure"]
                            for ep in S5["epsilon"]
                            for al in S5["alpha"]
                        ]
                    )
                )
            )
        )
    )

    # ---------------- data (same construction as the graph step)
    tab = pd.read_parquet(
        P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")
    )
    Z = np.load(
        P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True
    )
    sel = np.where(tab.section.values == SEC)[0]
    sub = tab.iloc[sel].reset_index(drop=True)
    full = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad"))
    pos = full.obs_names.get_indexer(sub.cell.values)
    ad = full[sub.cell.values].copy()
    ad.X = ad.layers["counts"].copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    X = np.asarray(
        ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32
    )
    xy = sub[["x", "y"]].to_numpy()
    n = len(sub)
    all_xy = full.obsm["spatial"]
    SIM = (
        pd.read_parquet(a_.simvi).reindex(sub.cell.values).to_numpy(dtype=np.float32)
        if a_.simvi
        else None
    )
    comp = {g: Z[f"{MODE}__{g}"][sel] for g in GR}
    niche = {k: sub[f"niche_{MODE}_k{k}"].values for k in KS}
    G = H["grid"]
    tile = lambda p_: (
        np.clip(
            np.floor((p_[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G), 0, G - 1
        ).astype(int)
        * G
        + np.clip(
            np.floor((p_[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G), 0, G - 1
        ).astype(int)
    )
    tile_my = tile(xy)
    tile_all = tile(all_xy)
    Gr = sp.load_npz(
        P(cfg, "intermediate", "graphs", f"{SEC}_delaunay_50_{HG}.npz")
    ).tocoo()
    elen = np.linalg.norm(all_xy[Gr.row] - all_xy[Gr.col], axis=1)

    def holdout(rep):  # same holdout as the graph step
        rng = np.random.default_rng(H["seed"] + rep)
        held = np.zeros(n, bool)
        tiles = []
        for t in rng.permutation(G**2):
            if (tile_my == t).sum() == 0:
                continue
            held |= tile_my == t
            tiles.append(int(t))
            if held.mean() >= H["fraction"]:
                break
        return held, tiles

    def holdout_any(rep):
        held, tiles = holdout(rep)
        if a_.holdout == "block":
            return held, tiles
        rng = np.random.default_rng(500 + rep)
        hr_ = np.zeros(n, bool)
        hr_[rng.choice(n, int(held.sum()), replace=False)] = True
        return hr_, []

    def cosine(Y, Yh):
        return float(
            np.mean(
                (Y * Yh).sum(1)
                / np.maximum(
                    np.linalg.norm(Y, axis=1) * np.linalg.norm(Yh, axis=1), 1e-12
                )
            )
        )

    def r2(Y, Yh):
        return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

    def hit_rate(true_xy, pred_xy, rng):
        a = cKDTree(true_xy).query(true_xy, k=HK + 1)[1][:, 1:]
        pj = pred_xy + rng.normal(0, 1e-6, pred_xy.shape)
        b = cKDTree(pj).query(pj, k=HK + 1)[1][:, 1:]
        return float(np.mean([len(set(a[i]) & set(b[i])) / HK for i in range(len(a))]))

    def entropy(Pm):
        Pm = np.clip(Pm, 1e-12, None)
        return -(Pm * np.log(Pm)).sum(1)

    class Watchdog:
        def __init__(self, label):
            self.label = label
            self.t = threading.Timer(S5["timeout_min"] * 60, self.fire)

        def fire(self):
            print(
                f"TIMEOUT: {self.label} exceeded {S5['timeout_min']} min; stopping the run for reporting",
                flush=True,
            )
            os._exit(3)

        def __enter__(self):
            self.t.start()
            return self

        def __exit__(self, *a):
            self.t.cancel()

    def solve_fgw(Cx, Cy, Cxy, a, b, alpha, eps, tau=1.0):
        Cx = Cx / Cx.mean()
        Cy = Cy / Cy.mean()
        Cxy = Cxy / Cxy.mean()
        prob = quadratic_problem.QuadraticProblem(
            geometry.Geometry(cost_matrix=jnp.asarray(Cx)),
            geometry.Geometry(cost_matrix=jnp.asarray(Cy)),
            geom_xy=geometry.Geometry(cost_matrix=jnp.asarray(Cxy)),
            fused_penalty=(1 - alpha) / alpha,
            a=jnp.asarray(a),
            b=jnp.asarray(b),
            tau_a=1.0,
            tau_b=tau,
        )  # source (held-out cells) fully conserved; target (landmarks) relaxed when tau < 1
        out = gw.GromovWasserstein(
            linear_solver=sinkhorn.Sinkhorn(
                max_iterations=S5["sinkhorn_max_iterations"], threshold=1e-3
            ),
            epsilon=eps / alpha,
            max_iterations=S5["max_iterations"],
            threshold=1e-3,
        )(
            prob
        )  # eps is defined on the convex cost alpha*GW + (1-alpha)*linear; OTT's fused cost is GW + penalty*linear = convex cost / alpha
        return np.asarray(out.matrix, dtype=np.float32), bool(out.converged)

    # ---------------- results store (resumable)
    suffix = ("_" + a_.tag) if a_.tag else ""
    res_path = P(
        cfg, "results", f"{'ot_shift' if a_.simvi else 'ot_composition'}{suffix}.csv"
    )
    done = set()
    if os.path.exists(res_path):
        d0 = pd.read_csv(res_path)
        if "tau" not in d0:
            d0["tau"] = 1.0
        done = set(
            zip(
                d0.repeat,
                d0.method,
                d0.alpha,
                d0.epsilon,
                d0.structure,
                d0.tau,
                d0.metric.where(d0.metric == "seconds"),
            )
        )

    def have(rep, m, al, ep, st, tu):
        return (rep, m, al, ep, st, tu, "seconds") in done

    def write(rows):
        pd.DataFrame([{**r, "holdout": a_.holdout} for r in rows]).to_csv(
            res_path, mode="a", header=not os.path.exists(res_path), index=False
        )

    for rep in reps:
        held, tiles = holdout_any(rep)
        tr = np.where(~held)[0]
        te = np.where(held)[0]
        rng = np.random.default_rng(100 + rep)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = np.clip((X - mu) / sd, -10, 10)
        pcs = PCA(S4["n_pcs"], random_state=0).fit(Xs[tr]).transform(Xs)
        ho = hm.run_harmony(
            pcs,
            pd.DataFrame({"batch": np.where(held, "heldout", "train")}),
            "batch",
            max_iter_harmony=10,
            verbose=False,
        )
        E = np.asarray(ho.Z_corr)
        E = E.T if E.shape[0] == pcs.shape[1] and E.shape[1] == n else E
        lm = np.sort(
            np.random.default_rng(1000 + rep).choice(
                tr, min(S5["landmarks"], len(tr)), replace=False
            )
        )
        nl = len(lm)
        print(
            f"repeat {rep}: held-out {len(te)}, landmarks {nl} (of {len(tr)} training), tiles {tiles}",
            flush=True,
        )
        Cx_all = cdist(E[te], E[te]).astype(np.float32)
        Cxy = cdist(E[te], E[lm], "sqeuclidean").astype(np.float32)
        # structure among landmarks
        Cy = {"euclid": cdist(xy[lm], xy[lm]).astype(np.float32)}
        need_spath = any(g_[2] == "spath" for g_ in grid)
        if need_spath:
            t0 = time.time()
            keep = ~np.isin(tile_all, np.unique(tile_my[held]))
            em = keep[Gr.row] & keep[Gr.col]
            A = sp.csr_matrix(
                (elen[em], (Gr.row[em], Gr.col[em])), shape=(len(all_xy),) * 2
            )
            A = A.maximum(A.T)
            cap = S5["geodesic_cap_um"]
            D = np.empty((nl, nl), np.float32)
            for i0 in range(0, nl, 500):
                d_ = dijkstra(
                    A, directed=False, indices=pos[lm[i0 : i0 + 500]], limit=cap
                )
                D[i0 : i0 + 500] = d_[:, pos[lm]]
            fin = np.isfinite(D)
            unreach = (~fin).mean()
            D[~fin] = D[fin].max() * 1.3
            Cy["spath"] = D
            print(
                f"  geodesic distances among landmarks: {time.time()-t0:.0f}s, {unreach:.1%} unreachable (set to 1.3 x max), max finite {D[fin].max():.0f} um",
                flush=True,
            )
        comp_l = {g: comp[g][lm] for g in GR}
        lab_l = {k: niche[k][lm] for k in KS}
        nich_l = lab_l[S5["coarse_k"]]
        # metacells for hierarchical stage 1
        meta_id = np.zeros(nl, int)
        nxt = 0
        for c in sorted(set(nich_l)):
            idx = np.where(nich_l == c)[0]
            kc = max(1, int(round(S5["n_metacells"] * len(idx) / nl)))
            km = KMeans(kc, n_init=3, random_state=0).fit(xy[lm[idx]])
            meta_id[idx] = km.labels_ + nxt
            nxt += kc
        M = nxt
        meta_niche = np.array([nich_l[meta_id == m][0] for m in range(M)])
        meta_E = np.stack([E[lm][meta_id == m].mean(0) for m in range(M)])
        meta_xy = np.stack([xy[lm][meta_id == m].mean(0) for m in range(M)])
        meta_rep = np.array(
            [
                np.where(meta_id == m)[0][
                    np.argmin(((xy[lm][meta_id == m] - meta_xy[m]) ** 2).sum(1))
                ]
                for m in range(M)
            ]
        )
        Cxy_meta = cdist(E[te], meta_E, "sqeuclidean").astype(np.float32)
        Cy_meta = {"euclid": cdist(meta_xy, meta_xy).astype(np.float32)}
        if need_spath:
            Cy_meta["spath"] = D[np.ix_(meta_rep, meta_rep)]
        # kNN-regression reference on the same landmark set
        nn = NearestNeighbors(n_neighbors=S4["knn_regression_k"]).fit(E[lm])
        nb = nn.kneighbors(E[te])[1]

        def evaluate(T, label, extra):
            Tn = T / T.sum(1, keepdims=True)
            rows = []

            def rec(metric, v, graph="all", k=""):
                rows.append(
                    dict(repeat=rep, **label, graph=graph, k=k, metric=metric, value=v)
                )

            loc = Tn @ xy[lm]
            rec("neighbor_hit_rate", hit_rate(xy[te], loc, rng))
            rec("neighbor_hit_rate_argmax", hit_rate(xy[te], xy[lm][Tn.argmax(1)], rng))
            rec(
                "loc_err_median_um",
                float(np.median(np.linalg.norm(loc - xy[te], axis=1))),
            )
            rec(
                "loc_err_median_argmax_um",
                float(np.median(np.linalg.norm(xy[lm][Tn.argmax(1)] - xy[te], axis=1))),
            )
            if SIM is not None:
                rec("r2_simvi_s", r2(SIM[te], Tn @ SIM[lm]))
            for g in GR:
                Y = comp[g][te]
                Yh = Tn @ comp_l[g]
                rec("r2", r2(Y, Yh), g)
                rec("cosine", cosine(Y, Yh), g)
            for k in KS:
                ks_ = sorted(set(lab_l[k]))
                Pk = np.stack([Tn[:, lab_l[k] == c].sum(1) for c in ks_], 1)
                pred = np.array(ks_)[Pk.argmax(1)]
                yt = niche[k][te]
                rec("niche_accuracy", accuracy_score(yt, pred), "all", k)
                rec("niche_macro_f1", f1_score(yt, pred, average="macro"), "all", k)
                rec("niche_entropy_mean", float(entropy(Pk).mean()), "all", k)
            rec("row_entropy_mean", float(entropy(Tn).mean()))
            return rows

        knn_key = (rep, "knn-regression-landmarks", 0, 0, "none", 1.0, "seconds")
        if knn_key not in done:
            Tk = np.zeros((len(te), nl), np.float32)
            np.put_along_axis(Tk, nb, 1.0, axis=1)
            write(
                evaluate(
                    Tk,
                    dict(
                        method="knn-regression-landmarks",
                        alpha=0,
                        epsilon=0,
                        structure="none",
                        tau=1.0,
                    ),
                    {},
                )
                + [
                    dict(
                        repeat=rep,
                        method="knn-regression-landmarks",
                        alpha=0,
                        epsilon=0,
                        structure="none",
                        tau=1.0,
                        graph="all",
                        k="",
                        metric="seconds",
                        value=0.0,
                    )
                ]
            )
            done.add(knn_key)
        ref_key = (rep, "permuted-landmarks", 0, 0, "none", 1.0, "seconds")
        if ref_key not in done:
            Tp = np.zeros((len(te), nl), np.float32)
            Tp[np.arange(len(te)), rng.integers(0, nl, len(te))] = 1.0
            write(
                evaluate(
                    Tp,
                    dict(
                        method="permuted-landmarks",
                        alpha=0,
                        epsilon=0,
                        structure="none",
                        tau=1.0,
                    ),
                    {},
                )
                + [
                    dict(
                        repeat=rep,
                        method="permuted-landmarks",
                        alpha=0,
                        epsilon=0,
                        structure="none",
                        tau=1.0,
                        graph="all",
                        k="",
                        metric="seconds",
                        value=0.0,
                    )
                ]
            )
            done.add(ref_key)
        full_key = (rep, "knn-regression-full", 0, 0, "none", 1.0, "seconds")
        if full_key not in done:
            nbf = (
                NearestNeighbors(n_neighbors=S4["knn_regression_k"])
                .fit(E[tr])
                .kneighbors(E[te])[1]
            )
            nbf = tr[nbf]
            rows_ = []

            def rec_(metric, v, graph="all", k=""):
                rows_.append(
                    dict(
                        repeat=rep,
                        method="knn-regression-full",
                        alpha=0,
                        epsilon=0,
                        structure="none",
                        tau=1.0,
                        graph=graph,
                        k=k,
                        metric=metric,
                        value=v,
                    )
                )

            locf = xy[nbf].mean(1)
            rec_("neighbor_hit_rate", hit_rate(xy[te], locf, rng))
            rec_(
                "loc_err_median_um",
                float(np.median(np.linalg.norm(locf - xy[te], axis=1))),
            )
            for g in GR:
                rec_("r2", r2(comp[g][te], comp[g][nbf].mean(1)), g)
            if SIM is not None:
                rec_("r2_simvi_s", r2(SIM[te], SIM[nbf].mean(1)))
            rows_.append(
                dict(
                    repeat=rep,
                    method="knn-regression-full",
                    alpha=0,
                    epsilon=0,
                    structure="none",
                    tau=1.0,
                    graph="all",
                    k="",
                    metric="seconds",
                    value=0.0,
                )
            )
            write(rows_)
            done.add(full_key)
        # ---------------- sweep
        for alpha, eps, st, tu in grid:
            for meth in methods:
                if have(rep, meth, alpha, eps, st, tu):
                    continue
                lab = dict(method=meth, alpha=alpha, epsilon=eps, structure=st, tau=tu)
                t1 = time.time()
                conv = True
                with Watchdog(
                    f"rep {rep} {meth} alpha={alpha} eps={eps} {st} tau={tu}"
                ):
                    if meth == "flat":
                        T, conv = solve_fgw(
                            Cx_all,
                            Cy[st],
                            Cxy,
                            np.ones(len(te), np.float32) / len(te),
                            np.ones(nl, np.float32) / nl,
                            alpha,
                            eps,
                            tu,
                        )
                    else:
                        T1, c1 = solve_fgw(
                            Cx_all,
                            Cy_meta[st],
                            Cxy_meta,
                            np.ones(len(te), np.float32) / len(te),
                            np.ones(M, np.float32) / M,
                            alpha,
                            eps,
                            tu,
                        )
                        conv = c1
                        cl = sorted(set(nich_l))
                        p = np.stack([T1[:, meta_niche == c].sum(1) for c in cl], 1)
                        p = p / p.sum(1, keepdims=True)
                        T = np.zeros((len(te), nl), np.float32)
                        for ci, c in enumerate(cl):
                            S = np.where(p[:, ci] >= S5["soft_niche_threshold"])[0]
                            Lc = np.where(nich_l == c)[0]
                            if len(S) == 0 or len(Lc) == 0:
                                continue
                            a = (p[S, ci] / p[S, ci].sum()).astype(np.float32)
                            T2, c2 = solve_fgw(
                                Cx_all[np.ix_(S, S)],
                                Cy[st][np.ix_(Lc, Lc)],
                                Cxy[np.ix_(S, Lc)],
                                a,
                                np.ones(len(Lc), np.float32) / len(Lc),
                                alpha,
                                eps,
                                tu,
                            )
                            conv &= c2
                            T[np.ix_(S, Lc)] += (T2 / T2.sum(1, keepdims=True)) * p[
                                S, ci
                            ][:, None]
                        T = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
                secs = time.time() - t1
                rows = evaluate(T, lab, {})
                mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                rows += [
                    dict(repeat=rep, **lab, graph="all", k="", metric=m_, value=v_)
                    for m_, v_ in [
                        ("seconds", secs),
                        ("converged", float(conv)),
                        ("peak_rss_gb", mem),
                    ]
                ]
                write(rows)
                done.add((rep, meth, alpha, eps, st, tu, "seconds"))
                r2v = [
                    r["value"]
                    for r in rows
                    if r["metric"] == "r2" and r["graph"] == GR[0]
                ][0]
                hv = [r["value"] for r in rows if r["metric"] == "neighbor_hit_rate"][0]
                print(
                    f"  rep {rep} {meth:4s} alpha={alpha} eps={eps} {st:6s} tau={tu}: {secs:6.0f}s conv={conv} R2={r2v:.3f} hit={hv:.4f} rss={mem:.1f}GB",
                    flush=True,
                )
    print("done")


def _noise_ceiling_run(cfg, a_):
    """Split-half and cross-graph noise ceilings of the composition target on held-out cells."""
    import scipy.sparse as sp
    import scanpy as sc

    S4 = cfg["step4"]
    HD = chash(cfg, "data")
    HG = chash(cfg, "data", "graph")
    HS = chash(cfg, "data", "graph", "niches", "step4")
    SEC = a_.section or S4["baseline_section"]
    H = S4["holdout"]
    G = H["grid"]
    LV = cfg["niches"]["label_level"]
    tab = pd.read_parquet(
        P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")
    )
    sub = tab[tab.section == SEC].reset_index(drop=True)
    n = len(sub)
    full = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad"), backed="r")
    obs = full.obs
    pos = obs.index.get_indexer(sub.cell.values)
    types = sorted(set(obs[LV].astype(str)) - {"unlabeled"})
    tix = {t: i for i, t in enumerate(types)}
    lab_all = obs[LV].astype(str).map(lambda t: tix.get(t, -1)).values
    xy = sub[["x", "y"]].to_numpy()
    tile_my = np.minimum(
        ((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1
    ) * G + np.minimum(
        ((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1
    )

    def holdout(rep):
        rng = np.random.default_rng(H["seed"] + rep)
        held = np.zeros(n, bool)
        for t in rng.permutation(G**2):
            if (tile_my == t).sum() == 0:
                continue
            held |= tile_my == t
            if held.mean() >= H["fraction"]:
                break
        return held

    def holdout_random(rep, size):
        rng = np.random.default_rng(500 + rep)
        h = np.zeros(n, bool)
        h[rng.choice(n, size, replace=False)] = True
        return h

    def r2(Y, Yh):
        return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

    def neighbor_lists(graph):
        A = sp.load_npz(
            P(cfg, "intermediate", "graphs", f"{SEC}_{graph}_{HG}.npz")
        ).tocsr()
        out = []
        for i in pos:
            nb = A.indices[A.indptr[i] : A.indptr[i + 1]]
            t = lab_all[nb]
            out.append(t[t >= 0])
        return out

    def comp_from(lists):
        C = np.zeros((len(lists), len(types)))
        m = np.zeros(len(lists))
        for i, t in enumerate(lists):
            if len(t):
                np.add.at(C[i], t, 1)
                m[i] = len(t)
        return C, m

    nb50 = neighbor_lists("delaunay_50")
    nb75 = neighbor_lists("radius_75")
    C50, m50 = comp_from(nb50)
    C75, m75 = comp_from(nb75)
    F50 = C50 / np.maximum(m50[:, None], 1)
    F75 = C75 / np.maximum(m75[:, None], 1)
    # split-half compositions (20 random splits)
    rng = np.random.default_rng(0)
    NS = 20
    HA = np.zeros((NS, n, len(types)))
    HB = np.zeros_like(HA)
    ok = np.zeros(n, bool)
    for s_ in range(NS):
        for i, t in enumerate(nb50):
            m = len(t)
            if m < 2:
                continue
            p = rng.permutation(m)
            h = m // 2
            a, b = t[p[:h]], t[p[h : 2 * h]]
            np.add.at(HA[s_, i], a, 1.0 / h)
            np.add.at(HB[s_, i], b, 1.0 / h)
            ok[i] = True
    rows = []
    for regime in ["block", "random"]:
        for rep in range(H["repeats"]):
            hb = holdout(rep)
            held = hb if regime == "block" else holdout_random(rep, int(hb.sum()))
            # r2 uses the held-out mean as baseline, as in steps 4 and 5
            sel = held & ok
            r2s, rs = [], []
            for s_ in range(NS):
                A, B = HA[s_][sel], HB[s_][sel]
                r2s.append(r2(B, A))
                r2s.append(r2(A, B))
                ca, cb = (A - A.mean(0)).ravel(), (B - B.mean(0)).ravel()
                rs.append(float(np.corrcoef(ca, cb)[0, 1]))
            r_hh = float(np.mean(rs))
            sb = 2 * r_hh / (1 + r_hh)
            selx = held & (m50 >= 1) & (m75 >= 1)
            rows.append(
                dict(
                    holdout=regime,
                    repeat=rep,
                    n_heldout=int(held.sum()),
                    n_split=int(sel.sum()),
                    splithalf_r2=float(np.mean(r2s)),
                    splithalf_r=r_hh,
                    splithalf_spearman_brown=sb,
                    crossgraph_r2_r75_to_d50=r2(F50[selx], F75[selx]),
                    crossgraph_r2_d50_to_r75=r2(F75[selx], F50[selx]),
                    n_crossgraph=int(selx.sum()),
                    mean_labeled_neighbors_d50=float(m50[held].mean()),
                    mean_labeled_neighbors_r75=float(m75[held].mean()),
                )
            )
    R = pd.DataFrame(rows)
    R.to_csv(P(cfg, "results", f"noise_ceiling{a_.tag}.csv"), index=False)
    print(R.round(3).to_string(index=False))
    print(R.groupby("holdout").mean(numeric_only=True).round(3).T.to_string())


def _simvi_export_run(cfg, a_):
    """Export counts of the myeloid and microglia marker genes for SIMVI."""
    import scipy.sparse as sp
    import scanpy as sc

    HD = chash(cfg, "data")
    SECS = a_.sections or [cfg["step4"]["baseline_section"]]
    SEC = SECS[0]
    panel = pd.read_csv(
        os.path.join(
            cfg["paths"]["root"], "data", "TSKGA", "Fig5", "scRef_xeniumPanel.csv"
        ),
        index_col=0,
    )
    keep_major = {"Myeloid", "Microglia"}
    genes_keep = [
        g for g in panel.index if panel.loc[g, "major_celltype"] in keep_major
    ]
    print(
        "panel genes",
        len(panel),
        "kept (myeloid + microglia markers)",
        len(genes_keep),
        "excluded",
        len(panel) - len(genes_keep),
    )
    print(panel.major_celltype.value_counts().to_dict())
    outs, obss, edges, off = [], [], [], 0
    genes_keep0 = genes_keep
    for SEC in SECS:
        ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad"))
        missing = [g for g in genes_keep0 if g not in ad.var_names]
        print(SEC, "missing in h5ad:", missing)
        gk = [g for g in genes_keep0 if g in ad.var_names]
        outs.append(sp.csr_matrix(ad[:, gk].layers["counts"]))
        o = ad.obs[
            ["x_centroid", "y_centroid", "major", "celltype", "is_myeloid"]
        ].copy()
        o["batch"] = SEC
        obss.append(o)
        Gm = sp.load_npz(
            P(
                cfg,
                "intermediate",
                "graphs",
                f"{SEC}_delaunay_50_{chash(cfg,'data','graph')}.npz",
            )
        ).tocoo()
        edges.append((Gm.row + off, Gm.col + off))
        off += ad.n_obs
    X = sp.vstack(outs).tocsr()
    genes_keep = gk
    o = pd.concat(obss)
    out = os.path.join(
        cfg["paths"]["root"], "data", "simvi" + (f"_{a_.tag}" if a_.tag else "")
    )
    os.makedirs(out, exist_ok=True)
    sp.save_npz(os.path.join(out, "counts.npz"), X)
    open(os.path.join(out, "genes.txt"), "w").write("\n".join(genes_keep))
    o.to_csv(os.path.join(out, "obs.csv"))
    np.savez(
        os.path.join(out, "delaunay50_edges.npz"),
        row=np.concatenate([e[0] for e in edges]),
        col=np.concatenate([e[1] for e in edges]),
    )
    print(
        "cells",
        X.shape[0],
        "genes",
        X.shape[1],
        "counts per cell median",
        float(np.median(np.asarray(X.sum(1)).ravel())),
        "myeloid cells",
        int(o.is_myeloid.sum()),
    )


def _simvi_train(cfg, a):
    """Train SIMVI and save intrinsic and spatial latents with half-neighbor and Delaunay variants."""
    import scipy.sparse as sp
    import anndata as ad
    import torch
    from pytorch_lightning.utilities.seed import seed_everything
    from simvi.model import SimVI

    D = os.path.join(cfg["paths"]["root"], "data", a.dir)
    torch.set_num_threads(int(os.environ.get("NT_THREADS", "16")))
    X = sp.load_npz(f"{D}/counts.npz").astype(np.float32)
    obs = pd.read_csv(f"{D}/obs.csv", index_col=0)
    genes = open(f"{D}/genes.txt").read().split("\n")
    if a.max_cells and a.max_cells < X.shape[0]:
        keep = np.sort(
            np.random.default_rng(0).choice(X.shape[0], a.max_cells, replace=False)
        )
        X = X[keep]
        obs = obs.iloc[keep]
    adata = ad.AnnData(X=X, obs=obs.copy(), var=pd.DataFrame(index=genes))
    adata.obs["batch"] = (
        adata.obs["batch"].astype(str) if "batch" in adata.obs else "SNU21"
    )
    adata.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy(np.float32)
    print("cells", adata.n_obs, "genes", adata.n_vars, flush=True)
    SimVI.setup_anndata(adata, batch_key="batch")
    edge_index = SimVI.extract_edge_index(adata, n_neighbors=10, batch_key="batch")
    print("edge_index", tuple(edge_index.shape), flush=True)
    seed_everything(0)
    model = SimVI(
        adata,
        kl_weight=1,
        kl_gatweight=0.01,
        lam_mi=1000,
        permutation_rate=0.5,
        n_spatial=20,
        n_intrinsic=20,
    )
    t0 = time.time()
    model.train(
        edge_index,
        max_epochs=1 if a.time_test else a.epochs,
        batch_size=500,
        use_gpu=False,
        mae_epochs=1 if a.time_test else a.mae_epochs,
    )
    print(
        f"training {time.time()-t0:.0f}s for {1 if a.time_test else a.epochs} epochs",
        flush=True,
    )
    if a.time_test:
        sys.exit(0)
    out = {}

    def lat(ei, kind):
        return model.get_latent_representation(
            ei, representation_kind=kind, give_mean=True
        )

    out["z"] = lat(edge_index, "intrinsic")
    out["s"] = lat(edge_index, "interaction")
    print("latents", out["z"].shape, out["s"].shape, flush=True)
    # ceilings: halve every cell's neighbor set at random (disjoint halves A and B), and a Delaunay-50 graph
    ei = edge_index.numpy()
    center = 1 if len(np.unique(ei[1])) >= len(np.unique(ei[0])) * 0.99 else 0
    rng = np.random.default_rng(0)
    order = rng.permutation(ei.shape[1])
    ei_s = ei[:, order]
    srt = np.argsort(ei_s[center], kind="stable")
    ei_s = ei_s[:, srt]
    cnt = np.bincount(ei_s[center], minlength=adata.n_obs)
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rank = np.arange(ei_s.shape[1]) - np.repeat(starts, cnt)
    half = np.repeat(cnt // 2, cnt)
    A = ei_s[:, rank < half]
    B = ei_s[:, (rank >= half) & (rank < 2 * half)]
    out["s_halfA"] = lat(torch.tensor(A, dtype=edge_index.dtype), "interaction")
    out["s_halfB"] = lat(torch.tensor(B, dtype=edge_index.dtype), "interaction")
    out["z_halfA"] = lat(torch.tensor(A, dtype=edge_index.dtype), "intrinsic")
    out["z_halfB"] = lat(torch.tensor(B, dtype=edge_index.dtype), "intrinsic")
    if not a.max_cells and not a.no_delaunay:
        e = np.load(f"{D}/delaunay50_edges.npz")
        m = e["row"] != e["col"]
        dl = (
            np.stack([e["row"][m], e["col"][m]])
            if center == 0
            else np.stack([e["col"][m], e["row"][m]])
        )
        out["s_delaunay"] = lat(torch.tensor(dl, dtype=edge_index.dtype), "interaction")
        out["z_delaunay"] = lat(torch.tensor(dl, dtype=edge_index.dtype), "intrinsic")
    out["cells"] = np.array(adata.obs_names)
    np.savez(f"{D}/{a.out}", **out)
    print("SIMVI done", flush=True)


def _simvi_targets_run(cfg, a_):
    """Write SIMVI latents as parquet and compute the split-half ceilings of the spatial latent."""
    S4 = cfg["step4"]
    HS = chash(cfg, "data", "graph", "niches", "step4")
    SEC = a_.section or S4["baseline_section"]
    H = S4["holdout"]
    G = H["grid"]
    R0 = cfg["paths"]["root"]
    L = np.load(os.path.join(R0, "data", a_.dir, a_.latents), allow_pickle=True)
    cells = L["cells"].astype(str)
    for k in ("s", "z"):
        pd.DataFrame(
            L[k], index=cells, columns=[f"{k}{i}" for i in range(L[k].shape[1])]
        ).to_parquet(os.path.join(R0, "data", a_.dir, f"simvi_{k}{a_.suffix}.parquet"))
    tab = pd.read_parquet(
        P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")
    )
    sub = tab[tab.section == SEC].reset_index(drop=True)
    n = len(sub)
    xy = sub[["x", "y"]].to_numpy()
    idx = (
        pd.Series(np.arange(len(cells)), index=cells)
        .reindex(sub.cell.values)
        .to_numpy()
    )
    tile_my = np.minimum(
        ((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1
    ) * G + np.minimum(
        ((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1
    )

    def holdout(rep):
        rng = np.random.default_rng(H["seed"] + rep)
        held = np.zeros(n, bool)
        for t in rng.permutation(G**2):
            if (tile_my == t).sum() == 0:
                continue
            held |= tile_my == t
            if held.mean() >= H["fraction"]:
                break
        return held

    def r2(Y, Yh):
        return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

    rows = []
    for kind in ("s", "z"):
        full, hA, hB = L[kind][idx], L[f"{kind}_halfA"][idx], L[f"{kind}_halfB"][idx]
        dl = L[f"{kind}_delaunay"][idx] if f"{kind}_delaunay" in L else None
        for regime in ("block", "random"):
            for rep in range(H["repeats"]):
                hb = holdout(rep)
                held = (
                    hb
                    if regime == "block"
                    else np.isin(
                        np.arange(n),
                        np.random.default_rng(500 + rep).choice(
                            n, int(hb.sum()), replace=False
                        ),
                    )
                )
                A, B = hA[held], hB[held]
                r_hh = float(
                    np.corrcoef((A - A.mean(0)).ravel(), (B - B.mean(0)).ravel())[0, 1]
                )
                rows.append(
                    dict(
                        latent=kind,
                        holdout=regime,
                        repeat=rep,
                        n=int(held.sum()),
                        splithalf_r2=(r2(B, A) + r2(A, B)) / 2,
                        splithalf_r=r_hh,
                        splithalf_spearman_brown=2 * r_hh / (1 + r_hh),
                        crossgraph_r2_delaunay_to_knn=(
                            r2(full[held], dl[held]) if dl is not None else np.nan
                        ),
                    )
                )
    D = pd.DataFrame(rows)
    D.to_csv(
        P(
            cfg,
            "results",
            (
                f"simvi_ceiling{a_.suffix}.csv"
                if SEC == S4["baseline_section"]
                else f"simvi_ceiling_{SEC}{a_.suffix}.csv"
            ),
        ),
        index=False,
    )
    print(D.groupby(["latent", "holdout"]).mean(numeric_only=True).round(3).to_string())


def _conformal_run(cfg, a):
    """Leave-one-patient-out split-conformal calibration and outlier scores of an MLP encoder."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import roc_auc_score
    import scanpy as sc

    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    PAT = {
        "SNU18": (["S6"], ["SNU18"]),
        "SNU21": (["SNU21"], ["SNU21", "SNU21accutase"]),
        "SNU25": (["S1", "S2", "S5", "S34"], ["SNU25"]),
        "SNU33": (["SNU33"], ["SNU33"]),
    }
    thin = (
        median_depth(cfg, ctx, "SNU33")
        if a.thin == "snu33"
        else (float(a.thin) if a.thin not in ("none", "scrna") else None)
    )
    print("thin target:", a.thin, thin, flush=True)
    D = {}
    SC = {}
    for pat, (secs, ids) in PAT.items():
        genes0 = list(
            sc.read_h5ad(
                P(cfg, "intermediate", "h5ad", f"{secs[0]}_{ctx['HD']}.h5ad"),
                backed="r",
            ).var_names
        )
        Xs, meta, shared = load_scrna(cfg, ids, genes0)
        td = float(np.median((Xs > 0).sum(1))) if a.thin == "scrna" else None
        thin_pat = (
            None
            if a.thin_test_only
            else (
                thin
                if (a.thin == "snu33" and pat != "SNU33")
                or a.thin not in ("none", "scrna", "snu33")
                else None
            )
        )
        parts = [
            load_xenium(cfg, ctx, s, thin_to=thin_pat, seed=7, thin_detect=td)
            for s in secs
        ]
        genes = parts[0]["genes"]
        gi = [genes.index(g) for g in shared]
        if a.genes in ("myeloid63", "excluded"):
            keepg = set(
                open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt"))
                .read()
                .split("\n")
            )
            cols = [
                j
                for j, g in enumerate(shared)
                if (g in keepg) == (a.genes == "myeloid63")
            ]
            gi = [gi[j] for j in cols]
            Xs = Xs[:, cols]
        SUBS = np.concatenate([p["sub"].subtype.map(norm_sub).values for p in parts])
        SCSUB = meta["celltype"].map(norm_sub).values
        D[pat] = dict(
            sub=SUBS,
            scsub=SCSUB,
            X=np.vstack([p["X"][:, gi] for p in parts]),
            comp=np.vstack([p["comp"] for p in parts]),
            xy=[p["xy"] for p in parts],
            sizes=[len(p["X"]) for p in parts],
        )
        SC[pat] = Xs
        if a.thin_test_only:
            partsT = [load_xenium(cfg, ctx, s, thin_to=thin, seed=7) for s in secs]
            D[pat]["Xt"] = np.vstack([p["X"][:, gi] for p in partsT])
            del partsT
        print(pat, "Xenium cells", len(D[pat]["X"]), "scRNA cells", len(Xs), flush=True)
    rows = []
    res_path = P(cfg, "results", f"conformal_{a.genes}{a.tag}.csv")

    def knn_score(ref, Q, k=15):
        return NearestNeighbors(n_neighbors=k).fit(ref).kneighbors(Q)[0].mean(1)

    for test in PAT:
        others = [p for p in PAT if p != test]
        for rep in range(a.repeats):
            rng = np.random.default_rng(1000 + rep)
            trX, trY, caX, caY = [], [], [], []
            for p in others:
                off = 0
                for sz, xy in zip(D[p]["sizes"], D[p]["xy"]):
                    held = holdout_block(xy, rep, H)
                    idx = np.arange(off, off + sz)
                    caX.append(D[p]["X"][idx[held]])
                    caY.append(D[p]["comp"][idx[held]])
                    trX.append(D[p]["X"][idx[~held]])
                    trY.append(D[p]["comp"][idx[~held]])
                    off += sz
            trX, trY, caX, caY = (
                np.vstack(trX),
                np.vstack(trY),
                np.vstack(caX),
                np.vstack(caY),
            )
            s1 = rng.choice(len(trX), min(40000, len(trX)), replace=False)
            s2 = rng.choice(len(caX), min(15000, len(caX)), replace=False)
            trX, trY, caX, caY = trX[s1], trY[s1], caX[s2], caY[s2]
            s3 = rng.choice(
                len(D[test]["X"]), min(8000, len(D[test]["X"])), replace=False
            )
            teX, teY = (
                D[test]["Xt" if a.thin_test_only else "X"][s3],
                D[test]["comp"][s3],
            )
            scX = SC[test]
            mu, sd = trX.mean(0), trX.std(0) + 1e-6
            z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
            ym, ys = trY.mean(0), trY.std(0) + 1e-6
            pca = PCA(30, random_state=0).fit(z(trX))
            for var in a.variants:
                t0 = time.time()
                net, ep = train_mlp(
                    z(trX),
                    ((trY - ym) / ys).astype(np.float32),
                    z(scX) if var != "none" else None,
                    var,
                    1.0,
                    40,
                    seed=rep,
                    threads=a.threads,
                )
                secs = time.time() - t0
                Pc, hc = predict(net, z(caX))
                Pt, ht = predict(net, z(teX))
                Ps, hs = predict(net, z(scX))
                Ps = Ps * ys + ym
                ag = agree(Ps, teY, D[test]["scsub"], D[test]["sub"][s3])
                ag = {("comp_" + k): v for k, v in ag.items()}
                _, htr = predict(net, z(trX))
                Pc, Pt = Pc * ys + ym, Pt * ys + ym
                r_c = np.linalg.norm(caY - Pc, axis=1)
                r_t = np.linalg.norm(teY - Pt, axis=1)
                n = len(r_c)
                q = np.quantile(r_c, min(1.0, np.ceil((n + 1) * (1 - a.alpha)) / n))
                ref = rng.choice(len(htr), min(20000, len(htr)), replace=False)
                Ptr_pca = pca.transform(z(trX))
                for space, (ref_, c_, t_, s_) in {
                    "hidden": (htr[ref], hc, ht, hs),
                    "pca": (
                        Ptr_pca[ref],
                        pca.transform(z(caX)),
                        pca.transform(z(teX)),
                        pca.transform(z(scX)),
                    ),
                }.items():
                    sc_c, sc_t, sc_s = (
                        knn_score(ref_, c_),
                        knn_score(ref_, t_),
                        knn_score(ref_, s_),
                    )
                    # scaled conformal: residual / (a + b * score), fitted on the calibration set
                    A_ = np.c_[np.ones(n), sc_c]
                    coef = np.linalg.lstsq(A_, r_c, rcond=None)[0]
                    sig = lambda s: np.maximum(coef[0] + coef[1] * s, 0.2 * r_c.mean())
                    qs = np.quantile(
                        r_c / sig(sc_c), min(1.0, np.ceil((n + 1) * (1 - a.alpha)) / n)
                    )
                    cov_s = float(np.mean(r_t / sig(sc_t) <= qs))
                    width_s = float(np.mean(qs * sig(sc_t)))
                    width_s_scrna = float(np.mean(qs * sig(sc_s)))
                    # novelty p-values against half of the calibration scores; the other half is the exchangeable sanity check
                    half = rng.permutation(n)
                    refc, chk = sc_c[half[: n // 2]], sc_c[half[n // 2 :]]
                    flag = lambda s: float(
                        np.mean(
                            (1 + (refc[None, :] >= s[:, None]).sum(1)) / (len(refc) + 1)
                            <= a.alpha
                        )
                    )
                    rows.append(
                        dict(
                            test_patient=test,
                            repeat=rep,
                            variant=var,
                            space=space,
                            r2_test=r2(teY, Pt),
                            r2_cal=r2(caY, Pc),
                            coverage_plain=float(np.mean(r_t <= q)),
                            radius_plain=float(q),
                            coverage_scaled=cov_s,
                            radius_scaled=width_s,
                            flagged_calibration_check=flag(chk),
                            flagged_xenium_test=flag(sc_t),
                            flagged_scrna_test=flag(sc_s),
                            auc_scrna_vs_xenium=float(
                                roc_auc_score(
                                    np.r_[np.zeros(len(sc_t)), np.ones(len(sc_s))],
                                    np.r_[sc_t, sc_s],
                                )
                            ),
                            width_scaled_scrna=width_s_scrna,
                            **ag,
                            median_score_cal=float(np.median(sc_c)),
                            median_score_xenium=float(np.median(sc_t)),
                            median_score_scrna=float(np.median(sc_s)),
                            seconds=secs,
                            n_train=len(trX),
                            n_cal=n,
                            n_test=len(teX),
                            n_scrna=len(scX),
                        )
                    )
                print(
                    f"test {test} rep {rep} {var:4s}: R2 {r2(teY, Pt):.3f} (cal {r2(caY, Pc):.3f}) coverage plain {np.mean(r_t <= q):.2f} | flagged scRNA (hidden) {rows[-2]['flagged_scrna_test']:.2f}, Xenium {rows[-2]['flagged_xenium_test']:.2f}  {secs:.0f}s",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(res_path, index=False)
    print("done")


def _heldout_run(cfg, a):
    """Train on one SNU25 section and predict the composition of the other SNU25 sections."""
    import scipy.sparse as sp
    import scanpy as sc
    import harmonypy as hm
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    ctx = setup(cfg)
    otlib.configure(cfg)
    S5 = cfg["step5"]
    HG = chash(cfg, "data", "graph")
    LV = cfg["niches"]["label_level"]
    tr_d = load_xenium(cfg, ctx, a.train)
    tests = {s: load_xenium(cfg, ctx, s) for s in a.test}
    genes = tr_d["genes"]
    types = ctx["types"][:-1]
    if a.genes == "myeloid63":
        keepg = set(
            open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt"))
            .read()
            .split("\n")
        )
        cols = [j for j, g in enumerate(genes) if g in keepg]
        tr_d["X"] = tr_d["X"][:, cols]
        for t_ in tests.values():
            t_["X"] = t_["X"][:, cols]
        print("input genes:", len(cols), flush=True)

    def ceiling_sb(section, cell_ids, nperm=10):
        """Spearman-Brown reliability of the Delaunay-50 composition for the given cells (labeled neighbors split at random into halves)."""
        full = sc.read_h5ad(
            P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad"), backed="r"
        )
        obs = full.obs
        pos = obs.index.get_indexer(cell_ids)
        tix = {t: i for i, t in enumerate(types)}
        lab = obs[LV].astype(str).map(lambda t: tix.get(t, -1)).values
        A = sp.load_npz(
            P(cfg, "intermediate", "graphs", f"{section}_delaunay_50_{HG}.npz")
        ).tocsr()
        rng = np.random.default_rng(0)
        rs = []
        lists = [lab[A.indices[A.indptr[i] : A.indptr[i + 1]]] for i in pos]
        lists = [t[t >= 0] for t in lists]
        for _ in range(nperm):
            HA = np.zeros((len(lists), len(types)))
            HB = np.zeros_like(HA)
            ok = np.zeros(len(lists), bool)
            for i, t in enumerate(lists):
                m = len(t)
                if m < 2:
                    continue
                p = rng.permutation(m)
                h = m // 2
                np.add.at(HA[i], t[p[:h]], 1.0 / h)
                np.add.at(HB[i], t[p[h : 2 * h]], 1.0 / h)
                ok[i] = True
            Aa, Bb = HA[ok], HB[ok]
            rs.append(
                float(
                    np.corrcoef((Aa - Aa.mean(0)).ravel(), (Bb - Bb.mean(0)).ravel())[
                        0, 1
                    ]
                )
            )
        r = float(np.mean(rs))
        return 2 * r / (1 + r)

    res = []
    res_path = P(cfg, "results", f"heldout_sections_{a.train}_{a.genes}.csv")
    for rep in range(a.repeats):
        rng = np.random.default_rng(rep)
        Xtr = tr_d["X"]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
        pca = PCA(ctx["S4"]["n_pcs"], random_state=0).fit(z(Xtr))
        Ptr = pca.transform(z(Xtr))
        comp_tr = tr_d["comp"]
        Ym, Ys = comp_tr.mean(0), comp_tr.std(0) + 1e-6
        t0 = time.time()
        net, _ = train_mlp(
            z(Xtr),
            ((comp_tr - Ym) / Ys).astype(np.float32),
            None,
            "none",
            0,
            40,
            seed=rep,
            threads=a.threads,
        )
        t_mlp = time.time() - t0
        lm = np.sort(
            rng.choice(len(Xtr), min(S5["landmarks"], len(Xtr)), replace=False)
        )
        for tsec, td in tests.items():
            te = np.sort(
                rng.choice(len(td["X"]), min(a.n_test, len(td["X"])), replace=False)
            )
            Xte = td["X"][te]
            Y = td["comp"][te]
            ceil = ceiling_sb(tsec, td["sub"].cell.values[te])
            Pte = pca.transform(z(Xte))
            allP = np.vstack([Ptr, Pte])
            ho = hm.run_harmony(
                allP,
                pd.DataFrame({"batch": ["train"] * len(Ptr) + ["test"] * len(Pte)}),
                "batch",
                max_iter_harmony=10,
                verbose=False,
            )
            E = np.asarray(ho.Z_corr)
            E = E.T if E.shape[0] == allP.shape[1] else E
            Etr, Ete = E[: len(Ptr)], E[len(Ptr) :]
            out = {}
            t0 = time.time()
            nb = NearestNeighbors(n_neighbors=15).fit(Etr).kneighbors(Ete)[1]
            out["kNN regression (Harmony space)"] = (
                comp_tr[nb].mean(1),
                time.time() - t0,
            )
            mean_by = (
                pd.DataFrame(comp_tr)
                .groupby(tr_d["sub"].subtype.astype(str).str.strip().values)
                .mean()
            )
            sub_te = td["sub"].subtype.astype(str).str.strip().values[te]
            out["cell-type-only"] = (
                mean_by.reindex(sub_te).fillna(pd.DataFrame(comp_tr).mean()).values,
                0.0,
            )
            t0 = time.time()
            Pm, _ = predict(net, z(Xte))
            out["MLP encoder"] = (Pm * Ys + Ym, t_mlp + time.time() - t0)
            t0 = time.time()
            T = otlib.map_cells(
                Ete, Etr[lm], tr_d["xy"][lm], tr_d["niche4"][lm], 0.1, 0.1, 0.1, "hier"
            )
            out["OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)"] = (
                T @ comp_tr[lm],
                time.time() - t0,
            )
            for m, (Yh, secs) in out.items():
                res.append(
                    dict(
                        train=a.train,
                        test=tsec,
                        repeat=rep,
                        method=m,
                        r2=r2(Y, Yh),
                        ceiling_sb=ceil,
                        fraction=r2(Y, Yh) / ceil,
                        seconds=secs,
                        n_test=len(te),
                    )
                )
            print(
                f"rep {rep} test {tsec}: ceiling {ceil:.3f} | "
                + " | ".join(
                    f"{m.split(' (')[0]} {r2(Y, Yh):.3f}" for m, (Yh, _) in out.items()
                ),
                flush=True,
            )
            pd.DataFrame(res).to_csv(res_path, index=False)
    print("done")


def _mlp_run(cfg, a):
    """MLP encoder of the SIMVI shift and composition, with and without a domain term, over holdouts."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score

    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    SEC = a.section or ctx["S4"]["baseline_section"]
    d = load_xenium(cfg, ctx, SEC)
    n = len(d["sub"])
    S = pd.read_parquet(a.simvi).reindex(d["sub"].cell.values).to_numpy(np.float32)
    Xs_raw, meta, shared = load_scrna(cfg, a.scrna_ids, d["genes"])
    gi = [d["genes"].index(g) for g in shared]
    if a.genes in (
        "myeloid63",
        "excluded",
    ):  # excluded = shared genes SIMVI never saw (circularity control)
        keepg = set(
            open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt"))
            .read()
            .split("\n")
        )
        cols = [
            j for j, g in enumerate(shared) if (g in keepg) == (a.genes == "myeloid63")
        ]
        gi = [gi[j] for j in cols]
        Xs_raw = Xs_raw[:, cols]
    X = d["X"][:, gi]
    print(
        f"{SEC}: {n} cells, scRNA {len(Xs_raw)} cells, {len(gi)} shared genes, target dims s={S.shape[1]} comp={d['comp'].shape[1]}",
        flush=True,
    )
    res_path = P(cfg, "results", f"mlp_encoder_{a.tag}_{a.genes}{a.out_suffix}.csv")
    rows = []
    done = set()
    if os.path.exists(res_path):
        done = set(
            map(
                tuple,
                pd.read_csv(res_path)[["regime", "repeat", "variant"]]
                .drop_duplicates()
                .values,
            )
        )
    for regime in a.regimes:
        for rep in a.repeats:
            held = (
                holdout_block(d["xy"], rep, H)
                if regime == "block"
                else holdout_random(d["xy"], rep, H)
            )
            tr = np.where(~held)[0]
            te = np.where(held)[0]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
            Xtr, Xte, Xsc = z(X[tr]), z(X[te]), z(Xs_raw)
            Y = np.hstack([S, d["comp"]])
            ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6
            Ytr = ((Y[tr] - ym) / ys).astype(np.float32)
            if "knn" in a.variants and (regime, rep, "knn") not in done:
                from sklearn.decomposition import PCA
                from sklearn.neighbors import NearestNeighbors

                t0 = time.time()
                pca = PCA(30, random_state=0).fit(Xtr)
                nb = (
                    NearestNeighbors(n_neighbors=15)
                    .fit(pca.transform(Xtr))
                    .kneighbors(pca.transform(Xte))[1]
                )
                Pk = Y[tr][nb].mean(1)
                for k_, v_ in [
                    ("r2_simvi_s", r2(S[te], Pk[:, : S.shape[1]])),
                    ("r2_composition", r2(d["comp"][te], Pk[:, S.shape[1] :])),
                    ("seconds", time.time() - t0),
                ]:
                    rows.append(
                        dict(
                            regime=regime,
                            repeat=rep,
                            variant="knn",
                            metric=k_,
                            value=v_,
                        )
                    )
                print(
                    f"  {regime} rep {rep} knn  : R2 s={r2(S[te], Pk[:, :S.shape[1]]):.3f} comp={r2(d['comp'][te], Pk[:, S.shape[1]:]):.3f}",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(
                    res_path, mode="a", header=not os.path.exists(res_path), index=False
                )
                rows = []
            for var in [v for v in a.variants if v != "knn"]:
                if (regime, rep, var) in done:
                    continue
                t0 = time.time()
                lam = a.lam_mmd if var == "mmd" else a.lam_dann
                net, ep = train_mlp(
                    Xtr,
                    Ytr,
                    Xsc if var != "none" else None,
                    var,
                    lam,
                    a.epochs,
                    seed=rep,
                    threads=a.threads,
                )
                secs = time.time() - t0
                P_, h_te = predict(net, Xte)
                Pm = P_ * ys + ym
                r2_s = r2(S[te], Pm[:, : S.shape[1]])
                r2_c = r2(d["comp"][te], Pm[:, S.shape[1] :])
                _, h_sc = predict(net, Xsc)
                m = min(len(h_sc), 1500)
                rng = np.random.default_rng(rep)
                hx = h_te[rng.choice(len(h_te), m, replace=False)]
                hs = h_sc[rng.choice(len(h_sc), m, replace=False)]
                Zd = np.vstack([hx, hs])
                yd = np.r_[np.zeros(m), np.ones(m)]
                auc = roc_auc_score(
                    yd,
                    cross_val_predict(
                        LogisticRegression(max_iter=500),
                        (Zd - Zd.mean(0)) / (Zd.std(0) + 1e-6),
                        yd,
                        cv=StratifiedKFold(5, shuffle=True, random_state=0),
                        method="predict_proba",
                    )[:, 1],
                )
                for k_, v_ in [
                    ("r2_simvi_s", r2_s),
                    ("r2_composition", r2_c),
                    ("domain_auc_hidden", auc),
                    ("seconds", secs),
                    ("epochs", ep),
                ]:
                    rows.append(
                        dict(
                            regime=regime, repeat=rep, variant=var, metric=k_, value=v_
                        )
                    )
                print(
                    f"  {regime} rep {rep} {var:5s}: R2 s={r2_s:.3f} comp={r2_c:.3f}  domain AUC (hidden)={auc:.3f}  {secs:.0f}s, {ep} epochs",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(
                    res_path, mode="a", header=not os.path.exists(res_path), index=False
                )
                rows = []
    print("done")


def _placebo_run(cfg, a):
    """Retrain the encoder on permuted targets as a placebo on SNU21."""
    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    SEC = ctx["S4"]["baseline_section"]
    d = load_xenium(cfg, ctx, SEC)
    n = len(d["sub"])
    S = (
        pd.read_parquet(
            os.path.join(cfg["paths"]["root"], "data", "simvi", "simvi_s_e100.parquet")
        )
        .reindex(d["sub"].cell.values)
        .to_numpy(np.float32)
    )
    C = d["comp"]
    ns = S.shape[1]
    _, _, shared = load_scrna(cfg, ["SNU21", "SNU21accutase"], d["genes"])
    gi = [d["genes"].index(g) for g in shared]
    X = d["X"][:, gi]
    sc = pd.read_csv(P(cfg, "results", "simvi_ceiling_e100.csv"))
    sc = sc[sc.latent == "s"].groupby("holdout").splithalf_spearman_brown.mean()
    nc = pd.read_csv(sorted(glob.glob(P(cfg, "results", "noise_ceiling.csv")))[0])
    nc = nc.groupby("holdout").splithalf_spearman_brown.mean()
    print(
        f"{SEC}: {n} cells, {len(gi)} genes; ceilings shift {sc.to_dict()} composition {nc.to_dict()}",
        flush=True,
    )
    out = P(cfg, "results", "placebo_snu21.csv")
    rows = []
    for target in ["shift", "composition"]:
        for regime in ["block", "random"]:
            for rep in a.repeats:
                held = (
                    holdout_block(d["xy"], rep, H)
                    if regime == "block"
                    else holdout_random(d["xy"], rep, H)
                )
                tr = np.where(~held)[0]
                te = np.where(held)[0]
                perm = np.random.default_rng(1000 + rep).permutation(n)
                Sp, Cp = (S[perm], C) if target == "shift" else (S, C[perm])
                Y = np.hstack([Sp, Cp])
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
                Xtr, Xte = z(X[tr]), z(X[te])
                ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6
                Ytr = ((Y[tr] - ym) / ys).astype(np.float32)
                t0 = time.time()
                net, ep = train_mlp(
                    Xtr, Ytr, None, "none", 1.0, a.epochs, seed=rep, threads=a.threads
                )
                secs = time.time() - t0
                P_, _ = predict(net, Xte)
                Pm = P_ * ys + ym
                if target == "shift":
                    r_true, r_perm, ceil = (
                        r2(S[te], Pm[:, :ns]),
                        r2(Sp[te], Pm[:, :ns]),
                        sc[regime],
                    )
                else:
                    r_true, r_perm, ceil = (
                        r2(C[te], Pm[:, ns:]),
                        r2(Cp[te], Pm[:, ns:]),
                        nc[regime],
                    )
                rows.append(
                    dict(
                        target=target,
                        regime=regime,
                        repeat=rep,
                        r2_true=r_true,
                        r2_permuted=r_perm,
                        ceiling=ceil,
                        fraction_true=r_true / ceil,
                        fraction_permuted=r_perm / ceil,
                        epochs=ep,
                        seconds=secs,
                        n_train=len(tr),
                        n_test=len(te),
                    )
                )
                print(
                    f"{target:11s} {regime:6s} rep {rep}: R2 true {r_true:+.3f} permuted {r_perm:+.3f}  fraction {r_true / ceil:+.3f}  {secs:.0f}s, {ep} epochs",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(out, index=False)
    print("PLACEBO done")


def _export_snu21_run(cfg, a):
    """Write the SNU21 arrays, ceilings and baselines read by the notebooks."""
    import scanpy as sc
    from scipy.spatial import Delaunay

    os.makedirs(a.out, exist_ok=True)
    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    SEC = ctx["S4"]["baseline_section"]
    R = os.path.join(cfg["paths"]["root"], cfg["paths"]["results"])
    d = load_xenium(cfg, ctx, SEC)
    sub = d["sub"]
    n = len(sub)
    xy = d["xy"]
    S = (
        pd.read_parquet(
            os.path.join(cfg["paths"]["root"], "data", "simvi", "simvi_s_e100.parquet")
        )
        .reindex(sub.cell.values)
        .to_numpy(np.float32)
    )
    C = d["comp"].astype(np.float32)
    Xs, meta, shared = load_scrna(cfg, ["SNU21", "SNU21accutase"], d["genes"])
    gi = [d["genes"].index(g) for g in shared]
    X = d["X"][:, gi].astype(np.float32)
    assert not np.isnan(S).any(), "SIMVI shift missing for some cells"
    np.save(f"{a.out}/xenium_expr.npy", X)
    np.save(f"{a.out}/xenium_shift.npy", S)
    np.save(f"{a.out}/xenium_composition.npy", C)
    open(f"{a.out}/genes.txt", "w").write("\n".join(shared))
    types = [t for t in ctx["types"] if t != "unlabeled"]
    json.dump(
        dict(
            columns=types,
            note="neighbor-type composition over Delaunay-50 neighbors; unlabeled neighbors are excluded and each row sums to 1 (mode %s); columns are in this order"
            % ctx["MODE"],
        ),
        open(f"{a.out}/composition_columns.json", "w"),
        indent=1,
    )
    assert C.shape[1] == len(types), (C.shape, len(types))
    # meta
    M = pd.DataFrame(
        dict(
            cell_id=sub.cell.values,
            x=xy[:, 0],
            y=xy[:, 1],
            subtype=sub.subtype.values,
            block_id=tile_ids(xy, H["grid"]),
        )
    )
    for rep in range(5):
        M[f"block_holdout_rep{rep}"] = holdout_block(xy, rep, H).astype(int)
    for rep in range(5):
        M[f"random_holdout_rep{rep}"] = holdout_random(xy, rep, H).astype(int)
    M.to_csv(f"{a.out}/xenium_meta.csv", index=False)
    # scRNA
    np.save(f"{a.out}/scrna_expr.npy", Xs.astype(np.float32))
    SM = pd.DataFrame(
        dict(
            cell_id=meta.index.values,
            subtype=meta["celltype"].values,
            major_celltype=meta["Major.celltype"].values,
            sample=meta["ID1"].values,
        )
    )
    SM.to_csv(f"{a.out}/scrna_meta.csv", index=False)
    # Delaunay-50 edges among the myeloid cells, rebuilt from the annotated cells of the section
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{ctx['HD']}.h5ad"))
    pos = ad.obsm["spatial"].astype(np.float64)
    names = np.array(ad.obs_names)
    tri = Delaunay(pos)
    E = set()
    for s_ in tri.simplices:
        for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])):
            E.add((min(u, v), max(u, v)))
    E = np.array(sorted(E))
    L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1)
    E = E[L <= 50.0]
    idx = pd.Series(np.arange(n), index=sub.cell.values)
    a_ = pd.Series(names).map(idx).values
    ok = ~np.isnan(a_[E[:, 0]]) & ~np.isnan(a_[E[:, 1]])
    Em = np.stack([a_[E[ok, 0]], a_[E[ok, 1]]], 1).astype(np.int64)
    np.save(f"{a.out}/xenium_delaunay_edges.npy", Em)
    print(
        "cells",
        n,
        "genes",
        len(shared),
        "scRNA cells",
        len(Xs),
        "all-cell edges",
        len(E),
        "myeloid-myeloid edges",
        len(Em),
        flush=True,
    )
    # check: recompute composition from our edges and compare with the stored one
    maj = pd.Series(ad.obs["major"].astype(str).values)
    tcol = {t: i for i, t in enumerate(types)}
    cnt = np.zeros((len(names), len(types)))
    for u, v in E:
        for p, q in ((u, v), (v, u)):
            t = maj.iloc[q]
            if t in tcol:
                cnt[p, tcol[t]] += 1
    rowsum = cnt.sum(1, keepdims=True)
    comp2 = np.where(rowsum > 0, cnt / np.maximum(rowsum, 1), 0)[~np.isnan(a_)]
    order = a_[~np.isnan(a_)].astype(int)
    comp_mine = np.zeros_like(C)
    comp_mine[order] = comp2
    diff = np.abs(comp_mine - C)
    print(
        "composition check: mean abs diff %.4f, share of cells with max abs diff < 0.01: %.3f"
        % (diff.mean(), (diff.max(1) < 0.01).mean()),
        flush=True,
    )
    json.dump(
        dict(
            mean_abs_diff=float(diff.mean()),
            share_cells_within_0_01=float((diff.max(1) < 0.01).mean()),
        ),
        open(f"{a.out}/edges_composition_check.json", "w"),
        indent=1,
    )
    # ceilings
    nc = pd.read_csv(sorted(glob.glob(os.path.join(R, "noise_ceiling.csv")))[0])
    sc_ = pd.read_csv(os.path.join(R, "simvi_ceiling_e100.csv"))
    sc_ = sc_[sc_.latent == "s"]
    ceil = {
        "definition": "split-half reliability with Spearman-Brown correction (splithalf_spearman_brown), mean and s.d. over the five repeats of each holdout regime",
        "source": ["results/noise_ceiling.csv", "results/simvi_ceiling_e100.csv"],
    }
    for tg, df in (("composition", nc), ("shift", sc_)):
        ceil[tg] = {
            rg: dict(
                mean=float(g.splithalf_spearman_brown.mean()),
                sd=float(g.splithalf_spearman_brown.std()),
                n_repeats=int(len(g)),
            )
            for rg, g in df.groupby("holdout")
        }
    json.dump(ceil, open(f"{a.out}/ceiling.json", "w"), indent=1)
    # baselines: encoder and kNN from results/mlp_encoder_e100_all.csv, cell-type-only computed here (mean of the training cells of each subtype; no model is trained)
    m7 = pd.read_csv(os.path.join(R, "mlp_encoder_e100_all.csv"))
    lab = sub.subtype.map(norm_sub).values
    B = {
        "r2": "pooled over target dimensions, 1 - SSE/SST on held-out cells (r2)",
        "fraction": "r2 divided by the mean ceiling of the same regime and target",
        "encoder": "MLP encoder, no domain term, 347 genes, mlp_encoder_e100_all.csv variant none",
        "knn": "kNN regression in PCA-30 space, k = 15, mlp_encoder_e100_all.csv variant knn",
        "cell_type_only": "mean target of the training cells of the same authors' subtype (global mean for an unseen subtype), computed by 32_export_notebook_data.py on the same holdouts",
        "regimes": {},
    }
    for rg in ("block", "random"):
        out = {}
        for name in ("encoder", "knn", "cell_type_only"):
            out[name] = {}
        for rep in range(5):
            held = (
                holdout_block(xy, rep, H)
                if rg == "block"
                else holdout_random(xy, rep, H)
            )
            tr, te = np.where(~held)[0], np.where(held)[0]
            Pc = {}
            for tg, Y in (("shift", S), ("composition", C)):
                mu = {l: Y[tr][lab[tr] == l].mean(0) for l in set(lab[tr])}
                g = Y[tr].mean(0)
                Pc[tg] = np.stack([mu.get(l, g) for l in lab[te]])
                out["cell_type_only"].setdefault(f"r2_{tg}", []).append(
                    r2(Y[te], Pc[tg])
                )
            for var, nm in (("none", "encoder"), ("knn", "knn")):
                q = (
                    m7[(m7.regime == rg) & (m7.repeat == rep) & (m7.variant == var)]
                    .set_index("metric")
                    .value
                )
                out[nm].setdefault("r2_shift", []).append(float(q["r2_simvi_s"]))
                out[nm].setdefault("r2_composition", []).append(
                    float(q["r2_composition"])
                )
        for nm in out:
            for tg in ("shift", "composition"):
                v = np.array(out[nm][f"r2_{tg}"])
                c = ceil[tg][rg]["mean"]
                out[nm][f"fraction_{tg}"] = list(map(float, v / c))
                out[nm][f"r2_{tg}"] = list(map(float, v))
                out[nm][f"summary_{tg}"] = dict(
                    r2_mean=float(v.mean()),
                    r2_sd=float(v.std(ddof=1)),
                    fraction_mean=float((v / c).mean()),
                    fraction_sd=float((v / c).std(ddof=1)),
                )
        out["ceiling"] = {tg: ceil[tg][rg]["mean"] for tg in ("shift", "composition")}
        B["regimes"][rg] = out
    json.dump(B, open(f"{a.out}/baselines.json", "w"), indent=1)
    print("EXPORT done", flush=True)


def _export_patients_run(cfg, a):
    """Write per-patient expression, composition, neighbor-count and ceiling files."""
    import scanpy as sc
    from scipy.spatial import Delaunay

    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    R = os.path.join(cfg["paths"]["root"], cfg["paths"]["results"])
    PAT = {
        "SNU18": ("S6", ["SNU18"], "noise_ceiling_S6.csv"),
        "SNU21": ("SNU21", ["SNU21", "SNU21accutase"], "noise_ceiling.csv"),
        "SNU25": ("S34", ["SNU25"], "noise_ceiling_S34.csv"),
        "SNU33": ("SNU33", ["SNU33"], "noise_ceiling_SNU33.csv"),
    }
    types = [t for t in ctx["types"] if t != "unlabeled"]
    genes_ref = None
    for pat, (sec, ids, ncf) in PAT.items():
        out = os.path.join(a.out, pat)
        os.makedirs(out, exist_ok=True)
        d = load_xenium(cfg, ctx, sec)
        sub = d["sub"]
        n = len(sub)
        xy = d["xy"]
        Xs, meta, shared = load_scrna(cfg, ids, d["genes"])
        gi = [d["genes"].index(g) for g in shared]
        if genes_ref is None:
            genes_ref = shared
        assert shared == genes_ref, "gene order differs between patients"
        np.save(f"{out}/xenium_expr.npy", d["X"][:, gi].astype(np.float32))
        np.save(f"{out}/xenium_composition.npy", d["comp"].astype(np.float32))
        open(f"{out}/genes.txt", "w").write("\n".join(shared))
        M = pd.DataFrame(
            dict(
                cell_id=sub.cell.values,
                x=xy[:, 0],
                y=xy[:, 1],
                subtype=sub.subtype.values,
                block_id=tile_ids(xy, H["grid"]),
            )
        )
        for rep in range(5):
            M[f"block_holdout_rep{rep}"] = holdout_block(xy, rep, H).astype(int)
        M.to_csv(f"{out}/xenium_meta.csv", index=False)
        # neighbor counts from the all-cell Delaunay-50 graph of the section
        ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad"))
        pos = ad.obsm["spatial"].astype(np.float64)
        names = np.array(ad.obs_names)
        tri = Delaunay(pos)
        E = set()
        for s_ in tri.simplices:
            for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])):
                E.add((min(u, v), max(u, v)))
        E = np.array(sorted(E))
        L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1)
        E = E[L <= 50.0]
        major = pd.Series(ad.obs["major"].astype(str).values)
        tcode = np.array([types.index(t) if t in types else -1 for t in major])
        cnt = np.zeros((len(names), len(types)), np.int16)
        for u, v in E:
            if tcode[v] >= 0:
                cnt[u, tcode[v]] += 1
            if tcode[u] >= 0:
                cnt[v, tcode[u]] += 1
        row = pd.Series(np.arange(len(names)), index=names)[sub.cell.values].values
        counts = cnt[row]
        tot = counts.sum(1, keepdims=True)
        chk = np.abs(
            np.where(tot > 0, counts / np.maximum(tot, 1), 0) - d["comp"]
        ).max()
        np.save(f"{out}/xenium_neighbor_counts.npy", counts)
        print(
            pat,
            sec,
            "cells",
            n,
            "genes",
            len(shared),
            "scRNA",
            len(Xs),
            "counts vs composition max abs diff %.2e" % chk,
            "mean labeled neighbors %.2f" % tot.mean(),
            flush=True,
        )
        np.save(f"{out}/scrna_expr.npy", Xs.astype(np.float32))
        pd.DataFrame(
            dict(
                cell_id=meta.index.values,
                subtype=meta["celltype"].values,
                major_celltype=meta["Major.celltype"].values,
                sample=meta["ID1"].values,
            )
        ).to_csv(f"{out}/scrna_meta.csv", index=False)
        nc = pd.read_csv(os.path.join(R, ncf))
        cj = {
            rg: dict(
                mean=float(g.splithalf_spearman_brown.mean()),
                sd=float(g.splithalf_spearman_brown.std()),
                n_repeats=int(len(g)),
            )
            for rg, g in nc.groupby("holdout")
        }
        json.dump(
            dict(
                section=sec,
                composition=cj,
                definition="split-half Spearman-Brown, mean and s.d. over repeats",
            ),
            open(f"{out}/ceiling.json", "w"),
            indent=1,
        )
    print("EXPORT done")


def _type_frequencies(cfg):
    """Count cell-type frequencies per patient in Xenium and scRNA."""
    import scanpy as sc

    ctx = setup(cfg)
    R = cfg["paths"]["root"]
    types = [t for t in ctx["types"] if t != "unlabeled"]
    SEC = {"SNU18": "S6", "SNU21": "SNU21", "SNU25": "S34", "SNU33": "SNU33"}
    out = {"types": types, "xenium": {}, "scrna": {}, "scrna_labels_seen": {}}
    for p, sec in SEC.items():
        ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad"))
        maj = ad.obs["major"].astype(str)
        cnt = maj.value_counts()
        out["xenium"][p] = {t: float(cnt.get(t, 0)) for t in types}
        out["xenium"][p + "_n_labeled"] = float(sum(cnt.get(t, 0) for t in types))
        print(
            p,
            "Xenium labeled",
            int(out["xenium"][p + "_n_labeled"]),
            dict(cnt.head(14)),
        )
    meta = pd.read_csv(
        os.path.join(R, "data", "ucsc_scrna", "meta.tsv"),
        sep="\t",
        low_memory=False,
        index_col=0,
    )
    print("Major.celltype values:", meta["Major.celltype"].value_counts().to_dict())
    ID = {
        "SNU18": ["SNU18"],
        "SNU21": ["SNU21", "SNU21accutase"],
        "SNU25": ["SNU25"],
        "SNU33": ["SNU33"],
    }
    for p, ids in ID.items():
        m = meta[meta.ID1.isin(ids)]
        out["scrna_labels_seen"][p] = m["Major.celltype"].value_counts().to_dict()
    json.dump(out, open(P(cfg, "results", "type_frequencies_raw.json"), "w"), indent=1)
    print("done")


def _export_envi_run(cfg, a):
    """Export all annotated SNU21 cells with raw counts as input of the ENVI baseline."""
    import scanpy as sc
    import scipy.sparse as sp

    os.makedirs(a.out, exist_ok=True)
    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    G = H["grid"]
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"SNU21_{ctx['HD']}.h5ad"))
    names = np.array(ad.obs_names)
    n = len(names)
    genes = open(os.path.join(a.patients, "SNU18", "genes.txt")).read().split("\n")
    gi = [list(ad.var_names).index(g) for g in genes]
    X = ad.layers["counts"] if "counts" in ad.layers else ad.X
    X = sp.csr_matrix(X)[:, gi]
    print(
        "cells", n, "genes", len(genes), "nnz", X.nnz, "max count", X.max(), flush=True
    )
    xy = ad.obsm["spatial"].astype(np.float64)
    major = (
        ad.obs["major"]
        .astype(str)
        .replace({"nan": "unlabeled", "": "unlabeled"})
        .values
    )
    meta = pd.read_csv(os.path.join(a.patients, "SNU21", "xenium_meta.csv"))
    mrow = pd.Series(np.arange(n), index=names)[meta.cell_id.values].values
    myel_xy = xy[mrow]
    lo, ptp = myel_xy.min(0), np.ptp(myel_xy, axis=0)

    def tiles(p):
        return np.clip(
            np.floor((p[:, 0] - lo[0]) / ptp[0] * G).astype(int), 0, G - 1
        ) * G + np.clip(np.floor((p[:, 1] - lo[1]) / ptp[1] * G).astype(int), 0, G - 1)

    t_all = tiles(xy)
    t_my = tile_ids(myel_xy, G)
    assert (t_my == t_all[mrow]).all(), "tile definitions differ"
    held = {}
    for rep in range(5):
        h = holdout_block(myel_xy, rep, H)
        assert (
            h == (meta["block_holdout_rep%d" % rep].values == 1)
        ).all(), "holdout differs from xenium_meta"
        held[rep] = sorted(set(t_my[h].tolist()))
        print(
            "rep",
            rep,
            "held tiles",
            held[rep],
            "| fraction of ALL cells in held tiles %.3f"
            % np.isin(t_all, held[rep]).mean(),
            flush=True,
        )
    sp.save_npz(os.path.join(a.out, "envi_counts.npz"), X.tocsr())
    obs = pd.DataFrame(
        dict(
            cell_id=names,
            x=xy[:, 0],
            y=xy[:, 1],
            major=major,
            tile=t_all,
            is_myeloid=0,
            myeloid_row=-1,
        )
    )
    obs.loc[mrow, "is_myeloid"] = 1
    obs.loc[mrow, "myeloid_row"] = np.arange(len(mrow))
    obs.to_csv(os.path.join(a.out, "envi_obs.csv"), index=False)
    json.dump(
        {str(k): v for k, v in held.items()},
        open(os.path.join(a.out, "envi_heldout_tiles.json"), "w"),
    )
    print("labels:", obs.major.value_counts().to_dict())
    print("EXPORT done")


def _export_context_inputs_run(cfg, a):
    """Write all-cell counts, Delaunay edges and regional composition per patient."""
    import scanpy as sc
    import scipy.sparse as sp
    from scipy.spatial import Delaunay, cKDTree

    ctx = setup(cfg)
    H = ctx["S4"]["holdout"]
    G = H["grid"]
    types = [t for t in ctx["types"] if t != "unlabeled"]
    genes = open(os.path.join(a.patients, "SNU18", "genes.txt")).read().split("\n")
    for pat, sec in {
        "SNU18": "S6",
        "SNU21": "SNU21",
        "SNU25": "S34",
        "SNU33": "SNU33",
    }.items():
        d = os.path.join(a.patients, pat)
        out = os.path.join(d, "step10")
        os.makedirs(out, exist_ok=True)
        ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad"))
        pos = ad.obsm["spatial"].astype(np.float64)
        names = np.array(ad.obs_names)
        n = len(names)
        X = sp.csr_matrix(ad.layers["counts"] if "counts" in ad.layers else ad.X)
        tot = np.asarray(X.sum(1)).ravel().astype(np.float32)
        gi = [list(ad.var_names).index(g) for g in genes]
        X347 = X[:, gi].tocsr()
        major = (
            ad.obs["major"]
            .astype(str)
            .replace({"nan": "unlabeled", "": "unlabeled"})
            .values
        )
        tcode = np.array([types.index(t) if t in types else -1 for t in major])
        meta = pd.read_csv(os.path.join(d, "xenium_meta.csv"))
        mrow = pd.Series(np.arange(n), index=names)[meta.cell_id.values].values
        my_xy = pos[mrow]
        # expression check on the myeloid cells
        Xm = X347[mrow].toarray().astype(np.float64)
        xl = np.log1p(Xm / tot[mrow, None] * 1e4).astype(np.float32)
        ref = np.load(os.path.join(d, "xenium_expr.npy"))
        print(
            pat,
            "cells",
            n,
            "myeloid",
            len(mrow),
            "| normalized expression max abs diff vs xenium_expr.npy: %.2e"
            % np.abs(xl - ref).max(),
            flush=True,
        )
        # Delaunay-50 edges of all cells
        tri = Delaunay(pos)
        E = set()
        for s_ in tri.simplices:
            for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])):
                E.add((min(u, v), max(u, v)))
        E = np.array(sorted(E))
        L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1)
        E = E[L <= 50.0].astype(np.int32)
        cnt = np.zeros((n, len(types)), np.int32)
        for u, v in E:
            if tcode[v] >= 0:
                cnt[u, tcode[v]] += 1
            if tcode[u] >= 0:
                cnt[v, tcode[u]] += 1
        refc = np.load(os.path.join(d, "xenium_neighbor_counts.npy"))
        print(
            pat,
            "Delaunay-50 counts from all_edges equal xenium_neighbor_counts.npy:",
            bool((cnt[mrow] == refc).all()),
            "| edges",
            len(E),
            flush=True,
        )
        # regional composition within 100 um, cell excluded
        tree = cKDTree(pos)
        nb = tree.query_ball_point(my_xy, r=100.0, workers=-1)
        reg = np.zeros((len(mrow), len(types)), np.int16)
        for i, (lst, me) in enumerate(zip(nb, mrow)):
            t = tcode[np.array([j for j in lst if j != me], dtype=np.int64)]
            t = t[t >= 0]
            reg[i] = np.bincount(t, minlength=len(types))
        print(
            pat,
            "regional-100 labeled neighbors per myeloid cell: mean %.1f, min %d, cells with none: %d"
            % (reg.sum(1).mean(), reg.sum(1).min(), int((reg.sum(1) == 0).sum())),
            flush=True,
        )
        # tiles (grid of the myeloid cells) and held-out tiles
        lo, ptp = my_xy.min(0), np.ptp(my_xy, axis=0)
        tile = np.clip(
            np.floor((pos[:, 0] - lo[0]) / ptp[0] * G).astype(int), 0, G - 1
        ) * G + np.clip(
            np.floor((pos[:, 1] - lo[1]) / ptp[1] * G).astype(int), 0, G - 1
        )
        assert (tile[mrow] == tile_ids(my_xy, G)).all()
        held = {}
        for rep in range(5):
            h = holdout_block(my_xy, rep, H)
            assert (
                h == (meta["block_holdout_rep%d" % rep].values == 1)
            ).all(), "holdout differs"
            held[str(rep)] = sorted(set(tile[mrow][h].tolist()))
        obs = pd.DataFrame(
            dict(
                cell_id=names,
                x=pos[:, 0],
                y=pos[:, 1],
                major=major,
                tile=tile,
                is_myeloid=0,
                myeloid_row=-1,
            )
        )
        obs.loc[mrow, "is_myeloid"] = 1
        obs.loc[mrow, "myeloid_row"] = np.arange(len(mrow))
        sp.save_npz(os.path.join(out, "all_counts.npz"), X347.astype(np.int16))
        np.save(os.path.join(out, "all_total.npy"), tot)
        obs.to_csv(os.path.join(out, "all_obs.csv"), index=False)
        np.save(os.path.join(out, "all_edges.npy"), E)
        np.save(os.path.join(out, "regional100_counts.npy"), reg)
        json.dump(held, open(os.path.join(out, "held_tiles.json"), "w"))
        print(pat, "written; held-out tiles", held, flush=True)
    print("EXPORT done")


def _args(defaults, **kw):
    return argparse.Namespace(**{**defaults, **kw})


def _root(cfg, *parts):
    return os.path.join(cfg["paths"]["root"], *parts)


def step_prepare(cfg, out):
    """Write one AnnData per section."""
    _prepare(cfg)


def step_graphs(cfg, out):
    """Build the spatial graphs of every section."""
    _graphs(cfg)


def step_consensus_niches(cfg, out):
    """Compute neighbor compositions and consensus niches."""
    _consensus_niches(cfg)


def step_noise_ceiling(cfg, out):
    """Noise ceilings of SNU21 and of the largest section of the other patients."""
    _noise_ceiling_run(cfg, _args(NC_DEFAULTS))
    for sec in ["S6", "S34", "SNU33"]:
        _noise_ceiling_run(cfg, _args(NC_DEFAULTS, section=sec, tag="_" + sec))


def step_ot_mapping(cfg, out):
    """Optimal-transport mapping of held-out SNU21 cells: grids, ablation, finalists, random holdout."""
    runs = [
        dict(repeats=[0], grid="expand"),
        dict(repeats=[1, 2, 3, 4], grid="small"),
        dict(repeats=[0], configs=OT_ABLATION),
        dict(repeats=[1, 2, 3, 4], configs=OT_FINALISTS),
        dict(
            repeats=[0, 1, 2, 3, 4], configs=OT_CONTROL, holdout="random", tag="random"
        ),
    ]
    for kw in runs:
        _ot_run(cfg, _args(OT_DEFAULTS, **kw))


def step_simvi_export(cfg, out):
    """Export the SNU21 counts that SIMVI reads."""
    _simvi_export_run(cfg, _args(dict(sections=None, tag="")))


def step_simvi_run(cfg, out):
    """Train SIMVI for 100 epochs on SNU21 (needs the SIMVI environment)."""
    kw = dict(
        epochs=100,
        mae_epochs=15,
        time_test=False,
        max_cells=0,
        out="simvi_latents_e100.npz",
        dir="simvi",
        no_delaunay=False,
    )
    _simvi_train(cfg, argparse.Namespace(**kw))


def step_simvi_targets(cfg, out):
    """Write the SIMVI latents as parquet and compute their noise ceilings."""
    _simvi_targets_run(
        cfg,
        _args(
            dict(section=None, dir="simvi"),
            latents="simvi_latents_e100.npz",
            suffix="_e100",
        ),
    )


def step_ot_mapping_simvi(cfg, out):
    """Optimal-transport mapping of the SIMVI spatial latent on the block holdout."""
    simvi = _root(cfg, "data", "simvi", "simvi_s_e100.parquet")
    _ot_run(
        cfg,
        _args(
            OT_DEFAULTS,
            holdout="block",
            tag="simvi_block_e100",
            simvi=simvi,
            repeats=[0, 1, 2, 3, 4],
            configs=OT_BEST,
        ),
    )


def step_mlp_encoder(cfg, out):
    """MLP encoder baselines on the SIMVI shift and the composition."""
    simvi = _root(cfg, "data", "simvi", "simvi_s_e100.parquet")
    _mlp_run(cfg, _args(MLP_DEFAULTS, simvi=simvi, tag="e100"))


def step_conformal_outlier(cfg, out):
    """Conformal coverage and outlier flags: native, depth-thinned and test-only-thinned controls."""
    runs = [
        dict(tag="_native"),
        dict(thin="snu33", tag="_thin_snu33"),
        dict(thin="scrna", tag="_thin_scrna"),
        dict(thin="100", variants=["none"], repeats=3, tag="_thin_100"),
        dict(thin="60", variants=["none"], repeats=3, tag="_thin_60"),
        dict(
            thin="60",
            variants=["none"],
            repeats=3,
            thin_test_only=True,
            tag="_testonly_60",
        ),
        dict(
            thin="145",
            variants=["none"],
            repeats=3,
            thin_test_only=True,
            tag="_testonly_145",
        ),
    ]
    for kw in runs:
        _conformal_run(cfg, _args(CONFORMAL_DEFAULTS, **kw))


def step_heldout_sections(cfg, out):
    """Train on SNU25 section S34 and predict S1, S2 and S5."""
    _heldout_run(
        cfg,
        argparse.Namespace(
            train="S34",
            test=["S1", "S2", "S5"],
            repeats=5,
            n_test=7000,
            threads=4,
            genes="all",
        ),
    )


def step_placebo(cfg, out):
    """Placebo with permuted targets on SNU21."""
    _placebo_run(cfg, argparse.Namespace(repeats=[0, 1, 2, 3, 4], threads=4, epochs=40))


def step_export_snu21(cfg, out):
    """Write notebook_data/snu21."""
    _export_snu21_run(
        cfg, argparse.Namespace(out=os.path.join(out, "notebook_data", "snu21"))
    )


def step_export_patients(cfg, out):
    """Write notebook_data/patients/<patient>."""
    _export_patients_run(
        cfg, argparse.Namespace(out=os.path.join(out, "notebook_data", "patients"))
    )


def step_type_frequencies(cfg, out):
    """Write results/type_frequencies_raw.json."""
    _type_frequencies(cfg)


def step_export_envi_input(cfg, out):
    """Write the ENVI baseline input from SNU21."""
    patients = os.path.join(out, "notebook_data", "patients")
    _export_envi_run(
        cfg,
        argparse.Namespace(
            out=os.path.join(out, "data", "envi_input"), patients=patients
        ),
    )


def step_export_context_inputs(cfg, out):
    """Write the per-patient context inputs."""
    _export_context_inputs_run(
        cfg, argparse.Namespace(patients=os.path.join(out, "notebook_data", "patients"))
    )


STEPS = {
    "prepare": step_prepare,
    "graphs": step_graphs,
    "consensus_niches": step_consensus_niches,
    "noise_ceiling": step_noise_ceiling,
    "ot_mapping": step_ot_mapping,
    "simvi_export": step_simvi_export,
    "simvi_run": step_simvi_run,
    "simvi_targets": step_simvi_targets,
    "ot_mapping_simvi": step_ot_mapping_simvi,
    "mlp_encoder": step_mlp_encoder,
    "conformal_outlier": step_conformal_outlier,
    "heldout_sections": step_heldout_sections,
    "placebo": step_placebo,
    "export_snu21": step_export_snu21,
    "export_patients": step_export_patients,
    "type_frequencies": step_type_frequencies,
    "export_envi_input": step_export_envi_input,
    "export_context_inputs": step_export_context_inputs,
}


def main():
    """Run the chosen steps in pipeline order."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument(
        "--out",
        default=".",
        help="repository root; writes results/, figures/, notebook_data/ and data/ below it",
    )
    ap.add_argument(
        "--steps",
        default="all",
        help="all or a comma-separated list of: " + ",".join(STEPS),
    )
    args = ap.parse_args()
    names = list(STEPS) if args.steps == "all" else args.steps.split(",")
    unknown = [n for n in names if n not in STEPS]
    if unknown:
        ap.error("unknown steps: " + ",".join(unknown))
    cfg = load_config(args.config)
    out = os.path.abspath(args.out)
    cfg["paths"]["root"] = out
    for name in sorted(names, key=list(STEPS).index):
        print("step", name, flush=True)
        STEPS[name](cfg, out)


if __name__ == "__main__":
    main()
