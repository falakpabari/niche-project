"""Data: per-patient notebook inputs, SNU21 loader, config and run-log helpers, Xenium and scRNA loaders, external-dataset section loaders."""

import hashlib, json, os, pickle, time
import fcntl
import numpy as np, pandas as pd, scipy.sparse as sp, yaml

from niche.graph import choose_cap
from niche.evaluate import build_section

# paths are relative to the notebooks/ folder, where the notebooks are run
ROOT = "../notebook_data/patients/"
PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
# external datasets (git-ignored): ../notebook_data/<dataset>/data/ and ../notebook_data/<dataset>/sections.pkl
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebook_data")

norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")

norm_sub = norm


def load_patients(root: str = ROOT, pats: list = PATS) -> dict:
    """Per-patient dict (X, comp, counts, sub, hold, ceil, total) from root/<patient>/ files."""
    out = {}
    for p in pats:
        m = pd.read_csv(root + p + "/xenium_meta.csv")
        c = json.load(open(root + p + "/ceiling.json"))["composition"]
        out[p] = dict(
            X=np.load(root + p + "/xenium_expr.npy"),
            comp=np.load(root + p + "/xenium_composition.npy"),
            counts=np.load(root + p + "/xenium_neighbor_counts.npy").astype(np.float32),
            sub=np.array([norm(s) for s in m.subtype]),
            hold=np.stack(
                [m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1
            ),
            ceil=c["block"]["mean"],
        )
        out[p]["total"] = out[p]["counts"].sum(1)
    return out


def load_patient(p):
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv")
    c = json.load(open(ROOT + p + "/ceiling.json"))["composition"]["block"]
    C = np.load(ROOT + p + "/xenium_neighbor_counts.npy").astype(np.float32)
    return dict(
        X=np.load(ROOT + p + "/xenium_expr.npy"),
        C=C,
        N=C.sum(1),
        sub=m.subtype.astype(str).str.strip().str.lower().values,
        hold=np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1),
        ceil=c,
    )


def load_snu21(path="snu21"):
    p = lambda f: os.path.join(path, f)
    meta = pd.read_csv(p("xenium_meta.csv"))
    D = dict(
        expr=np.load(p("xenium_expr.npy")),
        meta=meta,
        composition=np.load(p("xenium_composition.npy")),
        composition_columns=json.load(open(p("composition_columns.json")))["columns"],
        shift=np.load(p("xenium_shift.npy")),
        edges=np.load(p("xenium_delaunay_edges.npy")),
        genes=open(p("genes.txt")).read().split("\n"),
        scrna_expr=np.load(p("scrna_expr.npy")),
        scrna_meta=pd.read_csv(p("scrna_meta.csv")),
        ceiling=json.load(open(p("ceiling.json"))),
        baselines=json.load(open(p("baselines.json"))),
        edges_check=json.load(open(p("edges_composition_check.json"))),
        block_holdout=np.stack(
            [meta[f"block_holdout_rep{i}"].values == 1 for i in range(5)], axis=1
        ),
        random_holdout=np.stack(
            [meta[f"random_holdout_rep{i}"].values == 1 for i in range(5)], axis=1
        ),
    )
    n = len(meta)
    assert D["expr"].shape == (n, len(D["genes"])) and D["scrna_expr"].shape[1] == len(
        D["genes"]
    )
    assert D["shift"].shape[0] == n and D["composition"].shape == (
        n,
        len(D["composition_columns"]),
    )
    assert len(D["scrna_meta"]) == D["scrna_expr"].shape[0] and D["edges"].max() < n
    return D


def load_snu21_window(path="snu21"):
    """Load the 2,000-cell SNU21 window (meta, expr, edges, genes, info)."""
    p = lambda f: os.path.join(path, f)
    meta = pd.read_csv(p("window_meta.csv"))
    D = dict(
        meta=meta,
        expr=np.load(p("window_expr.npy")),
        edges=np.load(p("window_delaunay_edges.npy")),
        genes=open(p("genes.txt")).read().split("\n"),
        info=json.load(open(p("window_info.json"))),
    )
    assert D["expr"].shape == (len(meta), len(D["genes"])) and D["edges"].max() < len(
        meta
    )
    return D


def load_config(path=None):
    path = path or os.environ.get(
        "NT_CONFIG", os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    )
    with open(path) as f:
        return yaml.safe_load(f)


def chash(cfg, *blocks):
    """Short hash of the named top-level config blocks (and nothing else)."""
    sub = {b: cfg[b] for b in blocks}
    return hashlib.sha1(
        json.dumps(sub, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]


def P(cfg, key, *parts):
    d = os.path.join(cfg["paths"]["root"], cfg["paths"][key], *parts)
    os.makedirs(os.path.dirname(d) if os.path.splitext(d)[1] else d, exist_ok=True)
    return d


def log_runs(cfg, rows):
    """Append rows (dicts with step, config_hash, section, setting, metric, value, [extra]) to results/runs.csv."""
    path = os.path.join(cfg["paths"]["root"], cfg["paths"]["results"], "runs.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    df = pd.DataFrame([{**r, "time": t} for r in rows])
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        df.to_csv(f, header=(f.tell() == 0), index=False)
        fcntl.flock(f, fcntl.LOCK_UN)


def setting_names(cfg):
    g = cfg["graph"]
    names = [f"radius_{r}" for r in g["radius_um"]] + [f"knn_{k}" for k in g["knn_k"]]
    names += [
        f"delaunay_{'none' if d is None else d}" for d in g["delaunay_max_edge_um"]
    ]
    return names


def parse_setting(name):
    kind, val = name.split("_")
    return kind, (None if val == "none" else float(val))


def save_fig(fig, cfg, name):
    base = P(cfg, "figures", name)
    fig.savefig(base + ".png", dpi=130, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")


def setup(cfg):
    S4 = cfg["step4"]
    HD = chash(cfg, "data")
    HS = chash(cfg, "data", "graph", "niches", "step4")
    MODE = cfg["reporting"]["default_unlabeled_mode"]
    tab = pd.read_parquet(
        P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")
    )
    Z = np.load(
        P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True
    )
    return dict(S4=S4, HD=HD, HS=HS, MODE=MODE, tab=tab, Z=Z, types=list(Z["types"]))


def median_depth(cfg, ctx, section):
    """Median total transcript count per cell of a section's cells in the table."""
    import scanpy as sc

    sel = np.where(ctx["tab"].section.values == section)[0]
    sub = ctx["tab"].iloc[sel]
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad"))
    ad = ad[sub.cell.values]
    return float(np.median(np.asarray(ad.layers["counts"].sum(1)).ravel()))


def thin_counts(C, p, seed):
    """Binomial thinning of a sparse count matrix: every transcript is kept with probability p."""
    C = sp.csr_matrix(C).copy()
    rng = np.random.default_rng(seed)
    C.data = rng.binomial(np.rint(C.data).astype(np.int64), p).astype(C.dtype)
    C.eliminate_zeros()
    return C


def thin_prob_for_detection(C, target, seed=0):
    """Keep probability p so that the median number of detected genes per cell after binomial thinning is about `target` (bisection on a 3,000-cell subsample)."""
    rng = np.random.default_rng(seed)
    C = sp.csr_matrix(C)
    sub = C[rng.choice(C.shape[0], min(3000, C.shape[0]), replace=False)]
    lo, hi = 0.01, 1.0
    for _ in range(10):
        mid = (lo + hi) / 2
        med = np.median(np.asarray((thin_counts(sub, mid, seed) > 0).sum(1)).ravel())
        if med > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def load_xenium(cfg, ctx, section, thin_to=None, seed=0, thin_detect=None):
    """Load one Xenium section (optionally binomially thinned by median depth or detected genes), log-normalized, with composition."""
    import scanpy as sc

    sel = np.where(ctx["tab"].section.values == section)[0]
    sub = ctx["tab"].iloc[sel].reset_index(drop=True)
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad"))
    ad = ad[sub.cell.values].copy()
    ad.X = ad.layers["counts"].copy()
    if thin_detect is not None:
        pk = min(1.0, thin_prob_for_detection(ad.X, thin_detect, seed))
        ad.X = thin_counts(ad.X, pk, seed) if pk < 1 else ad.X
        print(
            f"  {section}: thinned to ~{thin_detect:.0f} detected genes/cell (keep prob {pk:.3f}): median depth {float(np.median(np.asarray(ad.X.sum(1)).ravel())):.0f}, detected {float(np.median(np.asarray((ad.X > 0).sum(1)).ravel())):.0f}",
            flush=True,
        )
    elif thin_to is not None:
        med = float(np.median(np.asarray(ad.X.sum(1)).ravel()))
        pk = min(1.0, thin_to / med)
        ad.X = thin_counts(ad.X, pk, seed) if pk < 1 else ad.X
        print(
            f"  {section}: median depth {med:.0f} -> {float(np.median(np.asarray(ad.X.sum(1)).ravel())):.0f} (keep prob {pk:.3f})",
            flush=True,
        )
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    X = np.asarray(
        ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32
    )
    comp = ctx["Z"][f"{ctx['MODE']}__delaunay_50"][sel].astype(np.float32)
    niche4 = sub[f"niche_{ctx['MODE']}_k4"].values
    return dict(
        sub=sub,
        X=X,
        genes=list(ad.var_names),
        xy=sub[["x", "y"]].to_numpy(),
        comp=comp,
        niche4=niche4,
        patient=sub.patient.iloc[0],
        section=section,
    )


def load_scrna(cfg, ids, genes_x):
    SD = os.path.join(cfg["paths"]["root"], "data", "scrna")
    M = sp.load_npz(os.path.join(SD, "scrna_subset.npz")).tocsr()
    genes_s = open(os.path.join(SD, "genes.txt")).read().split("\n")
    meta = pd.read_csv(os.path.join(SD, "meta.csv"), index_col=0)
    myel = {"microglia", "macrophage", "monocyte", "DC", "granulocyte"}
    keep = np.where(
        meta.ID1.isin(ids).values & meta["Major.celltype"].isin(myel).values
    )[0]
    meta = meta.iloc[keep]
    shared = [g for g in genes_x if g in set(genes_s)]
    Ms = M[keep][:, [genes_s.index(g) for g in shared]].toarray()
    cpm = np.where(Ms > 0, np.power(2.0, Ms), 0.0)
    cpm = cpm / np.maximum(cpm.sum(1, keepdims=True), 1e-9) * 1e4
    return np.log1p(cpm).astype(np.float32), meta, shared


def _brain_coarse(r):
    c, s = r["class"], r["subclass"]
    if "Glut" in c:
        return "Glut neuron"
    if "GABA" in c:
        return "GABA neuron"
    if "Dopa" in c or "Sero" in c:
        return "other neuron"
    if "Astro" in c:
        return "astrocyte-ependymal"
    if "OPC-Oligo" in c:
        return "OPC" if "OPC" in s else "oligodendrocyte"
    if "Vascular" in c:
        return "endothelial" if "Endo" in s else "mural/VLMC"
    if "Immune" in c:
        return "microglia" if "Microglia" in s else "other immune/OEC"
    return "other immune/OEC"


def load_brain():
    f = os.path.join(HERE, "brain", "sections.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    D = os.path.join(HERE, "brain", "data") + "/"
    cells = pd.read_csv(D + "brain4_cells.csv")
    rows_ = pd.read_csv(D + "brain4_count_rows.csv").cell_label.values
    X = sp.load_npz(D + "brain4_counts.npz").tocsr()
    cells = cells.set_index("cell_label").loc[rows_].reset_index()
    tot = np.asarray(X.sum(1)).ravel()
    Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ X).tocsr()
    cells["coarse"] = [
        _brain_coarse(r) for r in cells[["class", "subclass"]].to_dict("records")
    ]
    TYPES = sorted(cells.coarse.unique())
    K = len(TYPES)
    cells["code"] = cells.coarse.map({t: i for i, t in enumerate(TYPES)})
    cells["xum"] = cells.x * 1000
    cells["yum"] = cells.y * 1000
    SECS = [
        "Zhuang-ABCA-1.078",
        "Zhuang-ABCA-1.092",
        "Zhuang-ABCA-2.036",
        "Zhuang-ABCA-2.044",
    ]
    cap, _, _ = choose_cap(
        cells[cells.brain_section_label == SECS[0]][["xum", "yum"]].values
    )
    S, raw = {}, {}
    for s in SECS:
        m = (cells.brain_section_label == s).values
        c = cells[m]
        focal = (c.subclass.str.contains("Microglia")).values
        S[s] = build_section(
            s,
            c[["xum", "yum"]].values,
            Xn[np.where(m)[0]],
            c.code.values,
            c.cluster.values,
            focal,
            K,
            cap,
        )
        S[s]["animal"] = int(c.animal.iloc[0])
        S[s]["group"] = "animal %d" % S[s]["animal"]
        raw[s] = dict(
            counts=X[np.where(m)[0]],
            xy=c[["xum", "yum"]].values,
            focal=np.where(focal)[0],
        )
    out = dict(
        S=S,
        raw=raw,
        TYPES=TYPES,
        K=K,
        cap=cap,
        names=SECS,
        groups={
            g: [S[s] for s in SECS if S[s]["group"] == g]
            for g in sorted(set(S[s]["group"] for s in SECS))
        },
        genes=pd.read_csv(D + "genes.csv").iloc[:, 0].tolist(),
    )
    pickle.dump(out, open(f, "wb"))
    return out


def _nsclc_coarse(t):
    if t.startswith("tumor"):
        return "tumor"
    return {
        "epithelial": "epithelial",
        "fibroblast": "fibroblast",
        "endothelial": "endothelial",
        "macrophage": "myeloid",
        "monocyte": "myeloid",
        "mDC": "myeloid",
        "pDC": "myeloid",
        "neutrophil": "neutrophil",
        "mast": "mast",
        "B-cell": "B/plasma",
        "plasmablast": "B/plasma",
    }.get(t, "T/NK" if (t.startswith("T ") or t in ("Treg", "NK")) else None)


def load_nsclc():
    f = os.path.join(HERE, "nsclc", "sections.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    SAMPLES = [
        "Lung5_Rep1",
        "Lung5_Rep2",
        "Lung5_Rep3",
        "Lung6",
        "Lung9_Rep1",
        "Lung9_Rep2",
        "Lung12",
        "Lung13",
    ]
    TYPES = [
        "B/plasma",
        "T/NK",
        "endothelial",
        "epithelial",
        "fibroblast",
        "mast",
        "myeloid",
        "neutrophil",
        "tumor",
    ]
    K = len(TYPES)
    FOCAL = ("macrophage", "monocyte", "mDC", "pDC")
    D = os.path.join(HERE, "nsclc", "data") + "/"
    first = pd.read_csv(D + SAMPLES[0] + "/obs.csv")
    cap, _, _ = choose_cap(first[["x_um", "y_um"]].values)
    S, raw = {}, {}
    for s in SAMPLES:
        o = pd.read_csv(D + s + "/obs.csv")
        Xc = sp.load_npz(D + s + "/counts.npz").tocsr().astype(np.float32)
        tot = np.asarray(Xc.sum(1)).ravel()
        Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ Xc).tocsr()
        code = np.array(
            [
                (
                    TYPES.index(_nsclc_coarse(t))
                    if t != "unlabeled" and _nsclc_coarse(t)
                    else -1
                )
                for t in o.cell_type
            ]
        )
        focal = o.cell_type.isin(FOCAL).values
        S[s] = build_section(
            s, o[["x_um", "y_um"]].values, Xn, code, o.cell_type.values, focal, K, cap
        )
        S[s]["patient"] = o.patient.iloc[0]
        S[s]["group"] = o.patient.iloc[0]
        raw[s] = dict(
            counts=Xc, xy=o[["x_um", "y_um"]].values, focal=np.where(focal)[0]
        )
        print("built", s, flush=True)
    out = dict(
        S=S,
        raw=raw,
        TYPES=TYPES,
        K=K,
        cap=cap,
        names=SAMPLES,
        groups={
            g: [S[s] for s in SAMPLES if S[s]["group"] == g]
            for g in sorted(set(S[s]["group"] for s in SAMPLES))
        },
        genes=pd.read_csv(D + SAMPLES[0] + "/genes.csv").iloc[:, 0].tolist(),
    )
    pickle.dump(out, open(f, "wb"))
    return out
