"""Load the SNU21 notebook data into one dict (plain numpy and pandas): D = load_snu21("snu21"), folder described in snu21/README.md.
Keys: expr, meta, composition, composition_columns, shift, edges, genes, scrna_expr, scrna_meta, ceiling, baselines, edges_check, block_holdout, random_holdout.
load_snu21_window(path) returns a 2,000-cell region with all cell types (see the README)."""
import json, os
import numpy as np
import pandas as pd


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
        block_holdout=np.stack([meta[f"block_holdout_rep{i}"].values == 1 for i in range(5)], axis=1),
        random_holdout=np.stack([meta[f"random_holdout_rep{i}"].values == 1 for i in range(5)], axis=1),
    )
    n = len(meta)
    assert D["expr"].shape == (n, len(D["genes"])) and D["scrna_expr"].shape[1] == len(D["genes"])
    assert D["shift"].shape[0] == n and D["composition"].shape == (n, len(D["composition_columns"]))
    assert len(D["scrna_meta"]) == D["scrna_expr"].shape[0] and D["edges"].max() < n
    return D


def load_snu21_window(path="snu21"):
    """Load the 2,000-cell window: dict with meta (cell_id, x, y, cell_type, is_myeloid, subtype), expr (2000 x 347, same genes and normalization as xenium_expr.npy),
    edges (full Delaunay-50 graph among the 2,000 cells, integer pairs into the row order), genes and info (bounding box, mean degree)."""
    p = lambda f: os.path.join(path, f)
    meta = pd.read_csv(p("window_meta.csv"))
    D = dict(
        meta=meta,
        expr=np.load(p("window_expr.npy")),
        edges=np.load(p("window_delaunay_edges.npy")),
        genes=open(p("genes.txt")).read().split("\n"),
        info=json.load(open(p("window_info.json"))),
    )
    assert D["expr"].shape == (len(meta), len(D["genes"])) and D["edges"].max() < len(meta)
    return D
