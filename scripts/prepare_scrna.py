"""Prepare the matched scRNA-seq cells of the glioblastoma patients from the UCSC download."""

import argparse
import gzip
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from niche.data import load_config


def step_scrna_subset(cfg, out):
    """Keep the matched myeloid scRNA cells of SNU18, SNU21, SNU25 and SNU33 on the 347 panel genes."""
    R = cfg["paths"]["root"]
    D = os.path.join(R, "data", "ucsc_scrna")
    OUT = os.path.join(R, "data", "scrna")
    os.makedirs(OUT, exist_ok=True)
    panel = pd.read_csv(
        os.path.join(R, "data", "TSKGA", "Fig5", "scRef_xeniumPanel.csv"), index_col=0
    )
    pg = list(panel.index)
    feat = pd.read_csv(os.path.join(D, "features.tsv.gz"), sep="\t", header=None)[0]
    gidx = {g: i for i, g in enumerate(feat)}
    genes = [g for g in pg if g in gidx]
    grow = np.array([gidx[g] + 1 for g in genes])
    gpos = {int(r): j for j, r in enumerate(grow)}
    meta = pd.read_csv(
        os.path.join(D, "meta.tsv"), sep="\t", low_memory=False, index_col=0
    )
    want = meta.index[
        meta.ID1.isin(["SNU18", "SNU21", "SNU21accutase", "SNU25", "SNU33"])
    ]
    cpos = {int(i) + 1: j for j, i in enumerate(meta.index.get_indexer(want))}
    print("genes", len(genes), "cells", len(want), flush=True)
    rows, cols, vals = [], [], []
    gmask = np.zeros(29662, bool)
    gmask[grow] = True
    cmask = np.zeros(223114, bool)
    cmask[list(cpos)] = True
    with gzip.open(os.path.join(D, "matrix.mtx.gz"), "rt") as f:
        for _ in range(2):
            next(f)  # '%%MatrixMarket' line and the dimension line
        n = 0
        for ch in pd.read_csv(
            f,
            sep=" ",
            header=None,
            names=["g", "c", "v"],
            dtype={"g": np.int32, "c": np.int32, "v": np.float32},
            chunksize=20_000_000,
        ):
            k = gmask[ch.g.values] & cmask[ch.c.values]
            sel = ch[k]
            rows.append(np.array([cpos[c] for c in sel.c.values], np.int32))
            cols.append(np.array([gpos[g] for g in sel.g.values], np.int32))
            vals.append(sel.v.values)
            n += len(ch)
            print(f"  parsed {n/1e6:.0f}M entries", flush=True)
    M = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(want), len(genes)),
    )
    sp.save_npz(os.path.join(OUT, "scrna_subset.npz"), M)
    open(os.path.join(OUT, "genes.txt"), "w").write("\n".join(genes))
    m = meta.loc[
        want,
        [
            c
            for c in [
                "ID1",
                "tissue",
                "source",
                "Major.celltype",
                "celltype",
                "nCount_RNA",
                "nFeature_RNA",
            ]
            if c in meta.columns
        ],
    ].copy()
    m["celltype"] = m["celltype"].astype(str).str.strip()
    m.to_csv(os.path.join(OUT, "meta.csv"))
    print(
        "saved",
        M.shape,
        "nnz",
        M.nnz,
        "median nonzero genes per cell",
        float(np.median(np.diff(M.indptr))),
    )


def main():
    """Run the scRNA preparation."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument(
        "--out", default=".", help="repository root; reads and writes data/ below it"
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = os.path.abspath(args.out)
    cfg["paths"]["root"] = out
    step_scrna_subset(cfg, out)


if __name__ == "__main__":
    main()
