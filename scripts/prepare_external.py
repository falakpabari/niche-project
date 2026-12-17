"""Compact the downloaded lung CosMx and mouse brain data and count nuclear transcripts: the external inputs of the notebooks."""

import argparse
import glob
import gzip
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from niche.data import load_config

R_DUMP_LABELS = r"""suppressMessages(library(data.table))
args <- commandArgs(trailingOnly = TRUE)
e <- new.env(); load(args[1], envir = e); o <- get("gem", e)
cm <- attr(o, "cell_metadata")$rna; keep <- cm[, .(cell_ID, fov, Run_Tissue_name, tissue, patient, cell_type, niche, remove_flagged_cells, totalcounts, prop_tumor_in_100_neighbors)]
keep[, cell_num := as.integer(sub("^c_[0-9]+_[0-9]+_", "", cell_ID))]; fwrite(keep, args[2])
sl <- attr(o, "spatial_locs"); cat("spatial_locs class:", class(sl), "\n"); if (is.list(sl)) { str(sl, max.level = 2, give.attr = FALSE) } else str(sl)
cat("samples:\n"); print(keep[, .N, by = .(Run_Tissue_name, patient)]); cat("cell types (all samples):\n"); print(keep[, .N, by = cell_type][order(-N)])"""


def _require(path):
    """Stop with a pointer to download.sh when a raw file is missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(path + " is missing; run scripts/download.sh first")


def step_lung_labels(cfg, out):
    """Dump the author cell labels of the lung CosMx data from the Giotto object to a CSV."""
    raw = os.path.join(out, "notebook_data", "nsclc", "raw")
    found = glob.glob(
        os.path.join(raw, "giotto", "**", "SMI_Giotto_Object.RData"), recursive=True
    )
    _require(
        found[0] if found else os.path.join(raw, "giotto", "SMI_Giotto_Object.RData")
    )
    subprocess.run(
        [
            "Rscript",
            "-e",
            R_DUMP_LABELS,
            found[0],
            os.path.join(raw, "giotto_labels.csv"),
        ],
        check=True,
    )


def step_lung_compact(cfg, out):
    """Turn each lung CosMx flat-file sample into sparse counts and an obs table with the author labels."""
    ROOT = os.path.join(out, "notebook_data", "nsclc", "raw")
    lab = pd.read_csv(os.path.join(ROOT, "giotto_labels.csv"))
    lab = lab.rename(columns={"Run_Tissue_name": "sample", "cell_num": "cell_ID_num"})
    samples = [
        "Lung5_Rep1",
        "Lung5_Rep2",
        "Lung5_Rep3",
        "Lung6",
        "Lung9_Rep1",
        "Lung9_Rep2",
        "Lung12",
        "Lung13",
    ]
    for s in samples:
        d = glob.glob(os.path.join(ROOT, s, "*", "*Flat_files_and_images"))
        d = d[0] if d else None
        if d is None or not glob.glob(os.path.join(d, "*_exprMat_file.csv")):
            print(s, "MISSING")
            continue
        md = pd.read_csv(glob.glob(os.path.join(d, "*_metadata_file.csv"))[0])
        ex = pd.read_csv(glob.glob(os.path.join(d, "*_exprMat_file.csv"))[0])
        ex = ex[ex.cell_ID != 0].reset_index(
            drop=True
        )  # one extracellular row (cell_ID 0) per FOV
        assert (md.fov.values == ex.fov.values).all() and (
            md.cell_ID.values == ex.cell_ID.values
        ).all()
        genes = [c for c in ex.columns if c not in ("fov", "cell_ID")]
        real = [
            g
            for g in genes
            if not g.startswith("NegPrb")
            and not g.startswith("FalseCode")
            and not g.startswith("SystemControl")
        ]
        L = lab[lab["sample"] == s][
            [
                "fov",
                "cell_ID_num",
                "patient",
                "cell_type",
                "niche",
                "remove_flagged_cells",
                "totalcounts",
            ]
        ]
        m = md[
            ["fov", "cell_ID", "CenterX_global_px", "CenterY_global_px", "Area"]
        ].merge(
            L, left_on=["fov", "cell_ID"], right_on=["fov", "cell_ID_num"], how="left"
        )
        ok = m.cell_type.notna().values
        X = sp.csr_matrix(ex[real].values.astype(np.int16))
        o = m.copy()
        o["cell_type"] = o.cell_type.fillna("unlabeled")
        o["niche"] = o.niche.fillna("unlabeled")
        o["patient"] = o.patient.fillna(s.split("_")[0])
        obs = pd.DataFrame(
            dict(
                sample=s,
                patient=o.patient.values,
                fov=o.fov.values,
                cell_num=o.cell_ID.values,
                x_um=o.CenterX_global_px.values * 0.18,
                y_um=o.CenterY_global_px.values * 0.18,
                area_px=o.Area.values,
                cell_type=o.cell_type.values,
                niche=o.niche.values,
                totalcounts=o.totalcounts.values,
                flagged=o.remove_flagged_cells.values,
            )
        )
        od = os.path.join(out, "notebook_data", "nsclc", "data", s)
        os.makedirs(od, exist_ok=True)
        sp.save_npz(os.path.join(od, "counts.npz"), X)
        obs.to_csv(os.path.join(od, "obs.csv"), index=False)
        pd.DataFrame(dict(gene=real)).to_csv(os.path.join(od, "genes.csv"), index=False)
        print(
            s,
            "flat cells %d, author-labelled %d (%.1f%%), genes %d (negative and control probes dropped: %d), counts per cell median %.0f"
            % (
                len(md),
                ok.sum(),
                100 * ok.mean(),
                len(real),
                len(genes) - len(real),
                np.median(np.asarray(X.sum(1)).ravel()),
            ),
            flush=True,
        )
        print(
            "   flagged share %.3f; labelled cell types: %s"
            % (obs.flagged.mean(), obs.cell_type.value_counts().head(6).to_dict()),
            flush=True,
        )


def step_brain(cfg, out):
    """Choose two matched coronal sections per mouse and keep their cells and counts."""
    OUT = os.path.join(out, "notebook_data", "brain", "data")
    os.makedirs(OUT, exist_ok=True)
    RAW = os.path.join(out, "notebook_data", "brain", "raw")
    meta = []
    for a in (1, 2):
        f = os.path.join(RAW, "ABCA-%d_cell_metadata_with_cluster_annotation.csv" % a)
        _require(f)
        d = pd.read_csv(
            f,
            usecols=[
                "cell_label",
                "brain_section_label",
                "donor_label",
                "donor_sex",
                "x",
                "y",
                "z",
                "class",
                "subclass",
                "supertype",
                "cluster",
                "subclass_confidence_score",
                "high_quality_transfer",
            ],
        )
        d["animal"] = a
        meta.append(d)
        print(
            "ABCA-%d: %d cells, %d sections"
            % (a, len(d), d.brain_section_label.nunique()),
            flush=True,
        )
    M = pd.concat(meta, ignore_index=True)
    sec = (
        M.groupby(["animal", "brain_section_label"])
        .agg(
            n_cells=("cell_label", "size"),
            z=("z", "mean"),
            n_microglia=("subclass", lambda s: int(s.str.contains("Microglia").sum())),
            n_hq=("high_quality_transfer", "sum"),
            x_range=("x", lambda s: s.max() - s.min()),
            y_range=("y", lambda s: s.max() - s.min()),
        )
        .reset_index()
    )
    sec.to_csv(os.path.join(OUT, "sections_table.csv"), index=False)
    print(
        sec.groupby("animal")
        .agg(
            n_sections=("z", "size"),
            z_min=("z", "min"),
            z_max=("z", "max"),
            cells_median=("n_cells", "median"),
            microglia_median=("n_microglia", "median"),
        )
        .round(2)
        .to_string(),
        flush=True,
    )
    # matched positions: pairs of sections (one per animal) with |dz| <= 0.15 mm, both with at least 3,000 cells and 150 microglia; take the two best pairs at least 1.5 mm apart
    s1 = sec[sec.animal == 1]
    s2 = sec[sec.animal == 2]
    pairs = []
    for r in s1.itertuples():
        c = s2[
            (abs(s2.z - r.z) <= 0.15) & (s2.n_cells >= 3000) & (s2.n_microglia >= 150)
        ]
        if r.n_cells >= 3000 and r.n_microglia >= 150 and len(c):
            j = c.iloc[(abs(c.z - r.z)).argmin()]
            pairs.append(
                (
                    min(r.n_cells, j.n_cells),
                    r.brain_section_label,
                    j.brain_section_label,
                    r.z,
                    j.z,
                    r.n_microglia,
                    j.n_microglia,
                )
            )
    pairs = sorted(pairs, reverse=True)
    pick = []
    for p in pairs:
        if all(abs(p[3] - q[3]) >= 1.5 for q in pick):
            pick.append(p)
        if len(pick) == 2:
            break
    print(
        "candidate matched pairs (top 8):",
        [(p[1], p[2], round(p[3], 2), round(p[4], 2), p[0]) for p in pairs[:8]],
        flush=True,
    )
    print("picked:", pick, flush=True)
    sel = [p[1] for p in pick] + [p[2] for p in pick]
    json.dump(
        dict(
            sections=sel,
            pairs=[
                dict(
                    animal1=p[1],
                    animal2=p[2],
                    z1=p[3],
                    z2=p[4],
                    microglia1=int(p[5]),
                    microglia2=int(p[6]),
                )
                for p in pick
            ],
        ),
        open(os.path.join(OUT, "selection.json"), "w"),
        indent=1,
    )
    keep = M[M.brain_section_label.isin(sel)].copy()
    keep.to_csv(os.path.join(OUT, "brain4_cells.csv"), index=False)
    import anndata

    parts = []
    genes = None
    for a in (1, 2):
        f = os.path.join(RAW, "Zhuang-ABCA-%d-raw.h5ad" % a)
        _require(f)
        ad = anndata.read_h5ad(f, backed="r")
        ids = keep[keep.animal == a].cell_label.values
        idx = np.where(ad.obs_names.isin(ids))[0]
        sub = ad[idx].to_memory()
        print(
            "ABCA-%d: kept %d of %d cells, X dtype %s"
            % (a, sub.n_obs, ad.n_obs, sub.X.dtype),
            flush=True,
        )
        genes = list(ad.var_names) if genes is None else genes
        assert list(ad.var_names) == genes
        parts.append(sub)
        gene_df = ad.var.copy()
    cat = anndata.concat(parts)
    X = sp.csr_matrix(cat.X)
    sp.save_npz(os.path.join(OUT, "brain4_counts.npz"), X)
    pd.DataFrame(dict(cell_label=cat.obs_names)).to_csv(
        os.path.join(OUT, "brain4_count_rows.csv"), index=False
    )
    gene_df.reset_index().to_csv(os.path.join(OUT, "genes.csv"), index=False)
    print("saved counts", X.shape, "nnz", X.nnz, "max value", X.max(), flush=True)
    print("BRAIN_DONE")


def step_nuclear_counts(cfg, out):
    """Count the transcripts of the SNU21 myeloid cells, all and nucleus-overlapping, from the Xenium transcript table."""
    archive = sorted(
        glob.glob(os.path.join(out, "data", "zenodo_17622242", "SNU21.tar*gz"))
    )
    _require(
        archive[0]
        if archive
        else os.path.join(out, "data", "zenodo_17622242", "SNU21.tar.gz")
    )
    proc = subprocess.Popen(
        ["tar", "xzOf", archive[0], "--wildcards", "*transcripts.csv.gz"],
        stdout=subprocess.PIPE,
    )
    genes = (
        open(os.path.join(out, "notebook_data", "patients", "SNU21", "genes.txt"))
        .read()
        .split()
    )
    cells = (
        pd.read_csv(
            os.path.join(out, "notebook_data", "patients", "SNU21", "xenium_meta.csv")
        )
        .cell_id.astype(str)
        .values
    )
    gi = pd.Index(genes)
    ci = pd.Index(cells)
    ALL = np.zeros((len(cells), len(genes)), np.int32)
    NUC = np.zeros_like(ALL)
    n = 0
    for ch in pd.read_csv(
        gzip.GzipFile(fileobj=proc.stdout),
        usecols=["cell_id", "overlaps_nucleus", "feature_name", "qv"],
        chunksize=2_000_000,
    ):
        if n == 0:
            print("first rows:", ch.head(3).to_dict("records"), flush=True)
        n += len(ch)
        ch = ch[ch.qv >= 20]
        r = ci.get_indexer(ch.cell_id.astype(str))
        c = gi.get_indexer(ch.feature_name.astype(str))
        k = (r >= 0) & (c >= 0)
        np.add.at(ALL, (r[k], c[k]), 1)
        m = k & (ch.overlaps_nucleus.values == 1)
        np.add.at(NUC, (r[m], c[m]), 1)
    dest = os.path.join(out, "notebook_data", "snu21raw", "data")
    os.makedirs(dest, exist_ok=True)
    np.savez_compressed(
        os.path.join(dest, "snu21_myeloid_counts.npz"), all=ALL, nuc=NUC
    )
    print(
        "transcripts read",
        n,
        "| myeloid cells",
        len(cells),
        "| all counts",
        int(ALL.sum()),
        "nuclear",
        int(NUC.sum()),
        "(%.1f%%)" % (100 * NUC.sum() / ALL.sum()),
    )

    proc.wait()


STEPS = {
    "lung_labels": step_lung_labels,
    "lung_compact": step_lung_compact,
    "brain": step_brain,
    "nuclear_counts": step_nuclear_counts,
}


def main():
    """Run the chosen steps in order."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument(
        "--out",
        default=".",
        help="repository root; reads and writes notebook_data/ and data/ below it",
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
