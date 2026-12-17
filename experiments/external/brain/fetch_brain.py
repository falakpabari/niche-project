"""Download Zhuang-ABCA-1/2 annotated metadata, choose 2 matched coronal sections per animal, download the raw expression and keep only the chosen sections.
Run with /mnt/disks/gse311112/niche_transfer/env/bin/python. Output (small) in OUT: sections_table.csv, selection.json, brain4_cells.csv (metadata of the chosen cells), brain4_counts.npz (sparse counts, 1,122 genes), genes.csv."""
import os, sys, json, subprocess, time, numpy as np, pandas as pd, scipy.sparse as sp
B = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com"; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok = True); RAW = os.path.join(OUT, "raw"); os.makedirs(RAW, exist_ok = True)
def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0: return
    t0 = time.time(); subprocess.check_call(["curl", "-s", "-f", "-L", "--retry", "3", "-o", dest, url]); print("downloaded", os.path.basename(dest), round(os.path.getsize(dest) / 1e6), "MB in %.0fs" % (time.time() - t0), flush = True)
meta = []
for a in (1, 2):
    f = os.path.join(RAW, "ABCA-%d_cell_metadata_with_cluster_annotation.csv" % a); get("%s/metadata/Zhuang-ABCA-%d/20230830/views/cell_metadata_with_cluster_annotation.csv" % (B, a), f)
    d = pd.read_csv(f, usecols = ["cell_label", "brain_section_label", "donor_label", "donor_sex", "x", "y", "z", "class", "subclass", "supertype", "cluster", "subclass_confidence_score", "high_quality_transfer"]); d["animal"] = a; meta.append(d); print("ABCA-%d: %d cells, %d sections" % (a, len(d), d.brain_section_label.nunique()), flush = True)
M = pd.concat(meta, ignore_index = True)
sec = M.groupby(["animal", "brain_section_label"]).agg(n_cells = ("cell_label", "size"), z = ("z", "mean"), n_microglia = ("subclass", lambda s: int(s.str.contains("Microglia").sum())), n_hq = ("high_quality_transfer", "sum"), x_range = ("x", lambda s: s.max() - s.min()), y_range = ("y", lambda s: s.max() - s.min())).reset_index(); sec.to_csv(os.path.join(OUT, "sections_table.csv"), index = False)
print(sec.groupby("animal").agg(n_sections = ("z", "size"), z_min = ("z", "min"), z_max = ("z", "max"), cells_median = ("n_cells", "median"), microglia_median = ("n_microglia", "median")).round(2).to_string(), flush = True)
# matched positions: pairs of sections (one per animal) with |dz| <= 0.15 mm, both with at least 3,000 cells and 150 microglia; take the two best pairs at least 1.5 mm apart
s1 = sec[sec.animal == 1]; s2 = sec[sec.animal == 2]; pairs = []
for r in s1.itertuples():
    c = s2[(abs(s2.z - r.z) <= 0.15) & (s2.n_cells >= 3000) & (s2.n_microglia >= 150)]
    if r.n_cells >= 3000 and r.n_microglia >= 150 and len(c): j = c.iloc[(abs(c.z - r.z)).argmin()]; pairs.append((min(r.n_cells, j.n_cells), r.brain_section_label, j.brain_section_label, r.z, j.z, r.n_microglia, j.n_microglia))
pairs = sorted(pairs, reverse = True); pick = []
for p in pairs:
    if all(abs(p[3] - q[3]) >= 1.5 for q in pick): pick.append(p)
    if len(pick) == 2: break
print("candidate matched pairs (top 8):", [(p[1], p[2], round(p[3], 2), round(p[4], 2), p[0]) for p in pairs[:8]], flush = True); print("picked:", pick, flush = True)
sel = [p[1] for p in pick] + [p[2] for p in pick]; json.dump(dict(sections = sel, pairs = [dict(animal1 = p[1], animal2 = p[2], z1 = p[3], z2 = p[4], microglia1 = int(p[5]), microglia2 = int(p[6])) for p in pick]), open(os.path.join(OUT, "selection.json"), "w"), indent = 1)
keep = M[M.brain_section_label.isin(sel)].copy(); keep.to_csv(os.path.join(OUT, "brain4_cells.csv"), index = False)
import anndata
parts = []; genes = None
for a in (1, 2):
    f = os.path.join(RAW, "Zhuang-ABCA-%d-raw.h5ad" % a); get("%s/expression_matrices/Zhuang-ABCA-%d/20230830/Zhuang-ABCA-%d-raw.h5ad" % (B, a, a), f)
    ad = anndata.read_h5ad(f, backed = "r"); ids = keep[keep.animal == a].cell_label.values; idx = np.where(ad.obs_names.isin(ids))[0]; sub = ad[idx].to_memory(); print("ABCA-%d: kept %d of %d cells, X dtype %s" % (a, sub.n_obs, ad.n_obs, sub.X.dtype), flush = True)
    genes = list(ad.var_names) if genes is None else genes; assert list(ad.var_names) == genes; parts.append(sub); gene_df = ad.var.copy()
cat = anndata.concat(parts); X = sp.csr_matrix(cat.X); sp.save_npz(os.path.join(OUT, "brain4_counts.npz"), X); pd.DataFrame(dict(cell_label = cat.obs_names)).to_csv(os.path.join(OUT, "brain4_count_rows.csv"), index = False); gene_df.reset_index().to_csv(os.path.join(OUT, "genes.csv"), index = False)
print("saved counts", X.shape, "nnz", X.nnz, "max value", X.max(), flush = True); print("BRAIN_DONE")
