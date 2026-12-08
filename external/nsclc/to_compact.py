"""VM job: turn each streamed NSCLC flat-file sample into compact arrays. For sample S writes S/compact/: counts.npz (sparse cells x genes, int16), genes.csv, obs.csv (sample, patient, fov, cell_num, x_um, y_um, cell_type, niche, totalcounts, flagged).
Coordinates: CenterX/Y_global_px x 0.18 um per px. Labels come from the Giotto object dump (giotto_labels.csv), matched on (sample, fov, cell number); cells the authors did not label (about 5%) are kept in the graph with cell_type 'unlabeled'."""
import os, sys, glob, numpy as np, pandas as pd, scipy.sparse as sp
ROOT = sys.argv[1]; lab = pd.read_csv(os.path.join(ROOT, "giotto_labels.csv")); lab = lab.rename(columns = {"Run_Tissue_name": "sample", "cell_num": "cell_ID_num"})
samples = sys.argv[2:] or ["Lung5_Rep1", "Lung5_Rep2", "Lung5_Rep3", "Lung6", "Lung9_Rep1", "Lung9_Rep2", "Lung12", "Lung13"]
for s in samples:
    d = glob.glob(os.path.join(ROOT, s, "*", "*Flat_files_and_images")); d = d[0] if d else None
    if d is None or not glob.glob(os.path.join(d, "*_exprMat_file.csv")): print(s, "MISSING"); continue
    md = pd.read_csv(glob.glob(os.path.join(d, "*_metadata_file.csv"))[0]); ex = pd.read_csv(glob.glob(os.path.join(d, "*_exprMat_file.csv"))[0])
    n0 = int((ex.cell_ID == 0).sum()); ex = ex[ex.cell_ID != 0].reset_index(drop = True)                       # one extracellular row (cell_ID 0) per FOV
    assert (md.fov.values == ex.fov.values).all() and (md.cell_ID.values == ex.cell_ID.values).all()
    genes = [c for c in ex.columns if c not in ("fov", "cell_ID")]; real = [g for g in genes if not g.startswith("NegPrb") and not g.startswith("FalseCode") and not g.startswith("SystemControl")]
    L = lab[lab["sample"] == s][["fov", "cell_ID_num", "patient", "cell_type", "niche", "remove_flagged_cells", "totalcounts"]]; m = md[["fov", "cell_ID", "CenterX_global_px", "CenterY_global_px", "Area"]].merge(L, left_on = ["fov", "cell_ID"], right_on = ["fov", "cell_ID_num"], how = "left")
    ok = m.cell_type.notna().values; X = sp.csr_matrix(ex[real].values.astype(np.int16)); o = m.copy(); o["cell_type"] = o.cell_type.fillna("unlabeled"); o["niche"] = o.niche.fillna("unlabeled"); o["patient"] = o.patient.fillna(s.split("_")[0])
    obs = pd.DataFrame(dict(sample = s, patient = o.patient.values, fov = o.fov.values, cell_num = o.cell_ID.values, x_um = o.CenterX_global_px.values * 0.18, y_um = o.CenterY_global_px.values * 0.18, area_px = o.Area.values, cell_type = o.cell_type.values, niche = o.niche.values, totalcounts = o.totalcounts.values, flagged = o.remove_flagged_cells.values))
    od = os.path.join(ROOT, s, "compact"); os.makedirs(od, exist_ok = True); sp.save_npz(os.path.join(od, "counts.npz"), X); obs.to_csv(os.path.join(od, "obs.csv"), index = False); pd.DataFrame(dict(gene = real)).to_csv(os.path.join(od, "genes.csv"), index = False)
    print(s, "flat cells %d, author-labelled %d (%.1f%%), genes %d (negative and control probes dropped: %d), counts per cell median %.0f" % (len(md), ok.sum(), 100 * ok.mean(), len(real), len(genes) - len(real), np.median(np.asarray(X.sum(1)).ravel())), flush = True)
    print("   flagged share %.3f; labelled cell types: %s" % (obs.flagged.mean(), obs.cell_type.value_counts().head(6).to_dict()), flush = True)
