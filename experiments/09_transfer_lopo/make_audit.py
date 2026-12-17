from nbtools import build
cells = [
("md", """# STEP 9 audit: per-composition-type standard deviations and constant columns

The bug found in R3: a distance divides each composition type's Wasserstein distance by that type's s.d. in the reference set, and in one SNU18 fold the type OPC was constant in the held-out blocks, so the division blew up. This notebook checks every place in the repo that scales by a per-type s.d. against a constant (or near-constant) column, and recomputes every previously reported distance that depends on it.

Method: (1) the per-type s.d. of each reference set is recomputed (`results/audit_composition_scale.json`, written by `src/39_audit_composition_scale.py`, which reproduces the exact samples and holdouts of STEP6 and the STEP8 conformal run); (2) the stored per-dimension distances in the result CSVs are rescaled with those s.d. and compared with the stored normalized values (this validates the reconstruction and shows what the guarded version, which drops types with s.d. below 1e-6, gives); (3) the sets computed in the STEP8 and STEP9 notebooks (SNU21 block folds, the 458-cell window, the per-patient block folds of R3) are checked directly."""),
("code", """import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "../../notebook_data")
from load import load_snu21, load_snu21_window
A = json.load(open("../../results/audit_composition_scale.json")); TYPES = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
print("population (all cells of the patient's sections): smallest per-type s.d., the type, and the number of cells with a non-zero OPC fraction")
for p, v in A["population"].items(): print("  %-6s min sd %.5f (%s)  OPC non-zero cells %d of %d" % (p, v["min_sd"], v["min_sd_type"], v["nonzero_cells_per_type"]["OPC"], v["n"]))
for k in ["step10_reference", "step8_conformal_reference", "training_sets"]:
    d = A[k]; mn = min(d.values(), key=lambda v: v["min_sd"])
    print("\\n%s: %d sets, sets with a constant type (sd < 1e-6): %d, sets with a type of sd < 1e-3: %d, smallest sd %.5f (%s)" % (k, len(d), sum(v["n_types_sd_lt_1e6"] > 0 for v in d.values()), sum(v["n_types_sd_lt_1e3"] > 0 for v in d.values()), mn["min_sd"], mn["min_sd_type"]))"""),
("code", """# (2) STEP6 (step10) composition rows: rescale the stored per-dimension distances and compare with the stored normalized distance
import glob
rows = []
for f in sorted(glob.glob("../../results/step10_scrna_shift_*.csv")):
    d = pd.read_csv(f); d = d[d.target == "composition"]
    for _, r in d.iterrows():
        key = ("SNU21 random holdout rep %d" % r["repeat"]) if r.patient == "SNU21" else ("%s 8000-cell sample" % r.patient)
        sd = np.array(A["step10_reference"][key]["sd_per_type"]); w = np.array([float(x) for x in r.w1_dims.split(";")])
        old = float(r.w1norm_sub_mean); rebuilt = float((w / (sd + 1e-9)).mean()); keep = sd > 1e-6; guarded = float((w[keep] / sd[keep]).mean()); no_opc = float((w[sd > 0.01] / sd[sd > 0.01]).mean())
        rows.append(dict(file=f.split("/")[-1], patient=r.patient, variant=r.variant, repeat=int(r["repeat"]), stored=old, rebuilt=rebuilt, guarded=guarded, excluding_types_sd_below_0_01=no_opc))
s10 = pd.DataFrame(rows)
print("step10 composition rows:", len(s10), "| max |rebuilt - stored| = %.2e | max |guarded - stored| = %.2e" % ((s10.rebuilt - s10.stored).abs().max(), (s10.guarded - s10.stored).abs().max()))
print("sensitivity (not a correction): dropping the near-constant type(s) with sd < 0.01 changes the all-cell normalized distance by (mean over rows, by patient):")
s10["change_if_near_constant_dropped"] = s10.excluding_types_sd_below_0_01 - s10.stored; print(s10.groupby("patient").change_if_near_constant_dropped.agg(["mean", "min", "max"]).round(3).to_string())
s10.to_csv("results_audit_step10.csv", index=False)"""),
("code", """# STEP8 conformal run (18_conformal_outlier.py): the comp_* columns come from agree() with the test-patient sample as reference
c8 = pd.read_csv("../../results/step8_conformal_outlier_all.csv") if False else None
files = sorted(glob.glob("../../results/step8_conformal_outlier_all*.csv")); rows = []
for f in files:
    d = pd.read_csv(f)
    if "comp_w1_dims" not in d.columns: continue
    for _, r in d.iterrows():
        sd = np.array(A["step8_conformal_reference"]["test %s rep %d" % (r.test_patient, r["repeat"])]["sd_per_type"]); w = np.array([float(x) for x in r.comp_w1_dims.split(";")]); keep = sd > 1e-6
        rows.append(dict(file=f.split("/")[-1], stored=float(r.comp_w1norm_sub_mean), rebuilt=float((w / (sd + 1e-9)).mean()), guarded=float((w[keep] / sd[keep]).mean())))
s8 = pd.DataFrame(rows); print("step8 conformal comp_* rows:", len(s8), "files:", s8.file.nunique(), "| max |rebuilt - stored| = %.2e | max |guarded - stored| = %.2e" % ((s8.rebuilt - s8.stored).abs().max(), (s8.guarded - s8.stored).abs().max())); s8.to_csv("results_audit_step8conformal.csv", index=False)"""),
("code", """# (3) sets computed inside the STEP8 and STEP9 notebooks
D = load_snu21("../../notebook_data/snu21"); comp = D["composition"]
print("SNU21 block folds (reference of the 8.3 and rung 3 distances): per fold min sd:", [round(float(comp[D["block_holdout"][:, r]].std(0).min()), 5) for r in range(5)], "any constant type:", any((comp[D["block_holdout"][:, r]].std(0) < 1e-6).any() for r in range(5)))
W = load_snu21_window("../../notebook_data/snu21"); ids = set(W["meta"][W["meta"].is_myeloid == 1].cell_id); m = D["meta"]; tc = comp[m.cell_id.isin(ids).values]
print("8.5b window, %d myeloid cells (reference of the composition distance): per-type sd min %.5f (%s), any constant type: %s" % (len(tc), tc.std(0).min(), TYPES[int(tc.std(0).argmin())], bool((tc.std(0) < 1e-6).any())))
ROOT = "../../notebook_data/patients/"; rows = []
for p in ["SNU18", "SNU21", "SNU25", "SNU33"]:
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); Y = np.load(ROOT + p + "/xenium_composition.npy")
    for r in range(5):
        h = m["block_holdout_rep%d" % r].values == 1; sd = Y[h].std(0); rows.append(dict(patient=p, fold=r, min_sd=float(sd.min()), min_sd_type=TYPES[int(sd.argmin())], constant_types=",".join(TYPES[k] for k in np.where(sd < 1e-6)[0])))
ap = pd.DataFrame(rows); print("\\nR3 per-patient block folds (reference of the R3 distances), folds with a constant type:"); print(ap[ap.constant_types != ""].to_string(index=False)); print("(all other folds have min sd >= %.5f)" % ap[ap.constant_types == ""].min_sd.min()); ap.to_csv("results_audit_r3_folds.csv", index=False)"""),
]
build("step9_audit_composition_scale.ipynb", cells)
