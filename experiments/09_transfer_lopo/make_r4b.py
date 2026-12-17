from nbtools import build
cells = [
("md", """# STEP 9 R4b: label-shift correction on scRNA

The same correction as R4, applied to the scRNA predictions of the aligned DM + MMD model of R3 (mean of the five fold models): one multiplicative factor per composition type so that the mean predicted composition over the patient's scRNA myeloid cells equals the patient's **scRNA cell-type frequencies** (share of each type among all of the patient's scRNA cells in the UCSC metadata, Major.celltype mapped to the 11 types: microglia; macrophage, monocyte, DC and granulocyte to myeloid; tumor cell to neoplastic; oligodendrocyte; lymphocyte to lymphoid; stromal cell to fibroblast; endothelial). Then the within-subtype distance between the predicted scRNA compositions and the patient's Xenium compositions (all Xenium myeloid cells of the patient, STEP6 definition) before and after.

**Caveat.** scRNA frequencies are dissociation-biased: astrocytes, neurons, OPC and pericytes are absent from these scRNA labels, and tumor and microglia shares reflect tissue dissociation and the subset that was kept, not the tissue. A type with zero scRNA frequency would be forced to zero, so zero targets are floored at 0.001 (then renormalized). The correction is therefore a statement about what happens if the dissociated frequencies were trusted, not a recommended step."""),
("code", """import json
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
ROOT = "../../notebook_data/patients/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
norm = lambda s: str(s).strip().lower().replace("granulocytes", "granulocyte")
TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
MAP = {"microglia": "microglia", "macrophage": "myeloid", "monocyte": "myeloid", "DC": "myeloid", "granulocyte": "myeloid", "tumor cell": "neoplastic", "oligodendrocyte": "oligodendrocyte", "lymphocyte": "lymphoid", "stromal cell": "fibroblast", "endothelial": "endothelial"}

def ipf(pred, target, iters=5000, tol=1e-10):
    w = np.ones(pred.shape[1])
    for _ in range(iters):
        c = pred * w; c = c / c.sum(1, keepdims=True); m = c.mean(0)
        if np.abs(m - target).max() < tol: break
        w = w * target / np.maximum(m, 1e-12)
    return w

def apply_w(pred, w):
    c = pred * w; return c / c.sum(1, keepdims=True)

def agree(pred, ref, sub_p, sub_r):
    sd = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd[j] > 1e-6]            # composition types that are constant in the reference have no scale and are left out
    all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in dims])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]
    w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in dims] for t in ts])
    return float(all_cells), float((w[:, None] * per).sum(0).mean())
"""),
("code", """rows, fac = [], []
for p in PATS:
    c = np.load("cache_r3_%s.npz" % p, allow_pickle=True); pred = c["pred_aligned"]; sub_s = c["subtype"]
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); sub_x = np.array([norm(s) for s in m.subtype]); ref = np.load(ROOT + p + "/xenium_composition.npy")
    seen = TF["scrna_labels_seen"][p]; cnt = np.zeros(len(TYPES))
    for lab, k in seen.items(): cnt[TYPES.index(MAP[lab])] += k
    target = cnt / cnt.sum(); target_floor = np.maximum(target, 1e-3); target_floor /= target_floor.sum()
    w = ipf(pred, target_floor); corr = apply_w(pred, w)
    for name, pr in [("uncorrected", pred), ("label-shift corrected (scRNA frequencies)", corr)]:
        a, b = agree(pr, ref, sub_s, sub_x); rows.append(dict(patient=p, model=name, w1_all_cells=a, w1_within_matched_subtypes=b))
    fac.append(dict(patient=p, **{"mean_pred_" + t: pred.mean(0)[j] for j, t in enumerate(TYPES)}, **{"target_" + t: target[j] for j, t in enumerate(TYPES)}, max_abs_log_factor=float(np.abs(np.log(w)).max())))
res = pd.DataFrame(rows); res.to_csv("results_r4b_scrna_labelshift.csv", index=False); pd.DataFrame(fac).to_csv("results_r4b_factors.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False)); print()
t = res.pivot(index="patient", columns="model", values="w1_within_matched_subtypes"); t["change"] = t["label-shift corrected (scRNA frequencies)"] - t["uncorrected"]; print("within-subtype distance (sd units):"); print(t.round(3).to_string()); print()
f = pd.DataFrame(fac).set_index("patient"); print("mean predicted share vs scRNA frequency (neoplastic, microglia, myeloid, oligodendrocyte), and the largest absolute log factor:")
print(f[[c for c in f.columns if c.endswith(("neoplastic", "microglia", "myeloid", "oligodendrocyte"))] + ["max_abs_log_factor"]].round(3).to_string())"""),
]
build("step9_r4b_scrna_labelshift.ipynb", cells)
