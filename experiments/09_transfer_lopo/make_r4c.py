from nbtools import build
cells = [
("md", """# STEP 9 R4c: scRNA label-shift correction toward the tissue prior

R4b corrected the aligned scRNA predictions to the patient's **scRNA** type frequencies (dissociation-biased). R4c corrects them to the matched patient's **Xenium** type frequencies (share of each type among the labeled cells of the patient's Xenium sections, the tissue prior), with the same one-factor-per-type correction and renormalization. Within-subtype distance (STEP6 definition, sd units, all Xenium myeloid cells of the patient as reference) for uncorrected, R4b and R4c, all four patients. The Xenium frequencies come from the labels of the same cells whose compositions form the reference, which is the tissue prior this correction is allowed to use."""),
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
    t_sc = np.maximum(cnt / cnt.sum(), 1e-3); t_sc /= t_sc.sum()
    xc = np.array([TF["xenium"][p][t] for t in TYPES], float); t_x = xc / xc.sum(); t_xf = np.maximum(t_x, 1e-3); t_xf /= t_xf.sum()
    w_s = ipf(pred, t_sc); w_x = ipf(pred, t_xf)
    for name, pr in [("uncorrected", pred), ("R4b: scRNA frequencies", apply_w(pred, w_s)), ("R4c: Xenium frequencies (tissue prior)", apply_w(pred, w_x))]:
        a, b = agree(pr, ref, sub_s, sub_x); rows.append(dict(patient=p, model=name, w1_all_cells=a, w1_within_matched_subtypes=b))
    fac.append(dict(patient=p, max_abs_log_factor_R4b=float(np.abs(np.log(w_s)).max()), max_abs_log_factor_R4c=float(np.abs(np.log(w_x)).max()), **{"mean_pred_" + t: pred.mean(0)[j] for j, t in enumerate(TYPES)}, **{"xenium_freq_" + t: t_x[j] for j, t in enumerate(TYPES)}))
res = pd.DataFrame(rows); res.to_csv("results_r4c_scrna_labelshift.csv", index=False); pd.DataFrame(fac).to_csv("results_r4c_factors.csv", index=False)
pd.set_option("display.width", 220)
t = res.pivot(index="patient", columns="model", values="w1_within_matched_subtypes")[["uncorrected", "R4b: scRNA frequencies", "R4c: Xenium frequencies (tissue prior)"]]
print("within-matched-subtype distance (sd units):"); print(t.round(3).to_string()); print()
a = res.pivot(index="patient", columns="model", values="w1_all_cells")[["uncorrected", "R4b: scRNA frequencies", "R4c: Xenium frequencies (tissue prior)"]]; print("all-cell distance (sd units):"); print(a.round(3).to_string()); print()
f = pd.DataFrame(fac).set_index("patient"); print("largest absolute log factor:"); print(f[["max_abs_log_factor_R4b", "max_abs_log_factor_R4c"]].round(2).to_string())
print("mean predicted neoplastic share vs Xenium frequency:"); print(f[["mean_pred_neoplastic", "xenium_freq_neoplastic", "mean_pred_myeloid", "xenium_freq_myeloid"]].round(3).to_string())"""),
]
build("step9_r4c_scrna_tissue_prior.ipynb", cells)
