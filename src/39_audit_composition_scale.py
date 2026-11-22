"""Audit (STEP9): every place that divides by a per-composition-type standard deviation, checked against constant or near-constant columns; no model training.
For each reference or training set (step10, step8 conformal, and the training sets of 21/26/30/31/18/20) lists the smallest per-type s.d. and whether any is below 1e-6 or 1e-3.
Writes results/audit_composition_scale.json. Usage: PYTHONPATH=src python 39_audit_composition_scale.py"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; tab = ctx["tab"]; Zc = ctx["Z"][f"{ctx['MODE']}__delaunay_50"]; types = [t for t in ctx["types"] if t != "unlabeled"]
PAT = {"SNU18": ["S6"], "SNU21": ["SNU21"], "SNU25": ["S1", "S2", "S5", "S34"], "SNU33": ["SNU33"]}
def sec(s):
    sel = np.where(tab.section.values == s)[0]; return Zc[sel].astype(np.float64), tab.iloc[sel][["x", "y"]].to_numpy()
C = {s: sec(s) for p in PAT.values() for s in p}
def stat(Y):
    sd = Y.std(0); j = int(np.argmin(sd)); return dict(sd_per_type=[float(x) for x in sd], n=int(len(Y)), min_sd=float(sd[j]), min_sd_type=types[j], n_types_sd_lt_1e6=int((sd < 1e-6).sum()), n_types_sd_lt_1e3=int((sd < 1e-3).sum()), constant_types=[types[k] for k in np.where(sd < 1e-6)[0]])
out = {"population": {}, "step10_reference": {}, "step8_conformal_reference": {}, "training_sets": {}}
for p, ss in PAT.items():
    Y = np.vstack([C[s][0] for s in ss]); out["population"][p] = dict(stat(Y), nonzero_cells_per_type={t: int((Y[:, j] > 0).sum()) for j, t in enumerate(types)})
# ---- step10 (26_scrna_shift_eval.py)
Y21, xy21 = C["SNU21"]
for rep in range(5):
    held = holdout_random(xy21, rep, H); out["step10_reference"][f"SNU21 random holdout rep {rep}"] = stat(Y21[held])
rng0 = np.random.default_rng(0)
for p in ["SNU18", "SNU21", "SNU25", "SNU33"]:
    if p == "SNU21": continue                                                                   # the truth patient is skipped before the draw
    Xp = np.vstack([C[s][0] for s in PAT[p]]); k = rng0.choice(len(Xp), min(8000, len(Xp)), replace=False); out["step10_reference"][f"{p} 8000-cell sample"] = stat(Xp[k])
# ---- step8 conformal (18_conformal_outlier.py): test-patient samples
for test in PAT:
    others = [q for q in PAT if q != test]
    for rep in range(5):
        rng = np.random.default_rng(1000 + rep); ntr = nca = 0
        for q in others:
            for s in PAT[q]:
                Y, xy = C[s]; held = holdout_block(xy, rep, H); ntr += int((~held).sum()); nca += int(held.sum())
        rng.choice(ntr, min(40000, ntr), replace=False); rng.choice(nca, min(15000, nca), replace=False)
        Yt = np.vstack([C[s][0] for s in PAT[test]]); s3 = rng.choice(len(Yt), min(8000, len(Yt)), replace=False); out["step8_conformal_reference"][f"test {test} rep {rep}"] = stat(Yt[s3])
# ---- training sets whose per-type s.d. standardizes the targets (21, 26, 30, 31: SNU21 and the per-patient runs; 20: SNU25 S34; 18: pooled other patients)
for p, s in [("SNU21", "SNU21"), ("SNU18", "S6"), ("SNU25", "S34"), ("SNU33", "SNU33")]:
    Y, xy = C[s]
    for regime in ["block", "random"]:
        for rep in range(5):
            held = holdout_block(xy, rep, H) if regime == "block" else holdout_random(xy, rep, H); out["training_sets"][f"{p} ({s}) {regime} rep {rep}"] = stat(Y[~held])
for test in PAT:
    others = [q for q in PAT if q != test]; Ytr = []
    for rep in range(5):
        rng = np.random.default_rng(1000 + rep); parts = []
        for q in others:
            for s in PAT[q]:
                Y, xy = C[s]; held = holdout_block(xy, rep, H); parts.append(Y[~held])
        Yall = np.vstack(parts); s1 = rng.choice(len(Yall), min(40000, len(Yall)), replace=False); out["training_sets"][f"step8 conformal training, test {test} rep {rep}"] = stat(Yall[s1])
json.dump(out, open(P(cfg, "results", "audit_composition_scale.json"), "w"), indent=1)
def flag(d): return [(k, v["min_sd_type"], round(v["min_sd"], 6)) for k, v in d.items() if v["n_types_sd_lt_1e6"] > 0]
for k in ["step10_reference", "step8_conformal_reference", "training_sets"]:
    mn = min(out[k].values(), key=lambda v: v["min_sd"]); print(k, "sets", len(out[k]), "| sets with a constant type (sd < 1e-6):", flag(out[k]), "| overall smallest sd:", mn["min_sd_type"], round(mn["min_sd"], 6))
print("population:", {p: (v["min_sd_type"], round(v["min_sd"], 5), v["nonzero_cells_per_type"]["OPC"]) for p, v in out["population"].items()})
print("AUDIT done")
