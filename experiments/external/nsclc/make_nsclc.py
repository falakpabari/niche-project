import sys; sys.path.insert(0, "../../10_context"); sys.path.insert(0, "..")
from nbtools import build
lib = open("../ext_lib.py").read()
cells = [
("md", """# External dataset 1: CosMx NSCLC (He et al. 2022)

Eight FFPE slides from five patients (Lung5 replicates 1 to 3, Lung6, Lung9 replicates 1 and 2, Lung12, Lung13; 960-gene panel), streamed from the public NanoString bucket and reduced to counts, centroids (global pixel x 0.18 um) and the authors' labels (`cell_type`, `niche` from the Giotto object they released; about 5% of cells carry no label and stay in the graph as 'unlabeled'). Leave-one-sample-out here means leave one **patient** out (the three Lung5 slides and the two Lung9 slides are held out together).

**Choices (stated before the results).** Focal class: **myeloid** = macrophage, monocyte, mDC and pDC of the authors' labels (neutrophils are a separate neighbor type because they are numerous and not tissue myeloid cells in the GBM sense; mast cells too). Coarse neighbor types (9): tumor (all five patient-specific tumor clusters), epithelial, fibroblast, endothelial, myeloid, neutrophil, mast, T/NK (CD4 naive and memory, CD8 naive and memory, Treg, NK), B/plasma (B-cell, plasmablast); mapping in `nsclc_label_mapping.csv`. Floor: mean composition of training cells of the same fine label (macrophage, monocyte, mDC, pDC). Graph, ceiling, holdout, models and the oracle context exactly as in `ext_lib.py` (same definitions as the GBM pipeline); the edge cap is chosen per dataset (smallest cap that keeps 97% of the Delaunay edges). Validation set: min(1000, 15% of training cells, at least 100). Cells with no labelled neighbor are dropped from training and scoring."""),
("code", lib),
("code", """import scipy.sparse as sp, os, glob
SAMPLES = ["Lung5_Rep1", "Lung5_Rep2", "Lung5_Rep3", "Lung6", "Lung9_Rep1", "Lung9_Rep2", "Lung12", "Lung13"]
def coarse(t):
    if t.startswith("tumor"): return "tumor"
    return {"epithelial": "epithelial", "fibroblast": "fibroblast", "endothelial": "endothelial", "macrophage": "myeloid", "monocyte": "myeloid", "mDC": "myeloid", "pDC": "myeloid", "neutrophil": "neutrophil", "mast": "mast", "B-cell": "B/plasma", "plasmablast": "B/plasma"}.get(t, "T/NK" if (t.startswith("T ") or t in ("Treg", "NK")) else None)
TYPES = ["B/plasma", "T/NK", "endothelial", "epithelial", "fibroblast", "mast", "myeloid", "neutrophil", "tumor"]; K = len(TYPES); FOCAL = ("macrophage", "monocyte", "mDC", "pDC")
D = {}
for s in SAMPLES:
    obs = pd.read_csv("data/%s/obs.csv" % s); Xc = sp.load_npz("data/%s/counts.npz" % s).tocsr().astype(np.float32); tot = np.asarray(Xc.sum(1)).ravel(); D[s] = dict(obs = obs, Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ Xc).tocsr())
    print(s, "cells", len(obs), "patient", obs.patient.iloc[0], "| unlabeled %.1f%% | focal %d" % (100 * (obs.cell_type == "unlabeled").mean(), obs.cell_type.isin(FOCAL).sum()), flush = True)
allobs = pd.concat([d["obs"] for d in D.values()]); mapping = pd.DataFrame(dict(cell_type = sorted(allobs.cell_type.unique()))); mapping["coarse"] = [coarse(t) if t != "unlabeled" else "unlabeled (kept in graph, not counted)" for t in mapping.cell_type]; mapping.to_csv("nsclc_label_mapping.csv", index = False); print(mapping.to_string(index = False))
print(pd.crosstab(allobs["sample"], allobs.cell_type.map(lambda t: coarse(t) or "unlabeled")).to_string())"""),
("code", """first = D[SAMPLES[0]]["obs"]; cap, gridtab, deg_all = choose_cap(first[["x_um", "y_um"]].values); print("edge cap grid on", SAMPLES[0], "(mean degree of the uncapped Delaunay graph %.2f):" % deg_all); print(gridtab.round(3).to_string(index = False)); print("chosen cap: %d um" % cap)
S = {}
for s in SAMPLES:
    o = D[s]["obs"]; code = np.array([TYPES.index(coarse(t)) if t != "unlabeled" and coarse(t) else -1 for t in o.cell_type]); focal = o.cell_type.isin(FOCAL).values
    S[s] = build_section(s, o[["x_um", "y_um"]].values, D[s]["Xn"], code, o.cell_type.values, focal, K, cap); S[s]["patient"] = o.patient.iloc[0]; print("built", s, flush = True)
info = pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, (np.ndarray, list))} | dict(ceiling_mean = float(np.mean(d["ceil"])), ceilings = ", ".join("%.3f" % x for x in d["ceil"])) for d in S.values()]); info.to_csv("nsclc_section_info.csv", index = False); print(info.round(3).to_string(index = False))"""),
("code", """rows = []
for s in SAMPLES: rows += run_within(S[s])
within = pd.DataFrame(rows); within.to_csv("results_nsclc_within.csv", index = False)"""),
("code", """pats = sorted(set(d["patient"] for d in S.values())); groups = {p: [S[s] for s in SAMPLES if S[s]["patient"] == p] for p in pats}; print({p: [x["name"] for x in v] for p, v in groups.items()})
lo = pd.DataFrame(run_loso(groups, "LOSO DM", False)); lc = pd.DataFrame(run_loso(groups, "LOSO DM + oracle context", True)); res = pd.concat([within, lo, lc]); res.to_csv("results_nsclc_all.csv", index = False)"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 220)
g = res.groupby(["setting", "model", "sample"])[["fraction", "spearman"]].mean().reset_index(); piv = g.pivot_table(index = "sample", columns = ["setting", "model"], values = "fraction").round(3); print("fraction of the section's own ceiling, mean of five repeats:"); print(piv.to_string()); print()
print("Spearman:"); print(g.pivot_table(index = "sample", columns = ["setting", "model"], values = "spearman").round(3).to_string()); print()
sd = res.groupby(["setting", "model", "sample"]).fraction.std().unstack("sample"); print("sd over repeats:"); print(sd.round(3).to_string()); print("largest mean fraction over all settings: %.3f; largest single repeat: %.3f" % (g.fraction.max(), res.fraction.max()))
secs = SAMPLES; x = np.arange(len(secs)); w = 0.2; fig, ax = plt.subplots(figsize = (11, 4.4))
for i, (lab, st, mo, col) in enumerate([("within slide, DM", "within sample", "DM head", "#08519c"), ("leave one patient out, DM", "LOSO DM", "DM head", "#b5651d"), ("leave one patient out, DM + oracle context", "LOSO DM + oracle context", "DM head", "#2a9d5c")]):
    ax.bar(x + (i - 1) * w, [g[(g.setting == st) & (g.model == mo) & (g["sample"] == s)].fraction.iloc[0] for s in secs], w, label = lab, color = col)
for j, s in enumerate(secs): ax.hlines(g[(g.setting == "within sample") & (g.model == "kNN regression") & (g["sample"] == s)].fraction.iloc[0], j - 1.5 * w, j + 1.5 * w, colors = "k", linestyles = "--", linewidth = 1, label = "within slide, kNN" if j == 0 else None)
ax.axhline(0, color = "k", linewidth = 0.6); ax.set_xticks(x); ax.set_xticklabels(secs, rotation = 20); ax.set_ylabel("fraction of the slide's block ceiling"); ax.legend(fontsize = 8, frameon = False, loc = "lower center", ncol = 4, bbox_to_anchor = (0.5, -0.4)); ax.spines[["top", "right"]].set_visible(False); ax.set_title("CosMx NSCLC, myeloid cells as the focal class"); plt.tight_layout(); plt.savefig("nsclc_summary.png", dpi = 160); plt.show()"""),
]
build("nsclc_pipeline.ipynb", cells)
