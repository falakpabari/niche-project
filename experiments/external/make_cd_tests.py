import sys; sys.path.insert(0, "../10_context")
from nbtools import build
cells = [
("md", """# External datasets, tests (c) and (d)

Run because pooled within-patient training did not lift the DM head by 15 points (see `comparability_pooled_js.ipynb`). Both tests report the **split-half ceiling** and the **DM head** (within slide and leave-one-patient/animal-out, five repeats, the same folds and rules as `ext_lib.py`):

* **(c) second focal class**, same coarse neighbor types: NSCLC fibroblasts; brain the most abundant neuron subclass present in all four sections (chosen by the smallest per-section count, so every section has enough cells). Ceiling and DM of the focal class change; the neighbor-type set does not.
* **(d) the authors' full label set as the composition target**, same focal class as before (myeloid, microglia): NSCLC all 22 author labels (the five tumor clusters are patient-specific labels); brain the 34 class labels of the taxonomy (338 subclasses would be far more outputs than the roughly 1,100 microglia per section can support). The DM head then predicts a 22- or 34-type composition.

No oracle context here (rings are not computed)."""),
("code", """import sys; sys.path.insert(0, ".."); import os, scipy.sparse as sp
from ext_lib import *
from sections import _nsclc_coarse, _brain_coarse
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
# ---- brain raw
D = "brain/data/"; cells = pd.read_csv(D + "brain4_cells.csv"); rows_ = pd.read_csv(D + "brain4_count_rows.csv").cell_label.values; Xb = sp.load_npz(D + "brain4_counts.npz").tocsr(); cells = cells.set_index("cell_label").loc[rows_].reset_index(); totb = np.asarray(Xb.sum(1)).ravel(); Xbn = np.log1p(sp.diags(1e4 / np.maximum(totb, 1)) @ Xb).tocsr()
cells["coarse"] = [_brain_coarse(r) for r in cells[["class", "subclass"]].to_dict("records")]; TB = sorted(cells.coarse.unique()); cells["xum"] = cells.x * 1000; cells["yum"] = cells.y * 1000; BS = ["Zhuang-ABCA-1.078", "Zhuang-ABCA-1.092", "Zhuang-ABCA-2.036", "Zhuang-ABCA-2.044"]
neur = cells[cells["class"].str.contains("Glut|GABA")]; cnt = neur.groupby(["subclass", "brain_section_label"]).size().unstack(fill_value = 0); cnt["min"] = cnt[BS].min(1); second = cnt.sort_values("min", ascending = False).index[0]; print("brain second focal class:", second, cnt.loc[second, BS].to_dict())
brain_cap = 75
def brain_sections(code_col, K, focal_fn, fine_col, cap = brain_cap):
    S = {}
    for s in BS:
        m = (cells.brain_section_label == s).values; c = cells[m]; S[s] = build_section(s, c[["xum", "yum"]].values, Xbn[np.where(m)[0]], c[code_col].values, c[fine_col].values, focal_fn(c), K, cap, with_rings = False); S[s]["group"] = "animal %d" % c.animal.iloc[0]
    return S
cells["code_coarse"] = cells.coarse.map({t: i for i, t in enumerate(TB)}); cls = sorted(cells["class"].unique()); cells["code_class"] = cells["class"].map({t: i for i, t in enumerate(cls)})
VAR = {}
VAR[("brain", "baseline: microglia, 10 coarse types")] = brain_sections("code_coarse", len(TB), lambda c: c.subclass.str.contains("Microglia").values, "cluster")
VAR[("brain", "(c) second focal class: " + second)] = brain_sections("code_coarse", len(TB), lambda c: (c.subclass == second).values, "cluster")
VAR[("brain", "(d) microglia, %d class labels as the target" % len(cls))] = brain_sections("code_class", len(cls), lambda c: c.subclass.str.contains("Microglia").values, "cluster")
# ---- NSCLC raw
SAMPLES = ["Lung5_Rep1", "Lung5_Rep2", "Lung5_Rep3", "Lung6", "Lung9_Rep1", "Lung9_Rep2", "Lung12", "Lung13"]; TN = ["B/plasma", "T/NK", "endothelial", "epithelial", "fibroblast", "mast", "myeloid", "neutrophil", "tumor"]; DN = "nsclc/data/"; OB, XN = {}, {}
for s in SAMPLES:
    OB[s] = pd.read_csv(DN + s + "/obs.csv"); Xc = sp.load_npz(DN + s + "/counts.npz").tocsr().astype(np.float32); XN[s] = np.log1p(sp.diags(1e4 / np.maximum(np.asarray(Xc.sum(1)).ravel(), 1)) @ Xc).tocsr()
alltypes = sorted(set(t for o in OB.values() for t in o.cell_type.unique()) - {"unlabeled"}); print("NSCLC full label set:", len(alltypes), alltypes)
def nsclc_sections(code_fn, K, focal_fn, cap = 40):
    S = {}
    for s in SAMPLES: o = OB[s]; S[s] = build_section(s, o[["x_um", "y_um"]].values, XN[s], code_fn(o), o.cell_type.values, focal_fn(o), K, cap, with_rings = False); S[s]["group"] = o.patient.iloc[0]
    return S
cc = lambda o: np.array([TN.index(_nsclc_coarse(t)) if t != "unlabeled" and _nsclc_coarse(t) else -1 for t in o.cell_type]); cf = lambda o: np.array([alltypes.index(t) if t != "unlabeled" else -1 for t in o.cell_type])
VAR[("nsclc", "baseline: myeloid, 9 coarse types")] = nsclc_sections(cc, len(TN), lambda o: o.cell_type.isin(("macrophage", "monocyte", "mDC", "pDC")).values)
VAR[("nsclc", "(c) second focal class: fibroblast")] = nsclc_sections(cc, len(TN), lambda o: (o.cell_type == "fibroblast").values)
VAR[("nsclc", "(d) myeloid, %d author labels as the target" % len(alltypes))] = nsclc_sections(cf, len(alltypes), lambda o: o.cell_type.isin(("macrophage", "monocyte", "mDC", "pDC")).values)
info = pd.DataFrame([dict(dataset = k[0], variant = k[1], slide = s, focal_cells = v["n_focal"], mean_degree = v["mean_degree"], mean_labelled_neighbors = v["mean_labelled_neighbors"], ceiling_mean = float(np.mean(v["ceil"]))) for k, S in VAR.items() for s, v in S.items()]); info.to_csv("cd_tests_ceilings.csv", index = False); print(info.round(3).to_string(index = False))"""),
("code", """allrows = []
for (ds, var), S in VAR.items():
    names = list(S); groups = {}
    for s in names: groups.setdefault(S[s]["group"], []).append(S[s])
    rows = []
    for s in names: rows += [r for r in run_within(S[s]) if r["model"] == "DM head"]
    lo = run_loso(groups, "LOSO DM", False); res = pd.DataFrame(rows + lo); res["dataset"] = ds; res["variant"] = var; allrows.append(res); pd.concat(allrows).to_csv("results_cd_tests.csv", index = False)"""),
("code", """R = pd.concat(allrows); g = R.groupby(["dataset", "variant", "setting", "sample"])[["fraction", "spearman"]].mean().reset_index()
T = g.groupby(["dataset", "variant", "setting"])[["fraction", "spearman"]].mean().unstack("setting"); T.columns = ["%s %s" % (b, a) for a, b in T.columns]; C = info.groupby(["dataset", "variant"])[["focal_cells", "ceiling_mean"]].mean(); T = C.join(T); T.to_csv("results_cd_tests_table.csv"); print(T.round(3).to_string()); print()
print(g.pivot_table(index = ["dataset", "variant", "sample"], columns = "setting", values = "fraction").round(3).to_string())"""),
]
build("cd_tests.ipynb", cells)
