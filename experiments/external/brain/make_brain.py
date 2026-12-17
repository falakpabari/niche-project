import sys; sys.path.insert(0, "../../10_context"); sys.path.insert(0, "..")
from nbtools import build
lib = open("../ext_lib.py").read()
cells = [
("md", """# External dataset 2: Allen/Zhuang MERFISH mouse brain (control)

Four coronal sections, two per animal, at matched positions (Zhuang-ABCA-1 sections 078 and 092, animal 1, female; Zhuang-ABCA-2 sections 036 and 044, animal 2, male; matched on the section z coordinate within 0.12 mm; selection in `data/selection.json`, `data/sections_table.csv`). 1,122 genes; labels are the whole-brain taxonomy labels transferred to the cells (class, subclass, supertype, cluster); all cells keep their label (the `high_quality_transfer` flag is not used to drop cells). This dataset is the **control**: a tissue with stereotyped anatomy, where cross-animal transfer without any context is expected to be high.

**Choices (stated before the results).** Focal class: **microglia** (subclass `334 Microglia NN`; 1,390 to 1,619 cells per section), because microglia are annotated. Coarse neighbor types (10): Glut neuron, GABA neuron, other neuron (dopaminergic, serotonergic), astrocyte-ependymal, oligodendrocyte, OPC, endothelial, mural/VLMC, microglia, other immune/OEC. Floor: the mean composition of training cells of the same microglia `cluster`. Graph: Delaunay on all cells of a section, edge cap chosen per dataset as the smallest cap in the grid that keeps at least 97% of the Delaunay edges (reported below); coordinates in um. Everything else as in `ext_lib.py` (same definitions as the GBM pipeline). Validation set for early stopping: min(1000, 15% of the training cells, at least 100) because the within-section training sets are only about 1,100 cells. Cells with no labelled neighbor are dropped from training and scoring."""),
("code", lib),
("code", """import scipy.sparse as sp, os
D = "data/"; cells = pd.read_csv(D + "brain4_cells.csv"); rows_ = pd.read_csv(D + "brain4_count_rows.csv").cell_label.values; X = sp.load_npz(D + "brain4_counts.npz").tocsr(); genes = pd.read_csv(D + "genes.csv")
cells = cells.set_index("cell_label").loc[rows_].reset_index(); assert len(cells) == X.shape[0]; print("cells", len(cells), "genes", X.shape[1], "| sections:", cells.groupby("brain_section_label").size().to_dict())
tot = np.asarray(X.sum(1)).ravel(); Xn = np.log1p(sp.diags(1e4 / np.maximum(tot, 1)) @ X).tocsr()
def coarse(r):
    c, s = r["class"], r["subclass"]
    if "Glut" in c: return "Glut neuron"
    if "GABA" in c: return "GABA neuron"
    if "Dopa" in c or "Sero" in c: return "other neuron"
    if "Astro" in c: return "astrocyte-ependymal"
    if "OPC-Oligo" in c: return "OPC" if "OPC" in s else "oligodendrocyte"
    if "Vascular" in c: return "endothelial" if "Endo" in s else "mural/VLMC"
    if "Immune" in c: return "microglia" if "Microglia" in s else "other immune/OEC"
    return "other immune/OEC"
cells["coarse"] = [coarse(r) for r in cells[["class", "subclass"]].to_dict("records")]; TYPES = sorted(cells.coarse.unique()); K = len(TYPES); print(K, "coarse types:", TYPES)
print(pd.crosstab(cells.brain_section_label, cells.coarse).to_string()); mapping = cells.groupby(["class", "subclass"]).coarse.first().reset_index(); mapping.to_csv("brain_label_mapping.csv", index = False)
cells["code"] = cells.coarse.map({t: i for i, t in enumerate(TYPES)}); cells["xum"] = cells.x * 1000; cells["yum"] = cells.y * 1000"""),
("code", """SECS = ["Zhuang-ABCA-1.078", "Zhuang-ABCA-1.092", "Zhuang-ABCA-2.036", "Zhuang-ABCA-2.044"]; first = cells[cells.brain_section_label == SECS[0]]
cap, gridtab, deg_all = choose_cap(first[["xum", "yum"]].values); print("edge cap grid on", SECS[0], "(mean degree of the uncapped Delaunay graph %.2f):" % deg_all); print(gridtab.round(3).to_string(index = False)); print("chosen cap: %d um" % cap)
S = {}
for s in SECS:
    m = (cells.brain_section_label == s).values; c = cells[m]; focal = (c.subclass.str.contains("Microglia")).values
    S[s] = build_section(s, c[["xum", "yum"]].values, Xn[np.where(m)[0]].toarray().astype(np.float32), c.code.values, c.cluster.values, focal, K, cap); S[s]["animal"] = int(c.animal.iloc[0])
info = pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, (np.ndarray, list))} | dict(ceiling_mean = float(np.mean(d["ceil"])), ceilings = ", ".join("%.3f" % x for x in d["ceil"])) for d in S.values()]); info.to_csv("brain_section_info.csv", index = False); print(info.round(3).to_string(index = False))"""),
("code", """rows = []
for s in SECS: rows += run_within(S[s])
within = pd.DataFrame(rows); within.to_csv("results_brain_within.csv", index = False)"""),
("code", """groups = {"animal 1": [S[s] for s in SECS if S[s]["animal"] == 1], "animal 2": [S[s] for s in SECS if S[s]["animal"] == 2]}
lo = pd.DataFrame(run_loso(groups, "LOSO DM", False)); lc = pd.DataFrame(run_loso(groups, "LOSO DM + oracle context", True)); res = pd.concat([within, lo, lc]); res.to_csv("results_brain_all.csv", index = False)"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 200)
g = res.groupby(["setting", "model", "sample"])[["fraction", "spearman"]].mean().reset_index(); piv = g.pivot_table(index = "sample", columns = ["setting", "model"], values = "fraction").round(3); print("fraction of the section's own ceiling, mean of five repeats:"); print(piv.to_string()); print()
print("Spearman:"); print(g.pivot_table(index = "sample", columns = ["setting", "model"], values = "spearman").round(3).to_string()); print()
sd = res.groupby(["setting", "model", "sample"]).fraction.std().unstack("sample"); print("sd over repeats:"); print(sd.round(3).to_string()); print("largest mean fraction over all settings: %.3f; largest single repeat: %.3f" % (g.fraction.max(), res.fraction.max()))
secs = SECS; x = np.arange(len(secs)); w = 0.2; fig, ax = plt.subplots(figsize = (8.5, 4.2))
for i, (lab, st, mo, col) in enumerate([("within section, DM", "within sample", "DM head", "#08519c"), ("leave one animal out, DM", "LOSO DM", "DM head", "#b5651d"), ("leave one animal out, DM + oracle context", "LOSO DM + oracle context", "DM head", "#2a9d5c")]):
    ax.bar(x + (i - 1) * w, [g[(g.setting == st) & (g.model == mo) & (g["sample"] == s)].fraction.iloc[0] for s in secs], w, label = lab, color = col)
for j, s in enumerate(secs): ax.hlines(g[(g.setting == "within sample") & (g.model == "kNN regression") & (g["sample"] == s)].fraction.iloc[0], j - 1.5 * w, j + 1.5 * w, colors = "k", linestyles = "--", linewidth = 1, label = "within section, kNN" if j == 0 else None)
ax.axhline(0, color = "k", linewidth = 0.6); ax.set_xticks(x); ax.set_xticklabels([s.replace("Zhuang-", "") for s in secs]); ax.set_ylabel("fraction of the section's block ceiling"); ax.legend(fontsize = 8, frameon = False, loc = "lower center", ncol = 2, bbox_to_anchor = (0.5, -0.35)); ax.spines[["top", "right"]].set_visible(False); ax.set_title("Mouse brain MERFISH, microglia as the focal class"); plt.tight_layout(); plt.savefig("brain_summary.png", dpi = 160); plt.show()"""),
]
build("brain_pipeline.ipynb", cells)
