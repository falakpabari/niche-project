"""Build Pabari_BMCS4480_Final.pptx (and the PDF) from existing results. Run from final_report/slides/ after experiments/10_context/make_sim_slide_fig.py."""
import json, re, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
R = "../.."; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]; REG = {}
def reg(tok, src): REG.setdefault(tok, set()).add(src); return tok
def pc(x, src): return reg(("%.0f%%" % (100 * x)).replace("-0%", "0%"), src)
def pcn(x, src): return reg("%.0f" % (100 * x), src)                  # percent without the sign, for "77 / 85 / 79 / 76"
def d2(x, src): return reg("%.2f" % x, src)
def d3(x, src): return reg("%.3f" % x, src)
slash = lambda v, s: " / ".join(pcn(x, s) for x in v)
# ------------------------------------------------------------------ numbers
S1 = "experiments/09_transfer_lopo/results_r1_lopo.csv"; r1 = pd.read_csv(f"{R}/{S1}").groupby(["unseen", "model"]).fraction.mean(); dm_w = [r1[(p, "DM, within patient")] for p in PATS]; dm_l = [r1[(p, "DM, leave-one-patient-out (pooled scaling)")] for p in PATS]
bt = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_baselines_table.csv").set_index("method"); S_bt = "experiments/09_transfer_lopo/results_baselines_table.csv"
m1 = pd.read_csv(f"{R}/experiments/10_context/results_m1_table.csv"); m1b = m1[(m1.regime == "block") & (m1.n == "all")].iloc[0]; m1n = m1[(m1.regime == "block") & (m1.n == "1000")].iloc[0]; S_m1 = "experiments/10_context/results_m1_table.csv"
fl8 = pd.read_csv(f"{R}/experiments/08_supervision/results_8_1_floor.csv"); fl8 = fl8[fl8.regime == "block"].fraction.mean()
ceil1 = json.load(open(f"{R}/notebook_data/patients/SNU21/ceiling.json"))["composition"]["block"]["mean"]; OT = 0.243 / ceil1
j9 = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_9_1_joint.csv"); bound = j9[(j9.variant == "pca") & (j9.regime == "block")].fraction_rescaled_upper_bound.mean(); lc = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_9_2_learning_curve.csv"); lc = lc[lc.method == "paired"].groupby("n").fraction.mean(); eq_n = int(round(200 * (1000 / 200) ** ((bound - lc[200]) / (lc[1000] - lc[200])), -2))
g1 = pd.read_csv(f"{R}/experiments/10_context/results_g1.csv"); g1w = g1[(g1.setting == "within") & (g1.ot == "unbalanced") & (g1.stage == "gcn")].groupby("patient").fraction.mean(); g1_within = [g1w[p] for p in PATS]
g0b = pd.read_csv(f"{R}/experiments/10_context/results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen").lopo; g0b = [g0b[p] for p in PATS]
g0c = pd.read_csv(f"{R}/experiments/10_context/results_g0c_table.csv").set_index("unseen"); g0c_i = [g0c.loc[p, "(i) predicted rings"] for p in PATS]
g0d = pd.read_csv(f"{R}/experiments/10_context/results_g0d_table.csv").set_index("unseen"); g0d3 = g0d.loc["SNU18", "G0d 3% labelled"]; g0d10 = [g0d.loc[p, "G0d 10% labelled"] for p in PATS]
c3 = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_c3_table.csv").set_index("unseen"); c3_s = [c3.loc[p, "LOPO + shift from 200 cells"] for p in PATS]; c3_a = [c3.loc[p, "LOPO + affine from 200 cells"] for p in PATS]
sim = pd.read_csv(f"{R}/experiments/10_context/results_patient_similarity.csv", index_col = 0); aucs = list(sim.domain_AUC_PCs) + list(sim.domain_AUC_DM_hidden)
inv = pd.read_csv(f"{R}/experiments/10_context/results_inverted_table.csv"); rd_l = [inv[(inv.setting == "leave one patient out") & (inv.patient == p) & (inv.model == "ridge x to c (direct)")].fraction.iloc[0] for p in PATS]
sub = pd.read_csv(f"{R}/experiments/10_context/results_subtype_embedding_table.csv"); sub_l = [sub[(sub.setting == "leave one patient out") & (sub.patient == p)]["fraction with subtype embedding"].iloc[0] for p in PATS]
fl = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_r3p_flags.csv").groupby("lam")[["flag_heldout_xenium", "flag_scrna"]].mean(); dist = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_r3p_distance.csv").groupby("lam")[["w1_all_cells", "w1_within_matched_subtypes"]].mean(); bd = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_r3p_subtype_breakdown.csv"); absent = bd[(bd.xenium_cells_train < 20) & (bd.n_cells >= 15)]
gb = pd.read_csv(f"{R}/experiments/external/results_gbm_per_patient.csv", index_col = 0); PTN = pd.read_csv(f"{R}/experiments/external/results_nsclc_pooled_table.csv", index_col = 0); PTB = pd.read_csv(f"{R}/experiments/external/results_brain_pooled_table.csv", index_col = 0); jsd = pd.read_csv(f"{R}/experiments/external/ring_js_dataset_summary.csv", index_col = 0)
T8 = [["GBM (4 patients)", pc(gb["within slide DM (mean of slides)"].mean(), "experiments/external/results_gbm_per_patient.csv"), pc(gb["LOPO DM"].mean(), "experiments/external/results_gbm_per_patient.csv"), pc(gb["LOPO DM + oracle context"].mean(), "experiments/external/results_gbm_per_patient.csv"), d3(jsd.loc["GBM"].iloc[0], "experiments/external/ring_js_dataset_summary.csv")],
      ["Lung CosMx (5 patients)", pc(PTN["within slide DM (mean of slides)"].mean(), "experiments/external/results_nsclc_pooled_table.csv"), pc(PTN["LOPO DM"].mean(), "experiments/external/results_nsclc_pooled_table.csv"), pc(PTN["LOPO DM + oracle context"].mean(), "experiments/external/results_nsclc_pooled_table.csv"), d3(jsd.loc["nsclc"].iloc[0], "experiments/external/ring_js_dataset_summary.csv")],
      ["Mouse brain (2 animals)", pc(PTB["within slide DM (mean of slides)"].mean(), "experiments/external/results_brain_pooled_table.csv"), pc(PTB["LOPO DM"].mean(), "experiments/external/results_brain_pooled_table.csv"), pc(PTB["LOPO DM + oracle context"].mean(), "experiments/external/results_brain_pooled_table.csv"), d3(jsd.loc["brain"].iloc[0], "experiments/external/ring_js_dataset_summary.csv")]]
# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"}); INK = "#222222"; TC = {"tumor": "#c0392b", "myeloid": "#e67e22", "T cell": "#2980b9", "oligodendrocyte": "#27ae60", "astrocyte": "#8e44ad", "other": "#7f8c8d"}
TYPES = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
rs = np.random.default_rng(5); ang = np.deg2rad(np.arange(6) * 60 + 15); inner = np.c_[1.3 * np.cos(ang), 1.3 * np.sin(ang)] + rs.normal(scale = 0.12, size = (6, 2)); ang2 = np.deg2rad(np.arange(14) * (360 / 14) + 8); outer = np.c_[2.9 * np.cos(ang2), 2.9 * np.sin(ang2)] * rs.uniform(0.92, 1.08, (14, 1))
pts = np.vstack([[0, 0], inner, outer]); tri = Delaunay(pts); E = set()
for s_ in tri.simplices:
    for a, b in ((0, 1), (1, 2), (0, 2)): E.add((min(s_[a], s_[b]), max(s_[a], s_[b])))
nb = sorted({j for i, j in E if i == 0} | {i for i, j in E if j == 0}); kinds = np.array(["neoplastic", "neoplastic", "myeloid", "neoplastic", "lymphoid", "myeloid"] + list(rs.choice(TYPES, len(outer) + 0)), dtype = object); kinds = np.concatenate([[ "myeloid" ], kinds]); kcol = {t: c for t, c in zip(TYPES, plt.cm.tab20(np.linspace(0, 1, 11)))}
fig, axes = plt.subplots(2, 1, figsize = (6.4, 5.7), gridspec_kw = {"height_ratios": [1.45, 1]})
ax = axes[0]
for i, j in E: ax.plot(pts[[i, j], 0], pts[[i, j], 1], color = "#bbbbbb", lw = 1.0, zorder = 1)
for i, j in E:
    if i == 0 or j == 0: ax.plot(pts[[i, j], 0], pts[[i, j], 1], color = INK, lw = 2.4, zorder = 2)
for i in range(1, len(pts)): ax.scatter(*pts[i], s = 190 if i in nb else 70, color = kcol[kinds[i]], edgecolor = INK if i in nb else "none", zorder = 3)
ax.scatter(*pts[0], s = 560, color = "#e67e22", edgecolor = INK, linewidth = 2, zorder = 4); ax.text(0.0, -3.75, "orange: the myeloid cell; black lines: its touching neighbors", ha = "center", fontsize = 12); ax.set_xlim(-3.6, 3.6); ax.set_ylim(-4.1, 3.5); ax.axis("off"); ax.set_title("its touching neighbors (Delaunay, 50 \u00b5m cap)", fontsize = 15)
cnt = pd.Series([kinds[i] for i in nb]).value_counts().reindex(TYPES, fill_value = 0); ax = axes[1]; ax.bar(range(11), cnt.values, color = [kcol[t] for t in TYPES], edgecolor = INK); ax.set_xticks(range(11)); ax.set_xticklabels(TYPES, rotation = 40, ha = "right", fontsize = 12); ax.set_ylabel("count", fontsize = 13); ax.set_yticks(range(0, int(cnt.max()) + 2)); ax.spines[["top", "right"]].set_visible(False); ax.set_title("counts by type: what the model predicts", fontsize = 15)
plt.tight_layout(); plt.savefig("slide2_neighborhood.png", dpi = 200); plt.close()
fig, axes = plt.subplots(1, 3, figsize = (12.6, 3.9), gridspec_kw = {"width_ratios": [0.9, 1.35, 1.0]})
ax = axes[0]; vals = [fl.loc[1.0, "flag_heldout_xenium"], fl.loc[0.0, "flag_scrna"], fl.loc[1.0, "flag_scrna"]]; ax.bar(range(3), vals, color = ["#2980b9", "#b5651d", "#27ae60"]); ax.set_xticks(range(3)); ax.set_xticklabels(["new\nXenium\ntissue", "scRNA\nbefore\nalignment", "scRNA\nafter\nalignment"], fontsize = 11); ax.set_ylabel("share of cells flagged"); ax.set_ylim(0, 0.7); ax.spines[["top", "right"]].set_visible(False)
for i, v in enumerate(vals): ax.text(i, v + 0.015, "%.0f%%" % (100 * v), ha = "center", fontsize = 12)
ax = axes[1]; q = bd[bd.patient == "SNU18"].sort_values("flag_rate", ascending = False).head(7); ax.bar(range(len(q)), q.flag_rate, color = ["#d62728" if x < 20 else "#1f77b4" for x in q.xenium_cells_train]); ax.set_xticks(range(len(q))); ax.set_xticklabels(q.subtype, rotation = 55, ha = "right", fontsize = 10); ax.set_ylabel("share of the subtype flagged"); ax.set_title("SNU18 scRNA subtypes\n(red: under 20 Xenium training cells)", fontsize = 11); ax.spines[["top", "right"]].set_visible(False)
ax = axes[2]; x = np.arange(2); w = 0.35; ax.bar(x - w / 2, [dist.loc[0.0, "w1_all_cells"], dist.loc[0.0, "w1_within_matched_subtypes"]], w, color = "#b5651d", label = "before"); ax.bar(x + w / 2, [dist.loc[1.0, "w1_all_cells"], dist.loc[1.0, "w1_within_matched_subtypes"]], w, color = "#27ae60", label = "after"); ax.set_xticks(x); ax.set_xticklabels(["all\ncells", "within\nsubtype"], fontsize = 11); ax.set_ylabel("distance to Xenium"); ax.legend(frameon = False, fontsize = 11); ax.spines[["top", "right"]].set_visible(False); ax.set_title("alignment", fontsize = 11)
plt.tight_layout(); plt.savefig("slide4_transfer.png", dpi = 200); plt.close()
fig, ax = plt.subplots(figsize = (9.4, 3.9)); x = np.arange(4); w = 0.2; cols = ["#6b6b6b", "#2a9d5c", "#4292c6", "#b5651d"]
for i, (lab, v) in enumerate([("main model", dm_l), ("true labels of the surrounding tissue", g0b), ("10% of cells labelled", g0d10), ("200 paired cells", c3_s)]): ax.bar(x + (i - 1.5) * w, v, w, color = cols[i], label = lab)
for j in range(4): ax.hlines(dm_w[j], j - 2 * w, j + 2 * w, colors = "k", linestyles = "--", linewidth = 1.3, label = "within patient" if j == 0 else None)
ax.set_xticks(x); ax.set_xticklabels(PATS, fontsize = 14); ax.set_ylabel("fraction of the ceiling", fontsize = 14); ax.set_ylim(0, 1.0); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon = False, fontsize = 11, ncol = 3, loc = "upper center", bbox_to_anchor = (0.5, 1.2)); plt.tight_layout(); plt.savefig("fig2_big.png", dpi = 200); plt.close()
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
DG = [("big1.png", ["expression +\nspatial graph", "transport plan to\ntraining cells", "inherit their\nneighborhoods"]), ("big2.png", ["scRNA-like\nexpression", "network matched to\nXenium histogram", "composition\n(no pairing)"]), ("big3.png", ["expression graph\nof target cells", "coupling to Xenium,\nthen graph network", "inherited\ncomposition"])]
for fn, t3 in DG:
    fig, ax = plt.subplots(figsize = (5.4, 1.15)); ax.set_xlim(0, 14); ax.set_ylim(0, 3); ax.axis("off")
    for x0, w0, txt, fc in zip([0.1, 4.9, 10.4], [3.9, 4.3, 3.5], t3, ["#dbe9f6", "#fbe8d0", "#dff0e1"]):
        ax.add_patch(FancyBboxPatch((x0, 0.3), w0, 2.4, boxstyle = "round,pad=0.02,rounding_size=0.06", fc = fc, ec = INK, lw = 1.0)); ax.text(x0 + w0 / 2, 1.5, txt, ha = "center", va = "center", fontsize = 8.6, color = INK, linespacing = 1.15)
    for xa, xb in [(4.0, 4.9), (9.2, 10.4)]: ax.add_patch(FancyArrowPatch((xa, 1.5), (xb, 1.5), arrowstyle = "-|>", mutation_scale = 11, lw = 1.2, color = INK))
    plt.tight_layout(pad = 0.1); plt.savefig(fn, dpi = 200); plt.close()
def _box(ax, x, y, w, h, text, fc, fs, ls = "-", bold = False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle = "round,pad=0.02,rounding_size=0.06", fc = fc, ec = INK, lw = 1.1, ls = ls)); ax.text(x + w / 2, y + h / 2, text, ha = "center", va = "center", fontsize = fs, color = INK, linespacing = 1.2, fontweight = "bold" if bold else "normal")
def _arrow(ax, x0, y0, x1, y1, dashed = False): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle = "-|>", mutation_scale = 11, lw = 1.2, color = INK, ls = "--" if dashed else "-"))
fig, ax = plt.subplots(figsize = (6.4, 4.1)); ax.set_xlim(0, 6.4); ax.set_ylim(0, 4.1); ax.axis("off")
_box(ax, 0.05, 3.4, 3.5, 0.65, "expression of one\nmyeloid cell (347 genes)", "#dbe9f6", 13); _box(ax, 0.05, 2.3, 3.5, 0.65, "two-layer network\n347 to 256 to 128", "#fbe8d0", 13)
_box(ax, 0.05, 1.2, 3.5, 0.65, "11 positive numbers,\none per neighbor type", "#dff0e1", 13); _box(ax, 0.05, 0.1, 3.5, 0.65, "Dirichlet-multinomial\nover neighbor counts", "#dff0e1", 12.5, bold = True)
for y in (3.4, 2.3, 1.2): _arrow(ax, 1.8, y, 1.8, y - 0.45)
_box(ax, 3.85, 2.3, 2.5, 0.65, "scRNA cells, aligned\nin the hidden layer", "#eeeeee", 12, ls = "--"); _arrow(ax, 3.85, 2.62, 3.55, 2.62, dashed = True)
_box(ax, 3.85, 0.1, 2.5, 0.65, "observed neighbor\ncounts: the target", "#dbe9f6", 12, ls = "--"); _arrow(ax, 3.85, 0.42, 3.55, 0.42, dashed = True)
plt.tight_layout(pad = 0.2); plt.savefig("fig1_slide.png", dpi = 200); plt.close()

CHECKS = []
def chk(slide, tok, file, col): CHECKS.append((slide, tok, file, col)); return tok
S82 = "experiments/08_supervision/results_8_1_floor.csv"
bars = [("subtype\nmean", fl8, S82, "fraction", "#9a9a9a"), ("kNN", bt.loc["kNN regression", "block_fraction"], S_bt, "block_fraction", "#6baed6"), ("ridge", bt.loc["ridge on 347 genes", "block_fraction"], S_bt, "block_fraction", "#6baed6"),
        ("MLP\n(MSE)", bt.loc["MLP", "block_fraction"], S_bt, "block_fraction", "#6baed6"), ("multi-\nnomial", m1b.multinomial_fraction, S_m1, "multinomial_fraction", "#6baed6"), ("DM\nhead", bt.loc["DM head", "block_fraction"], S_bt, "block_fraction", "#e67e22")]
fig, ax = plt.subplots(figsize = (6.0, 4.1))
for i, (lab, v, f_, c_, col) in enumerate(bars): ax.bar(i, v, color = col); ax.text(i, max(v, 0) + 0.02, chk("3", pc(v, f_), f_, c_), ha = "center", fontsize = 14)
ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize = 12); ax.set_ylim(-0.1, 1.05); ax.axhline(0, color = "k", lw = 0.8); ax.set_ylabel("fraction of the ceiling", fontsize = 14); ax.set_title("SNU21, held-out tiles", fontsize = 14); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig3_bars.png", dpi = 200); plt.close()
fig, ax = plt.subplots(figsize = (9.5, 4.4)); cc = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_9_2_learning_curve.csv"); cc = cc[cc.method == "paired"]; xs = [50, 200, 1000, 5000]; mu = [cc[cc.n == n].fraction.mean() for n in xs]; sdv = [cc[cc.n == n].fraction.std() for n in xs]; big = cc[cc.n > 25000]; xs.append(26000); mu.append(big.fraction.mean()); sdv.append(big.fraction.std())
ax.errorbar(xs, mu, yerr = sdv, marker = "o", ms = 7, color = "#4292c6", capsize = 4, lw = 2, label = "MLP (MSE), mean and sd of 5 folds")
ax.scatter([1000, 26000], [m1n.dm_fraction, m1b.dm_fraction], marker = "*", s = 330, color = "#e67e22", zorder = 5, label = "DM head")
ax.text(1000, m1n.dm_fraction + 0.05, chk("3", pc(m1n.dm_fraction, S_m1), S_m1, "dm_fraction"), ha = "center", fontsize = 14, color = "#b35900"); ax.text(26000, m1b.dm_fraction + 0.1, chk("3", pc(m1b.dm_fraction, S_m1), S_m1, "dm_fraction"), ha = "center", fontsize = 14, color = "#b35900")
ax.set_xscale("log"); ax.set_xticks([50, 200, 1000, 5000, 26000]); ax.set_xticklabels(["50", "200", "1,000", "5,000", "all"], fontsize = 13); ax.set_ylim(-0.1, 1.15); ax.axhline(0, color = "k", lw = 0.8); ax.set_xlabel("paired training cells", fontsize = 14); ax.set_title("more paired cells, better prediction", fontsize = 14); ax.legend(frameon = False, fontsize = 12, loc = "upper left"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("backup_curve.png", dpi = 200); plt.close()
# backup figure: Delaunay checks (cap, degree bin, edge share), read from the notebook's result table
dc = pd.read_csv(f"{R}/experiments/10_context/results_delaunay_checks.csv"); S_dc = "experiments/10_context/results_delaunay_checks.csv"
num = lambda pat, t: [float(x) for x in re.findall(pat, t)]
cap = dc[dc.check == "2 cap, SNU21"]; capx = [int(r.split()[0]) for r in cap.row]; capv = [num(r"[-\d.]+", re.sub(r"\(sd [\d.]+\)", "", v).replace("DM fraction", "")) for v in cap.value]
cap_deg = [num(r"mean degree ([\d.]+)", v)[0] for v in cap.value]; cap_ceil = [num(r"ceiling ([\d.]+)", v)[0] for v in cap.value]; cap_dm = [num(r"DM fraction ([\d.]+)", v)[0] for v in cap.value]; cap_ex = [int(num(r"excluded (\d+)", v)[0]) for v in cap.value]
bn = dc[dc.check == "3 degree bin, SNU21"]; bn_lab = list(bn.row); bn_r2 = [num(r"R2 ([\d.]+)", v)[0] for v in bn.value]; bn_ce = [num(r"ceiling ([\d.]+)", v)[0] for v in bn.value]; bn_fr = [num(r"fraction ([\d.]+)", v)[0] for v in bn.value]
eg = dc[dc.check == "4 edge, 50 um"]; eg_p = list(eg.row); eg_h = [num(r"held-out ([\d.]+)%", v)[0] for v in eg.value]; eg_t = [num(r"training ([\d.]+)%", v)[0] for v in eg.value]
fig, axes = plt.subplots(1, 3, figsize = (12.4, 3.7)); ax = axes[0]; ax.plot(capx, cap_ceil, "o-", color = "#555555", lw = 2, label = "ceiling"); ax.plot(capx, cap_dm, "s-", color = "#2980b9", lw = 2, label = "DM fraction"); ax.set_xticks(capx); ax.set_xlabel("distance cap (µm)", fontsize = 13); ax.set_ylim(0, 1.05); ax.legend(frameon = False, fontsize = 12, loc = "center right"); ax.set_title("cap, SNU21", fontsize = 13); ax.spines[["top", "right"]].set_visible(False)
ax = axes[1]; x = np.arange(4); ax.bar(x - 0.2, bn_r2, 0.4, color = "#2980b9", label = "DM R²"); ax.bar(x + 0.2, bn_ce, 0.4, color = "#999999", label = "ceiling"); ax.set_xticks(x); ax.set_xticklabels([b.replace(" or more", "+") for b in bn_lab], fontsize = 12); ax.set_xlabel("degree of the cell", fontsize = 13); ax.set_ylim(0, 0.62); ax.legend(frameon = False, fontsize = 12, loc = "upper left", ncol = 2); ax.set_title("degree bin, SNU21", fontsize = 13); ax.spines[["top", "right"]].set_visible(False)
ax = axes[2]; ax.bar(x - 0.2, eg_t, 0.4, color = "#999999", label = "training"); ax.bar(x + 0.2, eg_h, 0.4, color = "#e67e22", label = "held out"); ax.set_xticks(x); ax.set_xticklabels(eg_p, fontsize = 12); ax.set_ylabel("% within 50 µm of the edge", fontsize = 13); ax.legend(frameon = False, fontsize = 12); ax.set_title("section edge", fontsize = 13); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("backup_delaunay.png", dpi = 200); plt.close()

sc_ = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_scale_test_table.csv", index_col = 0); S_sc = "experiments/09_transfer_lopo/results_scale_test_table.csv"
fig, axes = plt.subplots(1, 2, figsize = (12.4, 4.2)); ax = axes[0]; ax.errorbar(sc_.mean_degree, sc_.ceiling, yerr = sc_.ceiling_sd, fmt = "o", color = "k", capsize = 4, ms = 7)
for xx, yy, lab in zip(sc_.mean_degree, sc_.ceiling, ["Delaunay 50", "2-hop", "10 nearest", "30 nearest", "radius 100"] if False else list(sc_["label"])): ax.annotate(lab, (xx, yy), textcoords = "offset points", xytext = (6, -18), fontsize = 11)
ax.set_xscale("log"); ax.set_xlabel("mean degree of the graph", fontsize = 14); ax.set_ylabel("ceiling", fontsize = 14); ax.set_ylim(0, 1.05); ax.set_title("ceiling rises with neighborhood size", fontsize = 14); ax.spines[["top", "right"]].set_visible(False)
ax = axes[1]
for col, sdcol, lab, c_ in [("dm_fraction", "dm_fraction_sd", "DM head", "#e67e22"), ("knn_fraction", "knn_sd", "kNN", "#6baed6"), ("floor_fraction", "floor_sd", "subtype mean", "#9a9a9a")]: ax.errorbar(sc_.mean_degree, sc_[col], yerr = sc_[sdcol], marker = "o", ms = 7, capsize = 3, lw = 2, color = c_, label = lab)
ax.set_xscale("log"); ax.set_xlabel("mean degree of the graph", fontsize = 14); ax.set_ylabel("fraction of the ceiling", fontsize = 14); ax.legend(frameon = False, fontsize = 12); ax.set_title("recovery falls", fontsize = 14); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("backup_scale.png", dpi = 200); plt.close()
# ------------------------------------------------------------------ deck
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5); BL = prs.slide_layouts[6]; DARK = RGBColor(0x1f, 0x2a, 0x37); FONT = "Arial"
def text(slide, x, y, w, h, lines, size = 22, bold = False, color = DARK, align = PP_ALIGN.LEFT, anchor = MSO_ANCHOR.TOP, space = 6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; p.space_after = Pt(space); r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.name = FONT; r.font.color.rgb = color
    return tb
def title(slide, t): return text(slide, 0.6, 0.35, 12.1, 0.9, t, 36, True)
def new(t): s = prs.slides.add_slide(BL); title(s, t) if t else None; return s
def table(slide, x, y, w, rows, col_w, size = 18, rowh = 0.5, header = True):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(col_w): t.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = ""; p = c.text_frame.paragraphs[0]; run = p.add_run(); run.text = v; run.font.size = Pt(size); run.font.name = FONT; run.font.bold = (i == 0 and header) or j == 0; run.font.color.rgb = RGBColor(0xff, 0xff, 0xff) if (i == 0 and header) else DARK
            c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x2c, 0x3e, 0x50) if (i == 0 and header) else (RGBColor(0xf2, 0xf4, 0xf6) if i % 2 == 0 else RGBColor(0xff, 0xff, 0xff))
    return t
def notes(slide, lines): slide.notes_slide.notes_text_frame.text = "\n".join(lines)
# 1
s = prs.slides.add_slide(BL); text(s, 0.9, 2.2, 11.5, 2.2, "Reading a cell's neighborhood from its expression", 48, True, anchor = MSO_ANCHOR.MIDDLE); text(s, 0.9, 4.7, 11.5, 1.4, ["Falak Pabari", "BMCS 4480, final project", "December 2026"], 24, color = RGBColor(0x55, 0x60, 0x6b))
notes(s, ["I want to know what is around a cell just from its gene expression.", "I train on Xenium, where I can see the neighbors, and I want to use the result on scRNA cells that have no position.", "The talk goes: the data and the model, what I tried, what breaks on a new patient, and what fixes it."])
# 2
s = new("The question and the data"); text(s, 0.6, 1.5, 5.6, 5.5, ["I read a myeloid cell's neighborhood from its expression.", "Then I carry that reading to scRNA cells with no position.", "Four glioblastoma patients, Xenium 347 genes, matched scRNA.", "Ceiling: split the neighbors in half; how well the halves agree is the most any model can reach.", "Held-out tissue tiles stop the model memorizing location."], 21, space = 10); s.shapes.add_picture("slide2_neighborhood.png", Inches(6.6), Inches(1.35), width = Inches(6.2))
notes(s, ["For each myeloid cell I look at the cells that touch it, found with a Delaunay graph with a 50 micron cap, about six cells.", "I count those neighbors by type, eleven types, and that count is what the model has to predict.", "Six neighbors is a small sample, so I split them in half at random. How well the halves agree is the most any model can get.", "Every number in this talk is a fraction of that ceiling, and I hold out whole tiles of tissue so the model cannot just memorize where a cell sits."])
# 3
s = new("Model and baselines"); s.shapes.add_picture("fig1_slide.png", Inches(0.5), Inches(1.2), width = Inches(6.4)); s.shapes.add_picture("fig3_bars.png", Inches(7.1), Inches(1.2), width = Inches(5.9))
text(s, 0.6, 5.45, 12.1, 1.9, [f"Within patient {slash(dm_w, S1)}; 1,000 paired cells {pc(m1n.dm_fraction, S_m1)}.", "Likelihood of the observed counts; scRNA aligned in the hidden layer; the likelihood is the flag.", f"Flag: {chk('3', pc(fl.loc[1.0, 'flag_heldout_xenium'], 'experiments/09_transfer_lopo/results_r3p_flags.csv'), 'experiments/09_transfer_lopo/results_r3p_flags.csv', 'flag_heldout_xenium')} on new tissue, up to {chk('3', pc(absent.flag_rate.max(), 'experiments/09_transfer_lopo/results_r3p_subtype_breakdown.csv'), 'experiments/09_transfer_lopo/results_r3p_subtype_breakdown.csv', 'flag_rate')} on scRNA subtypes Xenium lacks."], 20, space = 8)
notes(s, ["The network takes one myeloid cell's 347 genes and returns 11 positive numbers, read as Dirichlet concentrations: the ratio is the prediction and the sum is the confidence.", "It trains on the likelihood of the neighbor counts actually observed, plus a term that overlaps scRNA and Xenium cells in the hidden layer, with no labels. The likelihood also gives the flag.", "On SNU21 with held-out tiles: subtype mean gets nothing, kNN 71, ridge 77, a plain MLP 80, multinomial 82, the DM head 85, as fractions of the ceiling. Within each patient the DM head reaches 77, 85, 79 and 76; with 1,000 paired cells it still reaches 64.", "The flag fires on about a tenth of new Xenium tissue, and on up to 64 percent of scRNA subtypes that Xenium barely has: it warns where the model has not seen that kind of cell.", "@SRC3"])
# 5
s = new("Ideas from office hours")
rows5 = [("big1.png", "Optimal transport (Elham)", f"{pc(OT, 'docs/notes/05_transport.md R2 0.243 / ceiling.json')} vs {pc(m1b.dm_fraction, S_m1)}; more graph weight hurt"), ("big2.png", "Train from scRNA (Josh)", f"Below floor; worth {eq_n} pairs"), ("big3.png", "Coupling plus network (Josh)", f"{pcn(min(g1_within), 'experiments/10_context/results_g1.csv')} to {pc(max(g1_within), 'experiments/10_context/results_g1.csv')}; below the model")]
for i, (img, head, body) in enumerate(rows5):
    y = 1.3 + i * 1.6; s.shapes.add_picture(img, Inches(0.5), Inches(y + 0.15), width = Inches(5.1)); text(s, 5.9, y + 0.1, 7.0, 1.4, [head, body], 24, space = 4); s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
text(s, 0.6, 6.15, 12.1, 1.2, f"All three match populations by expression similarity; none pairs a cell with its own neighborhood, and that pairing is where the signal is ({'1,000'} pairs give {pc(m1n.dm_fraction, S_m1)}).", 20, True)
notes(s, ["Three ideas came out of office hours and I tried all of them.", "Optimal transport with the tissue graph reached about 60 percent against 85 for the model, and more weight on the graph made it worse.", "Training from scRNA with Xenium only as a distribution came out below the floor. Even with the scale fixed by hand it is worth about 600 paired cells.", "Coupling plus a graph network, within a patient, gets 32 to 62 percent and sits below the model within and across patients.", "What they share: each matches populations by expression similarity. None pairs a cell with its own neighborhood, which is where the signal is, and 1,000 such pairs give 64 percent."])
# 6
s = new("The problem: a new patient"); table(s, 0.6, 1.5, 3.9, [["", "within", "new patient"]] + [[p, pcn(w, S1), pcn(l, S1)] for p, w, l in zip(PATS, dm_w, dm_l)], [1.3, 1.2, 1.4], 17, 0.5)
s.shapes.add_picture("patient_similarity_slide.png", Inches(4.9), Inches(1.3), width = Inches(7.9))
text(s, 0.6, 4.95, 12.1, 2.4, [f"Patients are separable in expression: AUC {d2(min(aucs), 'experiments/10_context/results_patient_similarity.csv')} to {d2(max(aucs), 'experiments/10_context/results_patient_similarity.csv')}.", "Farther patients transfer worse.", f"Ridge fails the same way ({slash(rd_l, 'experiments/10_context/results_inverted_table.csv')}); adding the subtype changes nothing. Not capacity.", "SNU33 is as far as SNU18 and loses as little as SNU21: expression shift explains part of the loss, not all."], 20, space = 6)
notes(s, ["On a new patient the same model loses a lot, most of all on SNU18, where it goes from 77 to 17.", "The patients are easy to tell apart from expression alone, and the farther a held-out patient sits from the training patients, the bigger the loss, with SNU33 the exception.", "SNU33 is as far from the training patients as SNU18, yet it loses as little as SNU21, so expression shift explains part of the loss, not all.", "It is not the model. Ridge loses in the same places, and giving the model the cell's subtype changes nothing."])
# 7
s = new("What fixes it"); s.shapes.add_picture("fig2_big.png", Inches(2.5), Inches(1.15), width = Inches(8.4))
text(s, 0.6, 4.75, 12.1, 2.6, ["Josh's multi-resolution point: give the model tissue context as well as local context.", f"True labels of the surrounding tissue (50 to 200 µm) restore {' / '.join(chk('7', pcn(x, 'experiments/10_context/results_g0b_table.csv'), 'experiments/10_context/results_g0b_table.csv', 'lopo (annulus 100 + ring 100-200)') for x in g0b)}.", f"Context predicted from expression gives nothing back ({chk('7', pc(g0c_i[0], 'experiments/10_context/results_g0c_table.csv'), 'experiments/10_context/results_g0c_table.csv', '(i) predicted rings')} on SNU18).", f"Labelling 3% of cells gives {chk('7', pc(g0d3, 'experiments/10_context/results_g0d_table.csv'), 'experiments/10_context/results_g0d_table.csv', 'G0d 3% labelled')}, 10% gives {chk('7', pc(g0d10[0], 'experiments/10_context/results_g0d_table.csv'), 'experiments/10_context/results_g0d_table.csv', 'G0d 10% labelled')}, 200 paired cells {chk('7', pcn(c3_s[0], 'experiments/09_transfer_lopo/results_c3_table.csv'), 'experiments/09_transfer_lopo/results_c3_table.csv', 'LOPO + shift from 200 cells')} to {chk('7', pc(c3_a[0], 'experiments/09_transfer_lopo/results_c3_table.csv'), 'experiments/09_transfer_lopo/results_c3_table.csv', 'LOPO + affine from 200 cells')}."], 20, space = 6)
notes(s, ["Josh suggested more than one resolution, so I give the model the wider tissue around the cell, leaving out its own touching neighbors. With the true labels of that tissue, between 50 and 200 microns, the new-patient numbers jump to 55, 90, 71 and 73.", "If I try to predict that same information from expression, nothing comes back. SNU18 stays at 20.", "A small labelled sample of the new tumor brings a lot of it back: 3 percent of cells gives 28 on SNU18, 10 percent gives 38.", "Two hundred paired cells of the new patient give 41 to 44 on SNU18.", "@SRC7"])
# 7
s = new("Does it hold elsewhere");
table(s, 0.4, 1.5, 6.8, [["", "within", "new sample", "with context", "divergence"]] + [[lab] + r[1:] for lab, r in zip(["GBM", "Lung", "Brain"], T8)], [1.1, 1.1, 1.5, 1.6, 1.5], 17, 0.8)
text(s, 7.5, 1.4, 5.4, 4.2, ["Expression carries a cell's contacts, not its surroundings.", "A sparse spatial section of the same tumor supplies them.", "The model can be simple; the evaluation is what matters."], 24, space = 14)
text(s, 0.6, 5.6, 12.1, 1.5, "Contributions: a noise ceiling for niche prediction, a supervision curve, and a cross-patient test with its mechanism.", 22, True)
notes(s, ["Lung shows the same pattern, even sharper: it loses on a new patient and context brings part of it back. Brain transfers across animals without context.", "The last column is how different the surroundings are between samples, in bits. The three datasets line up in that order, though three points is a coarse axis.", "What I take: expression carries a cell's contacts, not its surroundings. A sparse spatial section of the same tumor supplies them. The model can stay simple; the evaluation is what matters.", "Next steps are in the backup: hold out by similarity, a learned gate on the context input, Nicheformer embeddings if GPU time allows, breast as a second matched dataset, Delaunay checks in Methods."])
# ---------------- backup
sm = pd.read_csv(f"{R}/experiments/10_context/results_step10_summary.csv", index_col = 0); S_sm = "experiments/10_context/results_step10_summary.csv"
# B1
s = new("Backup: Delaunay checks"); d1 = dc[dc.check == "1 degree at 50 um"]
rowsd = [["", "cells", "degree 0", "degree 1", "degree 2"]] + [[r.row, "{:,}".format(int(r.cells))] + [reg("%d" % int(x), S_dc) for x in num(r"degree [012]: (\d+)", r.value)] for r in d1.itertuples()]
table(s, 2.2, 1.2, 8.9, rowsd, [1.9, 1.9, 1.7, 1.7, 1.7], 16, 0.38)
s.shapes.add_picture("backup_delaunay.png", Inches(0.5), Inches(3.35), width = Inches(12.3))
notes(s, ["The table counts myeloid cells by degree after the 50 micron cap. No cell has degree 0, so none is dropped.", "A cell with no labelled neighbor has no composition and would be left out of training and scoring. That rule only bites at the 30 and 40 micron caps.", "Moving the cap from 30 to 70 microns raises the ceiling from 0.36 to 0.42 and leaves the DM fraction between 0.86 and 0.88.", "By degree bin the fraction is highest at 4 to 5 and lowest at 8 or more, where the bin's own ceiling is highest. Held-out cells are not near the section edge more often than training cells."])
# B2
s = new("Backup: label-free context routes")
RT = [("R1 DM head, LOPO (reference)", "R1 DM head, LOPO"), ("Rings predicted from expression", "G0c (i) rings predicted from expression"), ("Rings smoothed over Harmony neighbors", "G0c (ii) smoothed over Harmony neighbors, k = 30 and 100"), ("Coupling or graph network, best of four", "G1 best of four (coupling or GCN, balanced or unbalanced)"), ("Affinity-availability, true pi", "G4 affinity-availability, true pi"), ("Environmental axes, predicted", "H1 predicted environmental axes"), ("Multicellular programs", "H2 multicellular programs (own factorization)"), ("Rings quantile-mapped to training", "H3 (a) predicted rings quantile-mapped to the training distribution"), ("Hierarchical DM, population prior", "H4 hierarchical DM (population prior)"), ("Hierarchical DM, patient shift", "H4b hierarchical DM, patient shift on the mean"), ("True labels of the surroundings (bound)", "G0b oracle rings (all labels, upper bound)")]
def rowkey(k):
    k0 = k.split(",")[0].replace(" (reference)", "")
    for idx in sm.index:
        if idx.startswith(k.split(" (")[0][:12]) or idx == k: pass
    return k
IDX = {i: j for i, j in zip(range(len(sm.index)), sm.index)}
def find(prefix): return [i for i in sm.index if i.startswith(prefix)][0]
PFX = ["R1 DM head, LOPO", "G0c (i)", "G0c (ii)", "G1 best", "G4 affinity", "H1 predicted", "H2 ", "H3 (a)", "H4 hier", "H4b", "G0b"]
rowsr = [["", "SNU18", "SNU21", "SNU25", "SNU33"]] + [[lab] + [pc(sm.loc[find(p), c], S_sm) for c in PATS] for (lab, _), p in zip(RT, PFX)]
table(s, 0.6, 1.3, 12.1, rowsr, [5.7, 1.6, 1.6, 1.6, 1.6], 15, 0.4)
text(s, 0.6, 6.35, 12.1, 0.8, "None of the label-free routes lifts all four patients above the main model.", 22, True)
notes(s, ["Every row is the fraction of the unseen patient's ceiling, leave one patient out, mean of five repeats.", "The first row is the main model. The last row uses true labels of the surrounding tissue and is the bound.", "Predicting the rings, smoothing them, environmental axes, programs, coupling, graph networks, affinity and a patient effect all stay near the first row, and each loses on at least one patient."])
# B3
s = new("Backup: multinomial versus DM"); mm = pd.read_csv(f"{R}/experiments/10_context/results_m1_table.csv")
def mrow(lab, reg_, n): r = mm[(mm.regime == reg_) & (mm.n == n)].iloc[0]; return [lab, pc(r.mlp_fraction, S_m1), pc(r.multinomial_fraction, S_m1), pc(r.dm_fraction, S_m1)]
table(s, 1.2, 1.7, 10.9, [["SNU21", "MLP (MSE)", "Multinomial", "DM head"], mrow("Held-out tiles, all cells", "block", "all"), mrow("Held-out tiles, 1,000 paired cells", "block", "1000"), mrow("Random cells, all cells", "random", "all"), mrow("Random cells, 1,000 paired cells", "random", "1000")], [5.2, 1.9, 1.9, 1.9], 20, 0.62)
text(s, 0.6, 5.3, 12.1, 1.2, "Same network, three output heads. DM leads in every row.", 24, True)
notes(s, ["The three models share the same 347-256-128 network and differ only in the output and the loss.", "The DM head is ahead of the multinomial and the plain MLP in every row, both with all cells and with 1,000 paired cells.", "The gap is largest with few paired cells, which is where a calibrated spread over counts helps most."])
# B4
s = new("Backup: ENVI and Tangram"); tg = pd.read_csv(f"{R}/experiments/10_context/results_tangram_heldout.csv"); S_tg = "experiments/10_context/results_tangram_heldout.csv"
table(s, 1.8, 1.5, 9.7, [["SNU21, held-out tiles", "fraction of the ceiling"], ["DM head", pc(bt.loc["DM head", "block_fraction"], S_bt)], ["ENVI latent plus ridge head, paired cells", pc(bt.loc["ENVI latent + ridge head on paired cells", "block_fraction"], S_bt)], ["Ridge on 347 genes", pc(bt.loc["ridge on 347 genes", "block_fraction"], S_bt)], ["Tangram, mapped from scRNA", pc(tg.tangram_fraction.mean(), S_tg)], ["ENVI, own niche reconstruction", pc(bt.loc["ENVI, own niche reconstruction (cell-type niche)", "block_fraction"], S_bt)], ["Subtype mean", pc(fl8, S82)]], [6.6, 3.1], 20, 0.55)
text(s, 0.6, 5.8, 12.1, 1.2, "ENVI's own reconstruction and Tangram stay far below the supervised models.", 22, True)
notes(s, ["ENVI used two ways: its latent space with a ridge head on paired cells reaches 78 percent, close to ridge on the raw genes.", "Used on its own to rebuild the niche it gets below zero.", "Tangram maps scRNA cells onto the section and reads the neighborhood from the mapping; it reaches 36 percent on the same held-out tiles."])
# B5
s = new("Backup: neighborhood size"); s.shapes.add_picture("backup_scale.png", Inches(0.5), Inches(1.3), width = Inches(12.3))
text(s, 0.6, 5.9, 12.1, 1.0, f"A larger neighborhood raises the ceiling from {d2(sc_.ceiling.iloc[0], S_sc)} to {d2(sc_.ceiling.iloc[-1], S_sc)} but the DM fraction falls from {pc(sc_.dm_fraction.iloc[0], S_sc)} to {pc(sc_.dm_fraction.iloc[-1], S_sc)}.", 20, True)
notes(s, ["I repeated the test with graphs of growing size: Delaunay at 50 microns, k nearest neighbors, two hops, and a 100 micron radius.", "The ceiling rises with mean degree, because a bigger neighborhood is a less noisy target.", "The DM fraction falls, so single-cell expression explains a smaller share of a bigger neighborhood. This is why I use the touching neighbors."])
# B6
s = new("Backup: transfer to scRNA"); s.shapes.add_picture("slide4_transfer.png", Inches(0.5), Inches(1.3), width = Inches(12.3))
text(s, 0.6, 5.65, 12.1, 1.7, [f"Flag fires on {chk('4', pc(fl.loc[1.0, 'flag_heldout_xenium'], 'experiments/09_transfer_lopo/results_r3p_flags.csv'), 'experiments/09_transfer_lopo/results_r3p_flags.csv', 'flag_heldout_xenium')} of new Xenium tissue; up to {chk('4', pc(absent.flag_rate.max(), 'experiments/09_transfer_lopo/results_r3p_subtype_breakdown.csv'), 'experiments/09_transfer_lopo/results_r3p_subtype_breakdown.csv', 'flag_rate')} on scRNA subtypes absent from Xenium.", f"Alignment cuts distance to Xenium: {chk('4', d2(dist.loc[0.0, 'w1_within_matched_subtypes'], 'experiments/09_transfer_lopo/results_r3p_distance.csv'), 'experiments/09_transfer_lopo/results_r3p_distance.csv', 'w1_within_matched_subtypes')} to {chk('4', d2(dist.loc[1.0, 'w1_within_matched_subtypes'], 'experiments/09_transfer_lopo/results_r3p_distance.csv'), 'experiments/09_transfer_lopo/results_r3p_distance.csv', 'w1_within_matched_subtypes')} within subtype, {chk('4', d2(dist.loc[0.0, 'w1_all_cells'], 'experiments/09_transfer_lopo/results_r3p_distance.csv'), 'experiments/09_transfer_lopo/results_r3p_distance.csv', 'w1_all_cells')} to {chk('4', d2(dist.loc[1.0, 'w1_all_cells'], 'experiments/09_transfer_lopo/results_r3p_distance.csv'), 'experiments/09_transfer_lopo/results_r3p_distance.csv', 'w1_all_cells')} over all cells."], 22, space = 8)
notes(s, ["Transfer to scRNA works at the level of whole populations, not single cells, because scRNA cells have no neighbors to check against.", "The flag is set to fire on about a tenth of the training tissue and it does, on new Xenium tissue.", "It fires much more on the scRNA subtypes that Xenium barely has, so it warns where the model has not seen that kind of cell.", "Aligning the hidden layer pulls the predicted compositions closer to the Xenium ones.", "@SRC4"])
# B7
s = new("Backup: supervision curve"); s.shapes.add_picture("backup_curve.png", Inches(1.9), Inches(1.3), width = Inches(9.5))
text(s, 0.6, 6.0, 12.1, 1.0, f"With 1,000 paired cells the MLP reaches {pc(m1n.mlp_fraction, S_m1)} and the DM head {pc(m1n.dm_fraction, S_m1)}.", 22, True)
notes(s, ["Prediction improves steadily with the number of paired cells, from near zero at a few dozen to about 80 percent with all of them.", "Stars are the DM head at 1,000 cells and with all cells.", "This curve is how I convert the unpaired joint model into paired cells: its best case equals about 600 paired cells."])
# B7b
s = new("Backup: other things tried"); fv = pd.read_csv(f"{R}/experiments/09_transfer_lopo/results_r2_flow_vs_mlp.csv"); fv = fv[(fv.regime == "block") & (fv.n.astype(str) == "all")]; S_fv = "experiments/09_transfer_lopo/results_r2_flow_vs_mlp.csv"
g4v = " / ".join(pcn(sm.loc[find("G4 affinity"), p], S_sm) for p in PATS)
table(s, 0.5, 1.5, 12.3, [["Tried", "Result", "Why"], ["Normalizing flow on composition", f"{pc(fv.flow_fraction.mean(), S_fv)} vs {pc(fv.mlp_fraction.mean(), S_fv)} for the MLP", "sparse counts and pseudocount"], ["Graph autoencoder", "not run", "same inputs as the coupling route, which failed"], ["Affinity-availability model", f"new patient: {g4v}", "availability is not contact frequency"], ["Harmony across patients", "new patient worse by 11 to 22 points", "lower in all four patients"]], [3.7, 4.1, 4.5], 18, 0.85)
notes(s, ["The flow modeled the whole composition on SNU21 held-out tiles and stayed below the plain MLP, since counts are sparse and the log ratio needs a pseudocount.", "I did not run the graph autoencoder: it takes the same inputs as the coupling route, which had already failed.", "The affinity-availability model gave 2, 26, minus 58 and minus 110 on the four held-out patients. How many cells of a type are available is not how often a cell touches them.", "Harmony across patients made leave one patient out worse in every patient, by 11 to 22 points."])
# B8
s = new("Backup: next steps"); text(s, 1.0, 1.7, 11.3, 4.8, ["Hold out by patient similarity, most similar patient first", "A learned gate on the context input", "Nicheformer embeddings if GPU time allows", "Breast block as a second matched dataset", "Delaunay checks in Methods"], 28, space = 16)
notes(s, ["The hold-out-by-similarity framing puts the most similar patient in the test set first, to see how transfer degrades with distance.", "A learned gate would let the model decide how much to trust the context input for each cell.", "Nicheformer embeddings need GPU time; the breast block would give a second matched dataset."])
import collections
FT = pd.read_csv(f"{R}/results/FINAL_TABLE.csv"); miss = []; groups = collections.defaultdict(lambda: collections.defaultdict(list))
for sl, tok, f_, c_ in CHECKS:
    tt = tok.rstrip("%"); hit = FT[(FT.token.astype(str).isin([tok, tt, tt + "%"])) & FT.source.fillna("").str.startswith(f_)]
    groups[sl][f_ + " :: " + c_].append(tok)
    anyrow = int(FT.token.astype(str).isin([tok, tt, tt + "%"]).sum()); atsrc = int(len(hit))
    if anyrow == 0: miss.append((sl, tok, f_, c_))
    atsrc_n = globals().get("atsrc_n", 0) + (atsrc > 0); globals()["atsrc_n"] = atsrc_n
for idx, sl in enumerate(prs.slides):
    tf = sl.notes_slide.notes_text_frame
    for key, sid in (("3", "@SRC3"), ("4", "@SRC4"), ("7", "@SRC7")):
        if sid in tf.text: tf.text = tf.text.replace(sid, "Sources: " + "; ".join("%s = %s" % (k, ", ".join(sorted(set(v)))) for k, v in groups[key].items()) + ".")
json.dump({"token_absent_from_FINAL_TABLE": miss, "checked": len(CHECKS), "tokens_whose_FINAL_TABLE_trace_is_the_intended_file": globals().get("atsrc_n", 0)}, open("slide_number_checks.json", "w"), indent = 1); print("checks", len(CHECKS), "| token absent from FINAL_TABLE:", len(miss), "| trace points at intended file:", globals().get("atsrc_n", 0))
prs.save("Pabari_BMCS4480_Final.pptx"); json.dump({k: sorted(v) for k, v in REG.items()}, open("slide_number_sources.json", "w"), indent = 1); print("saved deck")
