"""Schematic of the model (editable: text is kept as text in the SVG and PDF). Run from the repository root: python3 figures/make_model_schematic.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["svg.fonttype"] = "none"; plt.rcParams["pdf.fonttype"] = 42; plt.rcParams["font.family"] = "DejaVu Sans"
BLUE, GREEN, ORANGE, GREY, RED, INK = "#dbe9f6", "#dff0e1", "#fbe8d0", "#eeeeee", "#f6dcdc", "#222222"
fig, ax = plt.subplots(figsize = (14, 8.6)); ax.set_xlim(0, 14); ax.set_ylim(-0.5, 8.2); ax.axis("off")
def box(x, y, w, h, text, fc, fs = 8.6, bold = False, ls = "-", ec = INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle = "round,pad=0.02,rounding_size=0.08", fc = fc, ec = ec, lw = 1.1, ls = ls)); ax.text(x + w / 2, y + h / 2, text, ha = "center", va = "center", fontsize = fs, color = INK, fontweight = "bold" if bold else "normal", linespacing = 1.25)
def arrow(x0, y0, x1, y1, dashed = False, rad = 0.0, color = INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle = "-|>", mutation_scale = 12, lw = 1.2, color = color, ls = "--" if dashed else "-", connectionstyle = "arc3,rad=%s" % rad))
def label(x, y, text, fs = 8, ha = "center", color = "#444444", style = "normal", weight = "normal"): ax.text(x, y, text, ha = ha, va = "center", fontsize = fs, color = color, style = style, fontweight = weight, linespacing = 1.25)
label(0.2, 7.95, "A. Training: one focal cell, its expression in, its measured neighbor counts as the target (Xenium)", 10.5, ha = "left", color = INK, weight = "bold")
# ---- panel A
box(0.2, 6.1, 2.25, 1.5, "INPUT\nexpression of the focal cell\n(e.g. myeloid cell)\n347 genes (GBM panel)\nlog1p CPM, standardized", BLUE, bold = False)
box(0.2, 4.3, 2.25, 1.0, "optional extra input\n(oracle-context tests only)\nfractions of each type in the\n50-100 um annulus and the\n100-200 um ring: 2K numbers", GREY, fs = 7.6, ls = "--")
arrow(1.32, 5.3, 1.32, 6.1, dashed = True)
arrow(2.45, 6.86, 3.2, 6.86)
# MLP stack
label(5.2, 7.42, "MLP: three linear layers (a plain feed-forward network)", 9.2, color = INK, weight = "bold")
box(3.2, 6.55, 4.0, 0.62, "Linear 347 to 256, ReLU, dropout 0.1", ORANGE); arrow(5.2, 6.55, 5.2, 6.22)
box(3.2, 5.6, 4.0, 0.62, "Linear 256 to 128, ReLU   (hidden layer h, 128-d)", ORANGE); arrow(5.2, 5.6, 5.2, 5.32)
box(3.2, 4.65, 4.0, 0.62, "Linear 128 to K   (one number per neighbor type)", ORANGE)
box(3.2, 3.7, 4.0, 0.62, "softplus(.) + 1e-4  =  alpha_1 ... alpha_K  (all positive)", GREEN, bold = True); arrow(5.2, 4.65, 5.2, 4.32)
label(7.9, 5.9, "optional MMD\nterm on h aligns\nXenium and scRNA\ncells (no pairing)", 6.8, color = "#8a4b08"); arrow(7.42, 5.9, 7.22, 5.9, dashed = True, color = "#8a4b08")
# outputs
label(11.2, 7.42, "OUTPUT", 9.2, color = INK, weight = "bold")
box(8.6, 6.35, 5.2, 0.85, "alpha = parameters of a Dirichlet over the neighbor-type composition\nK = 11 types in GBM (9 NSCLC, 10 brain, 9 breast)", GREEN, fs = 8.2); ax.plot([7.2, 8.42, 8.42], [4.0, 4.0, 6.77], color = INK, lw = 1.2); arrow(8.42, 6.77, 8.6, 6.77)
box(8.6, 5.15, 2.5, 0.85, "predicted composition\np_hat = alpha / sum(alpha)\n(fractions of each type)", GREEN, fs = 8.2); box(11.3, 5.15, 2.5, 0.85, "confidence\nA = sum(alpha)\n(large A: tight prediction)", GREEN, fs = 8.2)
arrow(10.2, 6.35, 9.85, 6.0); arrow(12.3, 6.35, 12.55, 6.0)
# loss & target
box(8.6, 2.95, 5.2, 1.45, "LOSS (training only)\nDirichlet-multinomial negative log-likelihood of the observed counts n\ngiven N, the number of labelled neighbors:\n-[ log N! - sum_k log n_k! + log G(A) - log G(N + A)\n+ sum_k ( log G(n_k + alpha_k) - log G(alpha_k) ) ]", RED, fs = 8.0)
arrow(7.2, 3.9, 8.6, 3.7)
box(8.6, 1.5, 5.2, 1.1, "TARGET (training only)\nn = counts of the labelled neighbor types around the cell,\nfrom a Delaunay graph on the Xenium positions\n(edges up to a cap, about 6 neighbors)\nex.: 3 tumor, 2 myeloid, 1 T cell", BLUE, fs = 8.0); arrow(11.2, 2.6, 11.2, 3.05, dashed = True)
label(0.2, 3.3, "Positions and neighbor counts are used only to build the target.\nThe network never sees coordinates.", 8.0, ha = "left", color = "#555555", style = "italic")
# ---- panel B
ax.plot([0.2, 13.8], [1.35, 1.35], color = "#bbbbbb", lw = 0.8)
label(0.2, 1.08, "B. At test time: a dissociated scRNA cell, or a held-out Xenium cell, with expression only", 10.5, ha = "left", color = INK, weight = "bold")
box(0.2, 0.1, 2.3, 0.7, "expression only\n(no position, no neighbors)", BLUE, fs = 8.0); arrow(2.5, 0.45, 3.1, 0.45)
box(3.1, 0.1, 2.2, 0.7, "same trained MLP\n(weights fixed)", ORANGE, fs = 8.0); arrow(5.3, 0.45, 5.9, 0.45)
box(5.9, 0.1, 3.3, 0.7, "predicted niche composition p_hat\nand confidence A", GREEN, fs = 8.0); arrow(9.2, 0.45, 9.8, 0.45)
box(9.8, 0.1, 4.0, 0.7, "FLAG: log DM likelihood at the model's own\nexpected counts (N0 = 6) is low  ->  abstain", GREY, fs = 7.8)
ax.text(0.2, -0.3, "K = number of neighbor types. Input size by dataset: GBM 347 genes, NSCLC 960, brain 1,122, breast 313 (first layer changes, the rest is the same). Source: experiments/09_transfer_lopo/lopo_lib.py, experiments/10_context/lopo_lib.py, experiments/external/ext_lib.py (make_head, dm_logpmf).", fontsize = 6.8, color = "#666666", ha = "left")
plt.tight_layout(pad = 0.5)
for ext in ("png", "pdf", "svg"): plt.savefig("figures/model_schematic." + ext, dpi = 200)
print("saved figures/model_schematic.{png,pdf,svg}")
