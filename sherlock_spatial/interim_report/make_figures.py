"""Figure for the COMS 4762 interim report: cells per major type and patient.
Source of every value: the table in section 2 of INTERIM_REPORT.md (counts from the authors' annotation, written by week1/01_eda.py to results/eda/ on the VM).
The results figure (fig_results.png) is figures/interim_effect_r_fraction_of_ceiling.png, copied unchanged. Usage: python3 make_figures.py"""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
types = ["myeloid", "microglia", "neoplastic", "oligodendrocyte", "fibroblast", "lymphoid", "endothelial", "pericytes", "astrocyte", "neurons", "OPC", "unlabeled"]
counts = {"SNU18": [19033, 4506, 18546, 6477, 1761, 4094, 1756, 9076, 1214, 681, 14, 4621], "SNU21": [31334, 3086, 14370, 13372, 9772, 5593, 6083, 5721, 1905, 2346, 283, 1345],
          "SNU25": [50937, 34616, 26590, 70319, 3712, 10062, 15725, 8838, 23915, 37499, 8525, 6264], "SNU33": [13183, 7236, 186901, 8090, 10049, 4005, 8773, 12691, 5970, 6177, 104, 2137]}
cols = {"SNU18": "#8fa6d1", "SNU21": "#555555", "SNU25": "#bbbbbb", "SNU33": "#12306b"}
fig, ax = plt.subplots(figsize=(7.2, 2.5)); x = np.arange(len(types)); w = 0.2
for k, p in enumerate(counts): ax.bar(x + (k - 1.5) * w, counts[p], w, color=cols[p], label=p)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(types, rotation=30, ha="right"); ax.set_ylabel("cells (log scale)"); ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig("figures/fig_cells_per_type.pdf"); fig.savefig("figures/fig_cells_per_type.png", dpi=220); print("saved")

# ---- results figure, re-plotted for legibility at text width. Values: fraction of the split-half noise ceiling, from INTERIM_REPORT.md section 4.1 (baselines, five folds, mean and sd over folds)
# and section 4.2 (SHERLOCK and its placebo, fold 0, one seed; no sd), plus the five-fold, three-seed retune row from results/next_steps/table_sherlock_5fold_3seed.csv. Rounded to two decimals as in those tables. The original figure is figures/fig_results_original.png.
rows = [  # label, class, lowfrac (mean, sd), avgcomp (mean, sd)
    ("ridge: subtype + fractions", "base", (0.91, 0.02), (0.93, 0.03)), ("ridge: fractions", "base", (0.88, 0.02), (0.90, 0.04)),
    ("SHERLOCK v1", "sh", (0.67, 0), (0.65, 0)), ("SHERLOCK retune", "sh", (0.62, 0), (0.65, 0)), ("SHERLOCK retune + dose", "sh", (0.62, 0), (0.59, 0)),
    ("SHERLOCK retune, 5 folds x 3 seeds", "sh", (0.75, 0.08), None),   # results/next_steps/table_sherlock_5fold_3seed.csv (repository commit c559050); lowfrac controls only
    ("cell-type only", "base", (0.56, 0.16), (0.56, 0.16)),
    ("ridge: subtype + fractions, shuffled", "pl", (0.49, 0.22), (0.48, 0.24)), ("SHERLOCK retune + dose, shuffled", "pl", (-0.02, 0), (0.09, 0)),
    ("ridge: fractions, shuffled", "pl", (-0.07, 0.04), (-0.01, 0.08)), ("SHERLOCK v1, shuffled", "pl", (-0.09, 0), (-0.18, 0))]
colr = {"base": "#12306b", "sh": "#c0392b", "pl": "#8a8a8a"}
fig, ax = plt.subplots(figsize=(7.0, 3.1)); y = np.arange(len(rows))[::-1]; h = 0.36
for yi, (lab, cl, lo, av) in zip(y, rows):
    for off, ms_, a, nm in [(0.19, lo, 1.0, "lowfrac"), (-0.19, av, 0.5, "avgcomp")]:
        if ms_ is None: continue
        m, s = ms_
        ax.barh(yi + off, m, h, color=colr[cl], alpha=a, hatch="////" if cl == "sh" else None, edgecolor="white" if cl == "sh" else colr[cl], linewidth=0)
        if s: ax.errorbar(m, yi + off, xerr=s, color="black", lw=0.9, capsize=1.5)
ax.axvline(0, color="black", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.set_xlabel("held-out effect r as a fraction of the noise ceiling", fontsize=9); ax.set_xlim(-0.3, 1.1)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#12306b", label="baseline, five folds (mean, sd)"), Patch(facecolor="#c0392b", hatch="////", edgecolor="white", label="SHERLOCK (fold 0, one seed; or 5 folds x 3 seeds)"), Patch(color="#8a8a8a", label="shuffled placebo"),
                   Patch(facecolor="#444444", label="lowfrac controls (dark bar)"), Patch(facecolor="#bbbbbb", label="avgcomp controls (light bar)")], frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=3)
fig.tight_layout(); fig.savefig("figures/fig_results.pdf", bbox_inches="tight"); fig.savefig("figures/fig_results.png", dpi=220, bbox_inches="tight"); print("saved results figure")
