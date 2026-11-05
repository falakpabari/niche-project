"""Per-patient conformal coverage (90% nominal) and the depth control. Reads results/step8_conformal_outlier_*.csv.
Fig. A: coverage on the held-out patient (mean +- s.d. over 5 repeats), plain and score-scaled radius, without and with the MMD term, for all 347 genes and for the 63 SIMVI genes.
Fig. B: fraction of the held-out patient's Xenium cells flagged by the outlier score under each depth setting (3 repeats, no domain term). Usage: 27_coverage_figure.py"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "results/"; BLUE = "#12306b"; LIGHT = "#8fa6d1"; GREY = "#999999"; PAT = ["SNU18", "SNU21", "SNU25", "SNU33"]
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (gs, title) in zip(axs, [("all", "347 genes"), ("myeloid63", "63 SIMVI genes")]):
    d = pd.read_csv(f"{R}step8_conformal_outlier_{gs}.csv"); d = d[d.space == "hidden"]; x = np.arange(4); w = 0.26
    for k, (var, col, lab, alpha_) in enumerate([("none", "coverage_plain", "plain radius", BLUE), ("none", "coverage_scaled", "radius scaled by outlier score", LIGHT), ("mmd", "coverage_plain", "plain radius, MMD encoder", GREY)]):
        m = [d[(d.test_patient == p) & (d.variant == var)][col].mean() for p in PAT]; s = [d[(d.test_patient == p) & (d.variant == var)][col].std() for p in PAT]
        b = ax.bar(x + (k - 1) * w, m, w, yerr=s, color=alpha_, label=lab, capsize=2, error_kw=dict(lw=0.8))
        if k == 0:
            for xi, mi, si in zip(x, m, s): ax.text(xi - w, mi + si + 0.008, f"{mi:.2f}", ha="center", fontsize=8.5, color=BLUE)
    ax.axhline(0.9, color="black", ls="--", lw=1); ax.set_xticks(x); ax.set_xticklabels(PAT); ax.set_ylim(0.5, 1.0); ax.set_title(title, fontsize=11)
axs[0].set_ylabel("coverage on held-out patient (nominal 0.90)"); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=9, loc="lower center", ncol=3); axs[0].text(3.45, 0.905, "nominal", fontsize=8, ha="right", va="bottom")
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figures/coverage_per_patient.pdf"); fig.savefig("figures/coverage_per_patient.png", dpi=200)
sets = [("native", "native"), ("thin_snu33", "all to SNU33 depth"), ("thin_100", "all <= 100 counts"), ("thin_60", "all <= 60 counts"), ("thin_scrna", "to scRNA detection"), ("testonly_145", "test cells only, 145"), ("testonly_60", "test cells only, 60")]
fig, ax = plt.subplots(figsize=(8.5, 3.8)); x = np.arange(len(sets)); cols = {"SNU18": "#8fa6d1", "SNU21": "#555555", "SNU25": "#bbbbbb", "SNU33": BLUE}
for p in PAT:
    ys = []
    for t, _ in sets:
        d = pd.read_csv(f"{R}step8_conformal_outlier_all_{t}.csv"); d = d[(d.space == "hidden") & (d.variant == "none") & (d.repeat < 3) & (d.test_patient == p)]; ys.append(d.flagged_xenium_test.mean())
    ax.plot(x, ys, "o-", color=cols[p], lw=2 if p == "SNU33" else 1.3, label=p)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in sets], rotation=25, ha="right", fontsize=8.5); ax.set_ylabel("held-out Xenium cells flagged"); ax.set_ylim(0, 0.6); ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper right")
ax.axhline(0.10, color="black", ls=":", lw=0.8); ax.text(len(sets) - 0.6, 0.11, "calibration level 0.10", fontsize=8, ha="right")
fig.tight_layout(); fig.savefig("figures/depth_control_flags.pdf"); fig.savefig("figures/depth_control_flags.png", dpi=200); print("saved")
