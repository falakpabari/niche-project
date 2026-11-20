"""Figures for josh_report.tex, all drawn from CSVs in ../results (plain matplotlib, default font and style, no titles inside panels; panel letters only).
Writes PNGs into figures/. Fig 1a, 1b and 5a use the per-cell tables written by src/30_export_cell_tables.py (run once on the VM, one seed)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(R, f))
PAT = ["SNU18", "SNU21", "SNU25", "SNU33"]
CEIL = {"SNU18": "simvi_ceiling_S6_e100.csv", "SNU21": "simvi_ceiling_e100.csv", "SNU25": "simvi_ceiling_S34_e100.csv", "SNU33": "simvi_ceiling_SNU33_e100.csv"}
MLP = {"SNU18": "step7_mlp_e100_snu18_{}.csv", "SNU21": "step7_mlp_e100_{}.csv", "SNU25": "step7_mlp_e100_snu25_{}.csv", "SNU33": "step7_mlp_e100_snu33_{}.csv"}
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
def letter(ax, s, x=-0.12, y=1.04): ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
def save(fig, name): fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight"); plt.close(fig); print("wrote", name)

def ceiling(p, regime):
    c = rd(CEIL[p]); c = c[(c.latent == "s") & (c.holdout == regime)]; return c.splithalf_spearman_brown.mean()
def enc_fraction(p, regime, variant, gene="all"):
    m = rd(MLP[p].format(gene)); m = m[(m.metric == "r2_simvi_s") & (m.regime == regime) & (m.variant == variant)].sort_values("repeat").value.values / ceiling(p, regime); return m.mean(), m.std()

# ------------------------------------------------------------------ Fig 1
def fig1():
    cells = rd("fig1_snu21_cells.csv"); win = rd("fig1_window_cells.csv"); edg = rd("fig1_window_edges.csv")
    fig = plt.figure(figsize=(6.5, 3.8)); gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.2], hspace=0.38, wspace=0.12)
    ax = fig.add_subplot(gs[0, :]); other = cells[~cells.is_myeloid]; my = cells[cells.is_myeloid & cells.shift_norm.notna()]
    ax.scatter(other.x, other.y, s=0.15, c="0.8", linewidths=0, rasterized=True)
    sc = ax.scatter(my.x, my.y, s=0.5, c=my.shift_norm, cmap="viridis", vmin=my.shift_norm.quantile(0.02), vmax=my.shift_norm.quantile(0.98), linewidths=0, rasterized=True)
    x0, y0 = win.x.min(), win.y.min(); ax.add_patch(plt.Rectangle((x0, y0), 300, 300, fill=False, ec="red", lw=1.0))
    ax.set_aspect("equal"); ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)"); letter(ax, "a", x=-0.07)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01); cb.set_label("SIMVI shift magnitude (L2 norm)")
    ax2 = fig.add_subplot(gs[1, 0])
    for _, e in edg.iterrows(): ax2.plot([e.x1, e.x2], [e.y1, e.y2], color="0.45", lw=0.6, zorder=1)
    nm = win[~win.is_myeloid]; mm = win[win.is_myeloid]
    ax2.scatter(nm.x, nm.y, s=8, c="0.5", linewidths=0, zorder=2, label="other cells"); ax2.scatter(mm.x, mm.y, s=12, c="tab:orange", linewidths=0, zorder=3, label="myeloid cells")
    ax2.set_xlim(x0, x0 + 300); ax2.set_ylim(y0, y0 + 300); ax2.set_aspect("equal"); ax2.set_xlabel("x (um)"); ax2.set_ylabel("y (um)"); ax2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6, frameon=False, borderaxespad=0.2, markerscale=1.0); letter(ax2, "b", x=-0.3, y=1.12)
    ax3 = fig.add_subplot(gs[1, 1]); ax3.axis("off"); letter(ax3, "c", x=0.0, y=1.12)
    def box(x, y, w, h, t, fc="white"):
        ax3.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", ec="black", fc=fc, lw=0.8)); ax3.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.2)
    def arrow(x1, y1, x2, y2, ls="-"): ax3.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black", ls=ls))
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    box(0.00, 0.40, 0.20, 0.24, "Xenium\nmyeloid cell\nexpression"); box(0.27, 0.40, 0.16, 0.24, "MLP\nencoder"); box(0.50, 0.40, 0.21, 0.24, "predicted\nniche shift\n(20 dims)"); box(0.79, 0.40, 0.21, 0.24, "split conformal\nand outlier\nflag", fc="0.93")
    box(0.20, 0.76, 0.30, 0.20, "MMD term on\nmatched scRNA", fc="0.93"); box(0.19, 0.04, 0.32, 0.20, "SIMVI shift\n(training target)", fc="0.93")
    arrow(0.20, 0.52, 0.27, 0.52); arrow(0.43, 0.52, 0.50, 0.52); arrow(0.71, 0.52, 0.79, 0.52); arrow(0.35, 0.76, 0.35, 0.64, ls="--"); arrow(0.35, 0.24, 0.35, 0.40, ls="--")
    ax3.text(0.58, 0.20, "dashed arrows: training only.\nAt test time the input is the\nexpression of a dissociated scRNA cell.", fontsize=6, va="top")
    save(fig, "fig1_overview")

# ------------------------------------------------------------------ Fig 2
def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.35))
    nc = rd("noise_ceiling_afea06ee.csv"); nc = nc[nc.holdout == "block"].splithalf_spearman_brown; lt = rd("lynx_snu21_targets.csv"); lt = lt[lt.regime == "block"].t_ceiling_sb
    labels = ["composition\n(SNU21)"] + [f"shift\n{p}" for p in PAT] + ["LYNX\npseudotime"]
    vals = [nc.mean()] + [ceiling(p, "block") for p in PAT] + [lt.mean()]
    errs = [nc.std()] + [rd(CEIL[p]).query("latent == 's' and holdout == 'block'").splithalf_spearman_brown.std() for p in PAT] + [lt.std()]
    ax = axs[0]; ax.bar(range(len(vals)), vals, yerr=errs, color="0.6", capsize=2, lw=0.5); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right"); ax.set_ylabel("noise ceiling (Spearman-Brown)"); ax.set_ylim(0, 1.08); letter(ax, "a")
    ax = axs[1]
    # composition SNU21: encoder, kNN from the encoder script; OT and cell-type from step 5/4; shift: encoder and kNN per patient, OT for SNU21 only; LYNX: kNN only
    m = rd("step7_mlp_e100_all.csv"); mc = m[(m.metric == "r2_composition") & (m.regime == "block")]
    cc = nc.mean()
    def frac(df, v, ceil): x = df[df.variant == v].sort_values("repeat").value.values / ceil; return x.mean(), x.std()
    ot = rd("step5_ot_d69dc255.csv"); oth = ot[(ot.method == "hier") & (ot.metric == "r2") & (ot.graph == "delaunay_50") & (ot.structure == "euclid") & (ot.epsilon == 0.1) & (ot.tau == 0.1) & (ot.alpha == 0.1)].value.values / cc
    b4 = rd("step4_baselines_afea06ee.csv"); b4 = b4[(b4["mode"] == "count") & (b4.graph == "delaunay_50") & (b4.metric == "r2")]; ctl = b4[b4.method == "cell-type-only"].value.values / cc
    series = {"encoder": [frac(mc, "none", cc)], "kNN": [frac(mc, "knn", cc)], "OT": [(oth.mean(), oth.std())], "cell type only": [(ctl.mean(), ctl.std())]}
    ob = rd("step5_ot_d69dc255_simvi_block_e100.csv"); otx = ob[(ob.method == "hier") & (ob.metric == "r2_simvi_s")].value.values / ceiling("SNU21", "block")
    for p in PAT:
        e = enc_fraction(p, "block", "none"); k = enc_fraction(p, "block", "knn"); series["encoder"].append(e); series["kNN"].append(k); series["OT"].append((otx.mean(), otx.std()) if p == "SNU21" else (np.nan, 0)); series["cell type only"].append((np.nan, 0))
    lh = rd("lynx_he_on_targets.csv"); lh = lh[lh.regime == "block"]; lk = lh.t_knn_r2.values / lh.t_splithalf_r2.values
    series["encoder"].append((np.nan, 0)); series["kNN"].append((lk.mean(), lk.std())); series["OT"].append((np.nan, 0)); series["cell type only"].append((np.nan, 0))
    w = 0.2
    for j, (k, v) in enumerate(series.items()):
        ax.bar(np.arange(len(v)) + (j - 1.5) * w, [a for a, _ in v], w, yerr=[s for _, s in v], capsize=1.5, label=k, lw=0.5, error_kw=dict(lw=0.6))
    ax.axhline(1, color="k", lw=0.6, ls="--"); ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right"); ax.set_ylabel("fraction of ceiling (block holdout)"); ax.legend(fontsize=6, ncol=2, loc="lower left"); letter(ax, "b")
    save(fig, "fig2_ceiling")

# ------------------------------------------------------------------ Fig 3
def fig3():
    fig = plt.figure(figsize=(6.5, 3.9)); gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.38)
    ax = fig.add_subplot(gs[0, :]); w = 0.1; xs = np.arange(len(PAT)); cols = {"encoder": "tab:blue", "kNN": "tab:orange", "OT": "tab:green"}
    for j, (meth, v) in enumerate([("encoder", "none"), ("kNN", "knn")]):
        for r, (reg, hatch) in enumerate([("block", None), ("random", "//")]):
            vals = [enc_fraction(p, reg, v) for p in PAT]
            ax.bar(xs + (j * 2 + r - 2.5 + 0.5) * w * 1.6 - 0.0, [a for a, _ in vals], w * 1.5, yerr=[s for _, s in vals], color=cols[meth], hatch=hatch, edgecolor="white" if hatch else cols[meth], capsize=1.5, lw=0.5, label=f"{meth}, {reg}")
    for r, (reg, hatch) in enumerate([("block", None), ("random", "//")]):
        o = rd(f"step5_ot_d69dc255_simvi_{reg}_e100.csv"); o = o[(o.method == "hier") & (o.metric == "r2_simvi_s")].value.values / ceiling("SNU21", reg)
        ax.bar(1 + (4 + r - 2.5 + 0.5) * w * 1.6, o.mean(), w * 1.5, yerr=o.std(), color=cols["OT"], hatch=hatch, edgecolor="white" if hatch else cols["OT"], capsize=1.5, lw=0.5, label=f"OT, {reg} (SNU21 only)")
    ax.axhline(1, color="k", lw=0.6, ls="--"); ax.set_xticks(xs); ax.set_xticklabels(PAT); ax.set_ylabel("fraction of shift ceiling"); ax.set_ylim(0, 1.05); ax.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False); letter(ax, "a", x=-0.05, y=1.18)
    ax = fig.add_subplot(gs[1, 0]); h = rd("step9_heldout_sections_S34_all.csv"); meths = [("MLP encoder", "encoder"), ("kNN regression (Harmony space)", "kNN"), ("OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)", "OT"), ("cell-type-only", "cell type only")]
    for j, (mn, lab) in enumerate(meths):
        v = [h[(h.method == mn) & (h.test == t)].fraction for t in ("S1", "S2", "S5")]; ax.bar(np.arange(3) + (j - 1.5) * 0.2, [x.mean() for x in v], 0.2, yerr=[x.std() for x in v], capsize=1.5, lw=0.5, label=lab, error_kw=dict(lw=0.6))
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(3)); ax.set_xticklabels(["S1", "S2", "S5"]); ax.set_xlabel("held-out SNU25 section"); ax.set_ylabel("fraction of section ceiling"); ax.set_ylim(-0.8, 1.0); ax.legend(fontsize=6, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0)); letter(ax, "b", x=-0.22, y=1.18)
    ax = fig.add_subplot(gs[1, 1])
    for j, (gene, lab, hatch) in enumerate([("all", "347 genes", None), ("excluded", "284 genes SIMVI never saw", "//")]):
        for r, reg in enumerate(["block", "random"]):
            v = [enc_fraction(p, reg, "none", gene) for p in PAT]; ax.bar(xs + (j * 2 + r - 1.5) * 0.2, [a for a, _ in v], 0.2, yerr=[s for _, s in v], capsize=1.5, color=["tab:blue", "tab:cyan"][r], hatch=hatch, edgecolor="white" if hatch else None, lw=0.5, label=f"{lab}, {reg}")
    ax.set_xticks(xs); ax.set_xticklabels(PAT, fontsize=7); ax.set_ylabel("encoder fraction of shift ceiling"); ax.set_ylim(0, 1.0); ax.legend(fontsize=5.5, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0)); letter(ax, "c", x=-0.3, y=1.18)
    save(fig, "fig3_replication")

# ------------------------------------------------------------------ Fig 4
def fig4():
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.2), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]; ub = rd("step5_ot_d69dc255.csv"); ba = rd("step5_ot_011612f9.csv")
    q = lambda d: d[(d.method == "hier") & (d.metric == "r2") & (d.graph == "delaunay_50") & (d.structure == "euclid") & (d.epsilon == 0.1)]
    u = q(ub); u = u[u.tau == 0.1].groupby("alpha").value.agg(["mean", "std"]); b = q(ba).groupby("alpha").value.agg(["mean", "std"])
    ax.errorbar(u.index, u["mean"], u["std"], marker="o", ms=3, lw=0.8, capsize=1.5, label="SNU21, unbalanced"); ax.errorbar(b.index, b["mean"], b["std"], marker="s", ms=3, lw=0.8, capsize=1.5, label="SNU21, balanced")
    for f, nm in (("step5_ot_d69dc255_S6.csv", "SNU18"), ("step5_ot_d69dc255_S34.csv", "SNU25"), ("step5_ot_d69dc255_SNU33.csv", "SNU33")):
        try:
            d = rd(f); d = d[(d.method == "hier") & (d.metric == "r2") & (d.graph == "delaunay_50")]
            if d.alpha.nunique() > 1: g = d.groupby("alpha").value.mean(); ax.plot(g.index, g.values, marker="^", ms=3, lw=0.8, ls=":", label=nm)
        except Exception: pass
    ax.set_xlabel("structure weight alpha"); ax.set_ylabel("composition R2 (held-out cells)"); ax.legend(fontsize=5.5, frameon=False); letter(ax, "a", x=-0.28)
    ax = axs[1]; rc = rd("step5_ot_d69dc255_random.csv"); rc = rc[(rc.metric == "loc_err_median_um") & (rc.holdout == "random")]
    for mth, st in (("hier", "-"), ("flat", "--")):
        g = rc[rc.method == mth].groupby("alpha").value.agg(["mean", "std"]); ax.errorbar(g.index, g["mean"], g["std"], marker="o", ms=3, lw=0.8, ls=st, capsize=1.5, label=f"OT {mth}")
    for mth, st, lab in (("permuted-landmarks", ":", "random landmark"), ("knn-regression-full", "-.", "kNN")):
        v = rc[rc.method == mth].value.mean(); ax.axhline(v, color="0.4", ls=st, lw=0.7, label=lab)
    ax.set_xlabel("structure weight alpha"); ax.set_ylabel("median location error (um)"); ax.legend(fontsize=5.5, frameon=False); letter(ax, "b", x=-0.28)
    ax = axs[2]; mc = rd("moscot_crosscheck.csv"); lab = [f"a={a:g}\ne={e:g}" for a, e in zip(mc.alpha, mc.epsilon)]
    ax.bar(range(len(mc)), mc.plan_corr, color="0.55"); ax.set_xticks(range(len(mc))); ax.set_xticklabels(lab, fontsize=5.5); ax.set_ylim(0, 1.05); ax.set_ylabel("plan correlation, moscot vs ours"); letter(ax, "c", x=-0.28)
    save(fig, "fig4_ot_geometry")

# ------------------------------------------------------------------ Fig 5
def w1(a, b): q = np.linspace(0, 1, 200); return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))
def fig5():
    cn = rd("cell_shift_norms_e100.csv"); f3 = rd("fig3_scrna_agreement_table.csv"); fig = plt.figure(figsize=(6.5, 4.8)); gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.95, wspace=0.7)
    bins = np.linspace(0, 8, 41)
    for i, p in enumerate(PAT):
        ax = fig.add_subplot(gs[0, i]); xt = cn[(cn.patient == p) & (cn.variant == "mmd") & (cn.source == ("Xenium true" if p == "SNU21" else "Xenium predicted"))].shift_norm.values; sd = xt.std(); wv = {}
        for v, ls in (("none", ":"), ("mmd", "-")):
            s_ = cn[(cn.patient == p) & (cn.variant == v) & (cn.source == "scRNA predicted")].shift_norm.values; wv[v] = w1(s_, xt) / sd; ax.hist(s_, bins, density=True, histtype="step", lw=1.0, ls=ls, color={"none": "tab:blue", "mmd": "tab:orange"}[v])
        ax.hist(xt, bins, density=True, color="0.75", alpha=0.7)
        ax.set_xlabel("shift norm"); ax.set_yticks([]); ax.set_ylim(0, ax.get_ylim()[1] * 1.9); ax.set_title(p, fontsize=7, pad=2); ax.text(0.97, 0.96, f"W1/sd\nno domain term {wv['none']:.2f}\nMMD {wv['mmd']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=5.2)
        if i == 0: letter(ax, "a", x=-0.2, y=1.12)
    from matplotlib.lines import Line2D; from matplotlib.patches import Patch
    hs = [Line2D([0], [0], color="tab:blue", ls=":", lw=1.0), Line2D([0], [0], color="tab:orange", lw=1.0), Patch(fc="0.75", alpha=0.7)]
    fig.legend(hs, ["scRNA, no domain term", "scRNA, MMD", "Xenium (true shift for SNU21, predicted shift for the others)"], loc="center", bbox_to_anchor=(0.5, 0.505), ncol=3, fontsize=6, frameon=False, handlelength=1.6, columnspacing=1.2)
    ax = fig.add_subplot(gs[1, :2]); f3s = f3[f3.view == "within matched subtypes"].set_index(["patient", "variant"]); xs = np.arange(4)
    for j, (v, lab) in enumerate([("none", "no domain term"), ("mmd", "MMD"), ("cmmd", "subtype-conditional MMD")]):
        ax.bar(xs + (j - 1) * 0.27, [f3s.loc[(p, v), "mean"] for p in PAT], 0.27, yerr=[f3s.loc[(p, v), "sd"] for p in PAT], capsize=1.5, lw=0.5, label=lab, error_kw=dict(lw=0.6))
    ax.set_xticks(xs); ax.set_xticklabels(PAT); ax.set_ylabel("within-subtype distance (sd)"); ax.set_ylim(0, 1.3); ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper center", columnspacing=0.8, handlelength=1.0); letter(ax, "b", x=-0.3)
    ax = fig.add_subplot(gs[1, 2:]); rng = np.random.default_rng(0)
    for j, v in enumerate(["none", "mmd"]):
        sc_, rf = [], []
        for p in PAT:
            x = cn[(cn.patient == p) & (cn.variant == v) & (cn.source == "Xenium predicted")].shift_norm.values; s = cn[(cn.patient == p) & (cn.variant == v) & (cn.source == "scRNA predicted")].shift_norm.values; sd = x.std()
            sc_.append(w1(s, x) / sd); rf.append(np.mean([(lambda i: w1(x[i[: len(x) // 2]], x[i[len(x) // 2:]]) / sd)(rng.permutation(len(x))) for _ in range(20)]))
        ax.bar(xs + (j - 1) * 0.27, sc_, 0.27, label=["scRNA, no domain term", "scRNA, MMD"][j])
        if j == 1: ax.bar(xs + 0.27, rf, 0.27, color="0.4", label="Xenium halves")
    ax.set_xticks(xs); ax.set_xticklabels(PAT); ax.set_ylabel("W1 of shift norm / sd"); ax.set_ylim(0, 1.3); ax.legend(fontsize=5.5, frameon=False, loc="upper center"); letter(ax, "c", x=-0.3)
    save(fig, "fig5_transfer")

# ------------------------------------------------------------------ Fig 6
def fig6():
    f4 = rd("fig4_coverage_flags_table.csv").set_index(["panel", "patient", "variant", "measure"]); fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.2), gridspec_kw=dict(wspace=0.5)); xs = np.arange(4)
    ax = axs[0]; ax.bar(xs, [f4.loc[("coverage", p, "none", "coverage_plain"), "mean"] for p in PAT], yerr=[f4.loc[("coverage", p, "none", "coverage_plain"), "sd"] for p in PAT], color="0.6", capsize=2, lw=0.5)
    ax.axhline(0.9, color="red", ls="--", lw=0.8); ax.set_ylim(0.6, 1.0); ax.set_xticks(xs); ax.set_xticklabels(PAT, fontsize=6, rotation=45, ha="right"); ax.set_ylabel("coverage, held-out Xenium"); letter(ax, "a", x=-0.3)
    cf = rd("step8_conformal_outlier_all_native.csv"); cf = cf[(cf.variant == "none") & (cf.space == "hidden")].assign(r=lambda d: d.width_scaled_scrna / d.radius_scaled); g = cf.groupby("test_patient").r.agg(["mean", "std"]).loc[PAT]
    ax = axs[1]; ax.bar(xs, g["mean"], yerr=g["std"], color="0.6", capsize=2, lw=0.5); ax.axhline(1, color="k", ls="--", lw=0.8); ax.set_ylim(0.8, 1.2); ax.set_xticks(xs); ax.set_xticklabels(PAT, fontsize=6, rotation=45, ha="right"); ax.set_ylabel("interval width, scRNA / Xenium"); letter(ax, "b", x=-0.3)
    ax = axs[2]
    for j, (v, lab, c) in enumerate([("mmd", "scRNA (MMD)", "tab:red"), ("mmd", "held-out Xenium (MMD)", "tab:blue")]):
        m = "flagged_scrna_test" if j == 0 else "flagged_xenium_test"; ax.errorbar(xs + (j - 0.5) * 0.18, [100 * f4.loc[("flags", p, v, m), "mean"] for p in PAT], [100 * f4.loc[("flags", p, v, m), "sd"] for p in PAT], fmt="o", color=c, ms=4, capsize=1.5, label=lab)
    dep = {"thin to SNU33 depth": "step8_conformal_outlier_all_thin_snu33.csv", "thin to 100 counts": "step8_conformal_outlier_all_thin_100.csv", "thin to 60 counts": "step8_conformal_outlier_all_thin_60.csv"}
    for k, (lab, f) in enumerate(dep.items()):
        d = rd(f); d = d[(d.variant == "none") & (d.space == "hidden")].groupby("test_patient").flagged_xenium_test.mean().loc[PAT]; ax.plot(xs + (k - 1) * 0.07 + 0.25, 100 * d.values, "o", mfc="none", mec="tab:blue", ms=4, mew=0.8, label="Xenium, depth-thinned (three settings)" if k == 0 else None)
    nat = rd("step8_conformal_outlier_all_native.csv"); nat = nat[(nat.variant == "none") & (nat.space == "hidden")].groupby("test_patient").flagged_xenium_test.mean().loc[PAT]; ax.plot(xs + 0.5, 100 * nat.values, "_", color="tab:blue", ms=7, mew=1.0, label="Xenium native depth, no domain term")
    ax.set_xticks(xs); ax.set_xticklabels(PAT, fontsize=6, rotation=45, ha="right"); ax.set_ylabel("cells flagged (%)"); ax.set_ylim(0, 80); ax.legend(fontsize=5, frameon=False, loc="upper left"); letter(ax, "c", x=-0.3)
    save(fig, "fig6_abstention")

# ------------------------------------------------------------------ supplementary
def figs1():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.2), gridspec_kw=dict(wspace=0.5)); ag = rd("niche_ari_across_graphs_72afaae2.csv"); ag = ag[ag.n_cells > 100000]
    piv = ag.pivot_table(index="reference", columns="setting", values="ari"); ax = axs[0]; pv = np.ma.masked_where(piv.values > 0.999, piv.values); im = ax.imshow(pv, vmin=0, vmax=0.5, cmap="viridis", aspect="auto"); ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=90, fontsize=5.5); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=6)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            if piv.values[i, j] < 0.999: ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=4.5, color="w")
    letter(ax, "a", x=-0.3); fig.colorbar(im, ax=ax, fraction=0.03, label="ARI")
    ax = axs[1]; pa = rd("niche_ari_across_patients_72afaae2.csv").set_index("fit_on"); im = ax.imshow(pa.values.astype(float), vmin=0, vmax=1, cmap="viridis"); ax.set_xticks(range(4)); ax.set_xticklabels(pa.columns, fontsize=6, rotation=45); ax.set_yticks(range(4)); ax.set_yticklabels(pa.index, fontsize=6); ax.set_xlabel("patient clustered"); ax.set_ylabel("niches fit on")
    for i in range(4):
        for j in range(4):
            if i != j: ax.text(j, i, f"{pa.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
    letter(ax, "b", x=-0.3); fig.colorbar(im, ax=ax, fraction=0.04, label="ARI"); save(fig, "figS1_niche_instability")

def figs2():
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.3), gridspec_kw=dict(wspace=0.4)); runs = [("H&E, seed 42", "lynx_he_on"), ("null, seed 42", "lynx_null_on"), ("null, seed 43", "lynx_null_on_s43"), ("null, seed 44", "lynx_null_on_s44")]
    ax = axs[0]; xs = np.arange(len(runs))
    for j, reg in enumerate(["block", "random"]):
        v = []
        for _, f in runs: d = rd(f + "_targets.csv"); d = d[d.regime == reg]; v.append((d.t_knn_r2.values / d.t_splithalf_r2.values).mean())
        ax.bar(xs + (j - 0.5) * 0.35, v, 0.35, label=f"kNN, {reg} holdout")
    ax.axhline(1, color="k", ls="--", lw=0.6); ax.set_xticks(xs); ax.set_xticklabels([r[0] for r in runs], rotation=30, ha="right", fontsize=6); ax.set_ylabel("kNN R2 / split-half R2 of pseudotime"); ax.legend(fontsize=6, frameon=False); letter(ax, "a", x=-0.2)
    ax = axs[1]; e = []
    for _, f in runs: s = rd(f + "_stats.csv"); e.append(float(s[s.analysis.str.contains("association of pseudotime with anatomical") & s.subset.str.startswith("all cells")].value.iloc[0]))
    ax.bar(xs, e, color=["tab:red", "0.6", "0.6", "0.6"]); ax.set_xticks(xs); ax.set_xticklabels([r[0] for r in runs], rotation=30, ha="right", fontsize=6); ax.set_ylabel("eta squared, pseudotime vs anatomical label"); letter(ax, "b", x=-0.2); save(fig, "figS2_lynx")

if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, figs1, figs2):
        try: f()
        except Exception as ex: print("FAILED", f.__name__, repr(ex)); raise
