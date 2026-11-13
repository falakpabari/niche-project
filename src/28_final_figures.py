"""Final-report Figures 2, 3, 4 from existing results (no new runs), in the same plain style as Fig. 1 (22_ceiling_figure.py).
Fig. 2: ceilings and recovery for the four patients; Fig. 3: scRNA agreement with the true shift (no domain term vs MMD vs conditional MMD); Fig. 4: per-patient conformal coverage and outlier flag rates.
Usage: 28_final_figures.py (from the repository root)"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "results/"; BLUE = "#12306b"; LIGHT = "#8fa6d1"; GREY = "#999999"; PAT = ["SNU21", "SNU18", "SNU25", "SNU33"]
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
SEC = {"SNU21": "SNU21", "SNU18": "S6", "SNU25": "S34", "SNU33": "SNU33"}
def mean(x): return float(pd.Series(x).mean())
def ceilings():
    c = {}
    for p in PAT:
        f = f"{R}simvi_ceiling_e100.csv" if p == "SNU21" else f"{R}simvi_ceiling_{SEC[p]}_e100.csv"; d = pd.read_csv(f); d = d[d.latent == "s"]
        n = pd.read_csv(f"{R}noise_ceiling_afea06ee.csv" if p == "SNU21" else f"{R}noise_ceiling_afea06ee_{SEC[p]}.csv")
        c[p] = dict(shift={k: d[d.holdout == k].splithalf_spearman_brown.mean() for k in ("block", "random")}, comp={k: n[n.holdout == k].splithalf_spearman_brown.mean() for k in ("block", "random")})
    return c
def mlp():
    out = {}
    for p in PAT:
        d = pd.read_csv(f"{R}step7_mlp_e100_all.csv" if p == "SNU21" else f"{R}step7_mlp_e100_{p.lower()}_all.csv"); o = {}
        for var, nm in [("knn", "kNN"), ("none", "MLP"), ("mmd", "MLP+MMD")]:
            for reg in ("block", "random"):
                for met, tg in [("r2_simvi_s", "shift"), ("r2_composition", "comp")]:
                    x = d[(d.variant == var) & (d.regime == reg) & (d.metric == met)]; o[(nm, reg, tg)] = x.value.mean()
        out[p] = o
    return out
def ot():
    o = {}
    def pick(f, metric):
        d = pd.read_csv(f); d = d[(d.method == "hier") & (d.alpha == 0.1) & (d.epsilon == 0.1) & (d.metric == metric)]
        if metric == "r2": d = d[d.graph == "delaunay_50"]    # the SIMVI-shift R2 rows are stored under graph "all"
        if "tau" in d and d.tau.nunique() > 1: d = d[d.tau == 0.1]
        return d.drop_duplicates("repeat").value.mean()
    o[("SNU21", "block", "comp")] = pick(f"{R}step5_ot_d69dc255_block2.csv", "r2"); o[("SNU21", "random", "comp")] = pick(f"{R}step5_ot_d69dc255_random.csv", "r2")
    o[("SNU21", "block", "shift")] = pick(f"{R}step5_ot_d69dc255_simvi_block_e100.csv", "r2_simvi_s"); o[("SNU21", "random", "shift")] = pick(f"{R}step5_ot_d69dc255_simvi_random_e100.csv", "r2_simvi_s")
    for p in ["SNU18", "SNU25", "SNU33"]: o[(p, "block", "comp")] = pick(f"{R}step5_ot_d69dc255_{SEC[p]}.csv", "r2")
    return o
def fig2():
    C = ceilings(); M = mlp(); O = ot(); fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True)
    tg_name = {"comp": "Neighborhood composition", "shift": "SIMVI spatial shift (own SIMVI, within patient)"}
    for r, reg in enumerate(["block", "random"]):
        for c_, tg in enumerate(["comp", "shift"]):
            ax = axs[r, c_]; x = np.arange(4); w = 0.26
            for k, (nm, col) in enumerate([("kNN", GREY), ("OT", LIGHT), ("MLP", BLUE)]):
                ys = [(M[p][(nm, reg, tg)] if nm != "OT" else O.get((p, reg, tg), np.nan)) for p in PAT]
                ax.bar(x + (k - 1) * w, [0 if np.isnan(v) else v for v in ys], w, color=col, label={"kNN": "kNN regression", "OT": "optimal transport", "MLP": "MLP encoder"}[nm])
                if nm == "OT":
                    for xi, v in zip(x, ys):
                        if np.isnan(v): ax.text(xi, 0.02, "OT\nnot run", ha="center", va="bottom", fontsize=7, color="#444444")
            for xi, p in zip(x, PAT):
                cv = C[p][tg][reg]; ax.plot([xi - 0.42, xi + 0.42], [cv, cv], color="black", ls="--", lw=1.1); ax.text(xi + 0.43, cv, f"{cv:.2f}", fontsize=8, va="center")
            ax.set_xticks(x); ax.set_xticklabels(PAT); ax.set_ylim(0, 1.0 if tg == "shift" else 0.75); ax.set_title(f"{tg_name[tg]}, {reg} holdout", fontsize=10)
            if c_ == 0: ax.set_ylabel("R$^2$ on held-out cells")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.045, "dashed line: split-half noise ceiling of that patient and target (Spearman-Brown); kNN here is the PCA-30, k = 15 variant of the encoder script for all four patients (Fig. 1 uses the landmark pipeline's kNN).", ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/fig2_ceiling_recovery.pdf"); fig.savefig("figures/fig2_ceiling_recovery.png", dpi=200); plt.close(fig)
def fig3():
    files = {"SNU21": f"{R}step10_scrna_shift_e100_all_cmmd.csv", "SNU18": f"{R}step10_scrna_shift_e100_snu18_all_cmmd_snu18.csv", "SNU25": f"{R}step10_scrna_shift_e100_snu25_all_cmmd_snu25.csv", "SNU33": f"{R}step10_scrna_shift_e100_snu33_all_cmmd_snu33.csv"}
    ren = {"w1norm_sub_mean": "w1_norm", "w1_subnorm_sub_mean": "w1_sub"}; fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True); x = np.arange(4); w = 0.26; tab = []
    for ax, col, title in [(axs[0], "w1_norm", "all scRNA cells"), (axs[1], "w1_sub", "within matched subtypes")]:
        for k, (var, colr, lab) in enumerate([("none", GREY, "no domain term"), ("mmd", LIGHT, "MMD"), ("cmmd", BLUE, "subtype-conditional MMD")]):
            m, s = [], []
            for p in PAT:
                d = pd.read_csv(files[p]).rename(columns=ren); d = d[(d.target == "shift") & d.reference.str.startswith("true Xenium shift") & (d.variant == var)]
                g = d.groupby("repeat")[col].mean(); m.append(g.mean()); s.append(g.std()); tab.append(dict(patient=p, variant=var, view=title, mean=g.mean(), sd=g.std(), n_repeats=len(g)))
            ax.bar(x + (k - 1) * w, m, w, yerr=s, color=colr, label=lab, capsize=2, error_kw=dict(lw=0.8))
        ax.set_xticks(x); ax.set_xticklabels(PAT); ax.set_title(title, fontsize=10.5); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("distance to true Xenium shift distribution\n(normalized Wasserstein; 0 = identical)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "Each patient: own SIMVI, own scRNA, within patient; mean +- s.d. over 3 repeats. The subtype labels drive both the conditional penalty and the within-subtype metric (favorable case for it).", ha="center", fontsize=7.5, color="#333333")
    fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig("figures/fig3_scrna_agreement.pdf"); fig.savefig("figures/fig3_scrna_agreement.png", dpi=200); plt.close(fig); pd.DataFrame(tab).to_csv("results/fig3_scrna_agreement_table.csv", index=False)
def fig4():
    d = pd.read_csv(f"{R}step8_conformal_outlier_all.csv"); d = d[d.space == "hidden"]; order = ["SNU18", "SNU21", "SNU25", "SNU33"]; fig, axs = plt.subplots(1, 2, figsize=(11, 3.9)); x = np.arange(4); tab = []
    ax = axs[0]; w = 0.26
    for k, (var, col, lab, c_) in enumerate([("none", "coverage_plain", "plain radius", BLUE), ("none", "coverage_scaled", "scaled by outlier score", LIGHT), ("mmd", "coverage_plain", "plain radius, MMD encoder", GREY)]):
        m = [d[(d.test_patient == p) & (d.variant == var)][col].mean() for p in order]; s = [d[(d.test_patient == p) & (d.variant == var)][col].std() for p in order]
        ax.bar(x + (k - 1) * w, m, w, yerr=s, color=c_, label=lab, capsize=2, error_kw=dict(lw=0.8))
        for p, mi, si in zip(order, m, s): tab.append(dict(panel="coverage", patient=p, variant=var, measure=col, mean=mi, sd=si))
    ax.axhline(0.9, color="black", ls="--", lw=1); ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylim(0.5, 1.0); ax.set_ylabel("coverage on held-out patient (nominal 0.90)"); ax.set_title("Conformal coverage, Xenium (composition region)", fontsize=10.5); hl, ll = ax.get_legend_handles_labels()
    ax = axs[1]; w = 0.2
    for k, (var, col, lab, c_) in enumerate([("none", "flagged_xenium_test", "held-out Xenium", BLUE), ("mmd", "flagged_xenium_test", "held-out Xenium, MMD", LIGHT), ("none", "flagged_scrna_test", "scRNA", GREY), ("mmd", "flagged_scrna_test", "scRNA, MMD", "#cccccc")]):
        m = [d[(d.test_patient == p) & (d.variant == var)][col].mean() for p in order]; s = [d[(d.test_patient == p) & (d.variant == var)][col].std() for p in order]
        ax.bar(x + (k - 1.5) * w, m, w, yerr=s, color=c_, label=lab, capsize=2, error_kw=dict(lw=0.8))
        for p, mi, si in zip(order, m, s): tab.append(dict(panel="flags", patient=p, variant=var, measure=col, mean=mi, sd=si))
    ax.axhline(0.10, color="black", ls=":", lw=1, label="level 0.10 on calibration cells"); ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylim(0, 1.0); ax.set_ylabel("fraction flagged by the outlier score"); ax.set_title("Outlier flags (encoder space)", fontsize=10.5); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.legend(hl, ll, loc="lower left", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.04, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figures/fig4_coverage_flags.pdf"); fig.savefig("figures/fig4_coverage_flags.png", dpi=200); plt.close(fig); pd.DataFrame(tab).to_csv("results/fig4_coverage_flags_table.csv", index=False)
if __name__ == "__main__":
    fig2(); fig3(); fig4(); print("saved fig2, fig3, fig4")
