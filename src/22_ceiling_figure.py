"""Validation figure: R² of each method for the composition target and for the SIMVI spatial shift, against the noise ceiling (Spearman-Brown split-half reliability), block and random holdout.
Reads results/*.csv (MLP encoder results are added when present). Usage: 22_ceiling_figure.py [simvi_tag]  (tag of the SIMVI-target OT/kNN files, default simvi; MLP file tag, default e50)"""
import sys, glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "results/"; H4 = "afea06ee"; H5 = "d69dc255"; mlp_tag = sys.argv[1] if len(sys.argv) > 1 else "e50"; BLUE = "#12306b"; LIGHT = "#8fa6d1"
def mean(x): return float(pd.Series(x).mean())
def r2(d, method, graph="delaunay_50"): x = d[(d.method == method) & (d.metric == "r2") & (d.graph == graph)].drop_duplicates("repeat"); return mean(x.value)
s4 = pd.read_csv(f"{R}step4_baselines_{H4}.csv"); s4 = s4[s4["mode"] == "exclude"]; blk = pd.read_csv(f"{R}step5_ot_{H5}_block2.csv"); rnd = pd.read_csv(f"{R}step5_ot_{H5}_random.csv")
bal = pd.read_csv(f"{R}step5_ot_011612f9.csv"); bal["tau"] = bal["tau"].fillna(1.0) if "tau" in bal else 1.0
def otbest(d, m): x = d[(d.method == m) & (d.alpha == 0.1) & (d.epsilon == 0.1) & (d.metric == "r2") & (d.graph == "delaunay_50")].drop_duplicates("repeat"); return mean(x.value)
balbest = mean(bal[(bal.method == "hier") & (bal.structure == "euclid") & (bal.alpha == 0.3) & (bal.epsilon == 0.1) & (bal.tau == 1.0) & (bal.metric == "r2") & (bal.graph == "delaunay_50")].drop_duplicates("repeat").value)
cl = pd.read_csv(f"{R}noise_ceiling_{H4}.csv"); ce = {k: cl[cl.holdout == k].splithalf_spearman_brown.mean() for k in ("block", "random")}
sfx = "_e100" if mlp_tag == "e100" else ""
sv = pd.read_csv(f"{R}simvi_ceiling{sfx}.csv"); sv = sv[sv.latent == "s"]; cs = {k: sv[sv.holdout == k].splithalf_spearman_brown.mean() for k in ("block", "random")}
comp = {"cell-type only": (r2(s4, "cell-type-only"), np.nan), "nearest centroid": (r2(s4, "nearest-centroid"), np.nan), "OT, balanced (best)": (balbest, np.nan),
        "OT, unbalanced": (otbest(blk, "hier"), otbest(rnd, "hier")), "kNN regression": (r2(s4, "knn-regression"), r2(rnd, "knn-regression-full"))}
simv = {}
for reg, f in [("block", f"{R}step5_ot_{H5}_simvi_block{sfx}.csv"), ("random", f"{R}step5_ot_{H5}_simvi_random{sfx}.csv")]:
    if not os.path.exists(f): continue
    d = pd.read_csv(f); g = lambda m: mean(d[(d.method == m) & (d.metric == "r2_simvi_s")].drop_duplicates("repeat").value)
    for nm, m in [("OT, unbalanced", "hier"), ("kNN regression", "knn-regression-full")]: simv.setdefault(nm, [np.nan, np.nan])[0 if reg == "block" else 1] = g(m)
mlp_files = sorted(glob.glob(f"{R}step7_mlp_{mlp_tag}_*.csv"))
for f in mlp_files:
    gs = os.path.basename(f).replace(f"step7_mlp_{mlp_tag}_", "").replace(".csv", ""); d = pd.read_csv(f)
    for var, nm in [("none", "MLP encoder"), ("mmd", "MLP + MMD")]:
        for metric, store in [("r2_simvi_s", simv), ("r2_composition", comp)]:
            vals = []
            for reg in ("block", "random"):
                x = d[(d.variant == var) & (d.regime == reg) & (d.metric == metric)]; vals.append(mean(x.value) if len(x) else np.nan)
            lab = f"{nm} ({'all genes' if gs == 'all' else '63 genes'})"; store[lab] = tuple(vals) if store is comp else vals
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
for ax, data, title, ceil in [(axs[0], comp, "Neighborhood composition", ce), (axs[1], simv, "SIMVI spatial shift", cs)]:
    names = list(data.keys()); x = np.arange(len(names)); b = [data[n][0] for n in names]; r = [data[n][1] for n in names]
    ax.bar(x - 0.2, b, 0.38, color=BLUE, label="spatial-block holdout"); ax.bar(x + 0.2, r, 0.38, color=LIGHT, label="random-cell holdout")
    ax.axhline(ceil["block"], color=BLUE, ls="--", lw=1.2); ax.axhline(ceil["random"], color="#5a78b5", ls=":", lw=1.2)
    ax.text(-0.55, ceil["block"] + 0.008 * (1 if ceil["block"] < 0.6 else 2), f"ceiling (block) {ceil['block']:.2f}", color=BLUE, fontsize=8, ha="left", va="bottom"); ax.text(-0.55, ceil["random"] + 0.03 * (1 if ceil["block"] < 0.6 else 2), f"ceiling (random) {ceil['random']:.2f}", color="#5a78b5", fontsize=8, ha="left", va="bottom")
    ax.set_ylim(min(ax.get_ylim()[0], -0.05), ceil["random"] * 1.18)
    ax.axhline(0, color="black", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8); ax.set_ylabel("R² on held-out cells"); ax.set_title(title, fontsize=11); ax.spines[["top", "right"]].set_visible(False)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=9, loc="lower center", ncol=2); fig.tight_layout(rect=(0, 0.05, 1, 1)); os.makedirs("figures", exist_ok=True); fig.savefig("figures/ceiling_validation.png", dpi=150); fig.savefig("figures/ceiling_validation.pdf"); print("saved; composition", {k: tuple(round(v, 3) for v in vv) for k, vv in comp.items()}, "simvi", {k: tuple(round(v, 3) for v in vv) for k, vv in simv.items()}, "ceilings", ce, cs)
