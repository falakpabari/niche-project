"""One figure: the 9.2 learning curve with the unpaired variants (9.1, 9.1b, 9.1c) and the oracle bound, block holdout, fraction of the composition ceiling."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
lc = pd.read_csv("results_9_2_learning_curve.csv"); lc["n_label"] = lc.n.map(lambda v: "all" if v > 20500 else int(v)); cur = lc[lc.method.isin(["paired", "semi"])]
j = pd.read_csv("results_9_1_joint.csv"); j = j[(j.variant == "pca") & (j.regime == "block")]; b = pd.read_csv("results_9_1b_stochastic.csv"); b = b[b.regime == "block"]
c = pd.read_csv("results_9_1c_calibration.csv"); c = c[c.regime == "block"]; f81 = pd.read_csv("../08_supervision/results_8_1_floor.csv"); floor = f81[f81.regime == "block"].fraction.mean()
h82 = pd.read_csv("../08_supervision/results_8_2_hidden_pairs.csv"); h82 = h82[(h82.version == "stratified") & (h82.regime == "block")].fraction.mean()
fig, ax = plt.subplots(figsize=(8, 5.2)); order = [50, 200, 1000, 5000, 20000, "all"]; nall = cur[cur.n_label == "all"].n.mean()
for method, label, color, dx in [("paired", "9.2 paired cells only", "tab:blue", 1.0), ("semi", "9.2 paired + joint MMD on the unpaired rest", "tab:orange", 1.05)]:
    g = cur[cur.method == method].groupby("n_label").fraction.agg(["mean", "std"]).reindex([v for v in order if v in set(cur[cur.method == method].n_label)])
    x = np.array([nall if v == "all" else v for v in g.index], float) * dx; ax.errorbar(x, g["mean"], g["std"], marker="o", ms=4, capsize=3, label=label, color=color)
ax.axhline(floor, color="0.5", ls=":", label="8.1 floor (subtype mean)")
ax.axhline(j.fraction.mean(), color="tab:green", ls="-", lw=1.2, label="9.1 joint matching, unpaired (%.0f%%)" % (100 * j.fraction.mean()))
ax.axhline(b.fraction.mean(), color="tab:red", ls="-", lw=1.2, label="9.1b stochastic head, unpaired (%.0f%%)" % (100 * b.fraction.mean()))
cal = c[c.kind == "calibrated_200_paired"].groupby("repeat").fraction.mean(); ax.errorbar([200 * 0.93], [cal.mean()], [cal.std()], marker="*", ms=12, color="tab:purple", capsize=3, ls="", label="9.1c joint matching + calibration with 200 paired cells (%.0f%%)" % (100 * cal.mean()))
orc = c[c.kind == "oracle"].fraction.mean(); ax.axhline(orc, color="tab:green", ls="--", lw=0.9, label="9.1 oracle rescaling bound (%.0f%%, uses held-out truth)" % (100 * orc))
ax.text(52, -0.52, "8.2 hidden pairs, stratified: %.0f%% (off scale)" % (100 * h82), fontsize=8, color="0.3")
ax.set_xscale("log"); ax.set_ylim(-0.6, 1.0); ax.set_xlabel("number of paired training cells n (all = about %d)" % nall); ax.set_ylabel("fraction of composition ceiling (block holdout)"); ax.legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("fig_9_summary.png", dpi=150); plt.close(fig); print("saved fig_9_summary.png")
