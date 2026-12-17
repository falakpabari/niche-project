from nbtools import build
cells = [
("md", """# STEP 9 rung 2c: abstention three ways

Three label-free scores, each computed for every held-out Xenium cell (block holdout), for 1,000 in-distribution validation cells, and for the 1,287 SNU21 scRNA cells (standardized with the Xenium training statistics, as in STEP7):

1. **density**: the STEP7 hidden-space score, mean distance to the 15 nearest training cells in the paired MLP's hidden layer (large distance = abstain).
2. **flow log-likelihood**: the flow's log density at its own posterior mean (low = abstain).
3. **DM log-likelihood**: the Dirichlet-multinomial log pmf at its own expected counts for N0 = 6 (low = abstain).

**Selective accuracy.** To isolate the choice of which cells to keep from the quality of the predictor, all three scores rank cells and the R2 of the retained cells is computed for the **same predictor: the paired MLP at the same n** (the best point predictor). Selective R2 = 1 - SSE / SST over the retained cells, with SST measured from the global held-out mean, so values at different retained fractions are comparable. The oracle ordering (by the MLP's true error) and a random ordering are shown for reference.

**Flag rates.** The threshold for each score is set so that 10 percent of the in-distribution validation cells are flagged; the share flagged is then measured on the held-out Xenium blocks and on the scRNA cells.

**Gate 2.** Pick the score that is most selective at 70 and 90 percent retained (largest sum of the two selective R2 values); it has to beat the density score at both fractions to replace it."""),
("code", """import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, "../../notebook_data")
from load import load_snu21
D = load_snu21("../../notebook_data/snu21"); comp = D["composition"].astype(np.float32)
fracs = np.arange(0.1, 1.01, 0.1)

def selective_r2(y, p, order):
    ybar = y.mean(0); out = []
    for f in fracs:
        k = max(int(round(f * len(y))), 2); idx = order[:k]; out.append(1 - ((y[idx] - p[idx]) ** 2).sum() / ((y[idx] - ybar) ** 2).sum())
    return np.array(out)

curves, flags = [], []
for n in ["1000", "all"]:
    for fold in range(5):
        a = np.load("cache_r2_block_%s_%d.npz" % (n, fold)); b = np.load("cache_dm_block_%s_%d.npz" % (n, fold))
        assert (a["test"] == b["test"]).all()
        y = comp[a["test"]]; p = a["mlp_pred"]; err = ((y - p) ** 2).sum(1)
        orders = {"density (STEP7 hidden space)": np.argsort(a["d_test"]), "flow log-likelihood": np.argsort(-a["ll_test"]), "DM log-likelihood": np.argsort(-b["dm_ll_test"]),
                  "oracle (by true error)": np.argsort(err), "random": np.random.default_rng(fold).permutation(len(y))}
        for name, order in orders.items():
            for f, v in zip(fracs, selective_r2(y, p, order)): curves.append(dict(n=n, fold=fold, score=name, retained=round(float(f), 2), selective_r2=v))
        thr = {"density (STEP7 hidden space)": np.percentile(a["d_val"], 90), "flow log-likelihood": np.percentile(-a["ll_val"], 90), "DM log-likelihood": np.percentile(-b["dm_ll_val"], 90)}
        vals = {"density (STEP7 hidden space)": (a["d_test"], a["d_sc"]), "flow log-likelihood": (-a["ll_test"], -a["ll_sc"]), "DM log-likelihood": (-b["dm_ll_test"], -b["dm_ll_sc"])}
        for name in thr:
            flags.append(dict(n=n, fold=fold, score=name, flag_validation=0.10, flag_heldout_xenium=float((vals[name][0] > thr[name]).mean()), flag_scrna=float((vals[name][1] > thr[name]).mean())))
cv = pd.DataFrame(curves); fg = pd.DataFrame(flags); cv.to_csv("results_r2c_selective.csv", index=False); fg.to_csv("results_r2c_flags.csv", index=False)
print(cv.groupby(["n", "score", "retained"]).selective_r2.mean().unstack("retained").round(3).to_string())"""),
("code", """print("flag rate at the threshold that flags 10 percent of in-distribution Xenium (mean over 5 folds):")
print(fg.groupby(["n", "score"])[["flag_validation", "flag_heldout_xenium", "flag_scrna"]].mean().round(3).to_string()); print()
scores = ["density (STEP7 hidden space)", "flow log-likelihood", "DM log-likelihood"]; gate = []
for n in ["1000", "all"]:
    s = cv[cv.n == n].groupby(["score", "retained"]).selective_r2.mean()
    tot = {sc: s[(sc, 0.7)] + s[(sc, 0.9)] for sc in scores}; best = max(tot, key=tot.get)
    print("n = %s: selective R2 at 70%% / 90%% retained (all cells %.3f): %s" % (n, s[(scores[0], 1.0)], "; ".join("%s %.3f / %.3f" % (sc, s[(sc, 0.7)], s[(sc, 0.9)]) for sc in scores)))
    beats = best != scores[0] and all(s[(best, f)] > s[(scores[0], f)] for f in [0.7, 0.9])
    print("   most selective: %s; beats the density score at both fractions: %s -> %s" % (best, beats, "REPLACE density with %s" % best if beats else "KEEP the density score")); gate.append(dict(n=n, best=best, beats_density=bool(beats)))
pd.DataFrame(gate).to_csv("results_r2c_gate.csv", index=False)"""),
("code", """fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
for ax, n in zip(axes, ["all", "1000"]):
    s = cv[cv.n == n].groupby(["score", "retained"]).selective_r2.agg(["mean", "std"])
    for name, color, ls in [("density (STEP7 hidden space)", "tab:blue", "-"), ("flow log-likelihood", "tab:red", "-"), ("DM log-likelihood", "tab:green", "-"), ("oracle (by true error)", "0.5", "--"), ("random", "0.7", ":")]:
        g = s.loc[name]; ax.errorbar(g.index, g["mean"], g["std"], label=name, color=color, ls=ls, marker="o", ms=3, capsize=2)
    ax.set_xlabel("fraction of held-out cells retained"); ax.set_title("n = %s paired cells, block holdout, MLP predictor" % n, fontsize=10); ax.invert_xaxis()
axes[0].set_ylabel("R2 of the retained cells"); axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("fig_r2c_selective.png", dpi=150); plt.close(fig); print("saved fig_r2c_selective.png")"""),
]
build("step9_r2c_abstention.ipynb", cells)
