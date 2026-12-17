from nbtools import build
cells = [
("md", """# STEP 8.1: the floor

For every held-out Xenium cell, predict the composition (11 neighbor types) as the mean composition of the **training cells with the same authors' subtype**. No expression is used. This is the number every later model in STEP8 has to beat.

Scores: pooled R2 over the 11 columns (1 minus summed squared error over summed squared deviation from the held-out mean, as in the main results) and the fraction of the split-half composition ceiling. Five block folds and five random folds (the same holdouts as the paired encoder)."""),
("code", """import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "../../notebook_data")
from load import load_snu21

D = load_snu21("../../notebook_data/snu21")
comp = D["composition"]                       # cells x 11, neighbor-type composition (Delaunay-50)
subtype = D["meta"].subtype.values            # authors' subtype of each cell
ceiling = {r: D["ceiling"]["composition"][r]["mean"] for r in ["block", "random"]}
holdout = {"block": D["block_holdout"], "random": D["random_holdout"]}   # cells x 5, True = held out
print(comp.shape, ceiling)

def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
"""),
("code", """rows = []
for regime in ["block", "random"]:
    for rep in range(5):
        test = holdout[regime][:, rep]; train = ~test
        # mean composition of the training cells of each subtype
        sub_mean = {s: comp[train & (subtype == s)].mean(0) for s in np.unique(subtype[train])}
        global_mean = comp[train].mean(0)
        pred = np.stack([sub_mean.get(s, global_mean) for s in subtype[test]])   # unseen subtype: global mean
        rows.append(dict(regime=regime, repeat=rep, r2=r2(comp[test], pred), fraction=r2(comp[test], pred) / ceiling[regime]))
floor = pd.DataFrame(rows)
floor.to_csv("results_8_1_floor.csv", index=False)
summary = floor.groupby("regime")[["r2", "fraction"]].agg(["mean", "std"]).round(3)
summary"""),
("md", """Check against the number already in `baselines.json` (computed earlier with the same rule)."""),
("code", """ref = D["baselines"]["regimes"]
for regime in ["block", "random"]:
    old = ref[regime]["cell_type_only"]["summary_composition"]["fraction_mean"]
    new = floor[floor.regime == regime].fraction.mean()
    print(regime, "this notebook %.4f, baselines.json %.4f" % (new, old))
print("paired encoder (fraction of composition ceiling): block %.3f, random %.3f" % (ref["block"]["encoder"]["summary_composition"]["fraction_mean"], ref["random"]["encoder"]["summary_composition"]["fraction_mean"]))"""),
("md", """## Reading

The subtype alone predicts composition at about zero of the ceiling under block holdout (spatial blocks differ in niche mix, so a training mean is off for a held-out tile) and a little above zero under random holdout. So under block holdout everything in STEP8 has to come from expression, not from the subtype label. The paired encoder reaches 83 percent of the ceiling in the same setting."""),
]
build("step8_1_floor.ipynb", cells)
