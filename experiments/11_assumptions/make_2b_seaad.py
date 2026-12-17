import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 2b. Diagnostic added after seeing the results: random held-out cells instead of held-out tiles

The within-donor score on tiles was very low and a constant prediction scored far below zero. In a layered cortex a held-out tile can lie in a layer the training tiles barely cover. Here the same sections, models and cells are scored with 20% of cells held out at random. The ceiling is the section's tile ceiling (mean of five repeats), so these fractions are approximate. This is not part of the stated prediction."""),
("code", """import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, "../external"); from ext_lib import *
S = pickle.load(open("../external/seaad/data/sections.pkl", "rb")); rows = []
for name, q in S.items():
    n = len(q["N"]); hold = np.stack([np.random.default_rng(100 + r).random(n) < 0.2 for r in range(5)], 1); c = float(np.mean(q["ceil"]))
    rows += run_within(dict(q, hold = hold, ceil = [c] * 5))
res = pd.DataFrame(rows); res["group"] = [S[s]["group"] for s in res["sample"]]; res.to_csv("results_2b_seaad_random.csv", index = False)"""),
("code", """t = res.groupby(["model", "group", "sample"]).fraction.mean().groupby(["model", "group"]).mean(); out = t.groupby("model").agg(["mean", "median", "min", "max"]); out.to_csv("results_2b_seaad_random_table.csv"); print(out.round(3).to_string())"""),
]
build("step11_2b_seaad_random.ipynb", cells)
