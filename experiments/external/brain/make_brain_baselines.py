import sys; sys.path.insert(0, "../../10_context"); sys.path.insert(0, "..")
from nbtools import build
cells = [
("md", """# External baselines, mouse brain (Zhuang MERFISH, microglia as the focal class)

Same sections, folds (5 x 5 block holdout, five repeats), ceilings, focal cells, coarse labels and validation rule as `brain_pipeline.ipynb` (the sections are rebuilt by `sections.py` with the same code). Models added here, each within section (train on the section's other tiles) and leave one animal out (train on the other animal's two sections, test on each held-out section's held tiles):

* **MLP with MSE**: the 1,122-256-128-10 body of the DM head with a softmax output, loss = squared error on the neighbor fractions;
* **multinomial head**: same, loss = negative multinomial log-likelihood of the neighbor counts;
* **Tangram-style mapping**: the Tangram objective (gene-wise and cell-wise cosine similarity, uniform-density KL, Adam, learning rate 0.1, 200 steps) mapping the test cells onto 5,000 random training cells (chunks of at most 2,000 test cells); each test cell inherits the mapping-weighted composition of the reference cells. Re-implemented as in `experiments/10_context/tangram_baseline.ipynb`, not the `tangram-sc` package;
* **kNN, ridge, floor** for LOSO (they were already run within section in `brain_pipeline.ipynb`; the numbers are reused, same folds);
* **ENVI latent + ridge** is run by `envi_baseline.py` (spatial-only, see `results_envi_brain.csv`) and merged in the summary notebook.

The DM head numbers are those of `brain_pipeline.ipynb`."""),
("code", """import sys; sys.path.insert(0, ".."); import scipy.sparse as sp, pickle
from sections import load_brain
from ext_baselines import *
d = load_brain(); S = d["S"]; names = d["names"]; groups = d["groups"]; print({g: [s["name"] for s in v] for g, v in groups.items()}, "cap", d["cap"], "types", d["K"])"""),
("code", """rows = []
for s in names: rows += run_within_extra(S[s])
wi = pd.DataFrame(rows); wi.to_csv("results_brain_baselines_within.csv", index = False)"""),
("code", """lo = pd.DataFrame(run_loso_extra(groups)); lo.to_csv("results_brain_baselines_loso.csv", index = False)
print(pd.concat([wi, lo]).groupby(["setting", "model"])[["fraction", "spearman"]].mean().round(3).to_string())"""),
]
build("brain_baselines.ipynb", cells)
