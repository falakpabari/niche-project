import sys; sys.path.insert(0, "../../10_context"); sys.path.insert(0, "..")
from nbtools import build
cells = [
("md", """# External baselines, CosMx NSCLC (myeloid cells as the focal class)

Same slides, folds (5 x 5 block holdout, five repeats), ceilings, focal cells, coarse labels and validation rule as `nsclc_pipeline.ipynb` (the sections are rebuilt by `sections.py` with the same code). Models added here, within slide and leave one **patient** out (Lung5 replicates and Lung9 replicates held out together):

* **MLP with MSE** and **multinomial head** (960-256-128-9 body, softmax output; squared error on the fractions, negative multinomial log-likelihood of the counts);
* **Tangram-style mapping** (Tangram objective, 200 steps, learning rate 0.1) of the test cells onto 5,000 random training cells, chunks of at most 2,000 test cells; **run for repeats 0 and 1 only** because of cost (about 960 genes by 5,000 by 2,000 per step);
* **kNN, ridge, floor** for LOSO (the within-slide values are reused from `nsclc_pipeline.ipynb`);
* **ENVI latent + ridge** (spatial-only, repeats 0 and 1, 2,000 training steps): `envi_baseline.py`, merged in the summary.

The DM head numbers are those of `nsclc_pipeline.ipynb`."""),
("code", """import sys; sys.path.insert(0, ".."); import scipy.sparse as sp, pickle
from sections import load_nsclc
from ext_baselines import *
d = load_nsclc(); S = d["S"]; names = d["names"]; groups = d["groups"]; print({g: [s["name"] for s in v] for g, v in groups.items()}, "cap", d["cap"], "types", d["K"])"""),
("code", """rows = []
for s in names: rows += run_within_extra(S[s], tangram_reps = (0, 1))
wi = pd.DataFrame(rows); wi.to_csv("results_nsclc_baselines_within.csv", index = False)"""),
("code", """lo = pd.DataFrame(run_loso_extra(groups, tangram_reps = (0, 1))); lo.to_csv("results_nsclc_baselines_loso.csv", index = False)
print(pd.concat([wi, lo]).groupby(["setting", "model"])[["fraction", "spearman"]].mean().round(3).to_string())"""),
]
build("nsclc_baselines.ipynb", cells)
