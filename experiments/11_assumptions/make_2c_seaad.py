import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 2c. SEA-AD with a layer-stratified holdout

The tile holdout of 2 let whole layers fall out of training. Here the tiles are held out **inside each layer band**, so every layer appears in both training and test. Leave-one-donor-out is scored on the same held-out cells, with the same models.

**Layer bands.** Only 19.5% of cells carry a layer annotation, so each cell's band is the median layer of its 30 nearest excitatory neurons by position (L2/3, L4, L5, L6 subclasses). The bands are used only to draw the holdout, never as model input. Their agreement with the annotated cells is printed. Layer 1 has almost no excitatory neurons and falls into the upper band."""),
("code", """import sys, pickle, h5py, numpy as np, pandas as pd
sys.path.insert(0, "../external"); from ext_baselines import *
from scipy.spatial import cKDTree
S = pickle.load(open("../external/seaad/data/sections.pkl", "rb"))
f = h5py.File("../external/seaad/data/SEAAD_MTG_MERFISH.2024-12-11.h5ad", "r")
def col(k):
    g = f["obs"][k]
    if isinstance(g, h5py.Group): c = np.array([x.decode() for x in g["categories"][:]], dtype = object); i = g["codes"][:]; return np.where(i >= 0, c[np.maximum(i, 0)], "")
    return g[:]
section, cls, subcls, layer = col("Section"), col("Class"), col("Subclass"), col("Layer annotation"); xy = f["obsm"]["X_spatial_raw"][:].astype(np.float64)
NAMES = {"Astrocyte": "astrocyte", "Oligodendrocyte": "oligodendrocyte", "OPC": "OPC", "Endothelial": "endothelial", "VLMC": "VLMC", "Microglia-PVM": "microglia"}
coarse = np.array([NAMES.get(s, "excitatory neuron" if "Glutamatergic" in c else "inhibitory neuron" if "GABAergic" in c else None) for s, c in zip(subcls, cls)], dtype = object); TYPES = sorted(set(t for t in coarse if t)); K = len(TYPES); code = np.array([TYPES.index(t) if t else -1 for t in coarse])
LAY = np.array([1 if s.startswith("L2/3") else 2 if s.startswith("L4") else 3 if s.startswith("L5") else 4 if s.startswith("L6") else 0 for s in subcls]); NUM = {"L1": 1, "L2/3": 1, "L4": 2, "L5": 3, "L6": 4}"""),
("code", """agree, tot_a, band_rows = 0, 0, []
for name, q in S.items():
    m = np.where(section == name)[0]; foc = subcls[m] == "Microglia-PVM"; P_ = xy[m]; ex = LAY[m] > 0; tree = cKDTree(P_[ex]); nn = tree.query(P_[foc], k = min(30, int(ex.sum())))[1]; band = np.round(np.median(LAY[m][ex][nn], 1)).astype(int)
    true = np.array([NUM.get(l, 0) for l in layer[m][foc]]); agree += int(((band == true) & (true > 0)).sum()); tot_a += int((true > 0).sum())
    assert len(band) == len(q["N"]); fxy = P_[foc]; hold = np.zeros((len(band), 5), bool)
    for b in np.unique(band):
        i = np.where(band == b)[0]
        for r in range(5): hold[i, r] = holdout_block(fxy[i], r) if len(i) >= 25 else np.random.default_rng(r).random(len(i)) < 0.2
    A, _ = adjacency(P_, q["cap_um"]); C = neighbor_counts(A, code[m], np.where(foc)[0], K); assert np.allclose(C, q["C"]), name
    q["hold"] = hold; q["ceil"] = split_half_ceiling(A, code[m], np.where(foc)[0], K, hold); q["band"] = band
    band_rows.append(dict(section = name, ceiling = float(np.mean(q["ceil"])), heldout_share = float(hold.mean()), **{"band %d" % b: int((band == b).sum()) for b in (1, 2, 3, 4)}))
BR = pd.DataFrame(band_rows); BR.to_csv("results_2c_seaad_bands.csv", index = False)
print("inferred band equals the annotated layer on %.1f%% of %d annotated microglia" % (100 * agree / tot_a, tot_a)); print(BR[["ceiling", "heldout_share"]].describe().round(3).to_string())"""),
("code", """rows = []
for name in S: rows += run_within(S[name])
within = pd.DataFrame(rows); within["group"] = [S[s]["group"] for s in within["sample"]]; within.to_csv("results_2c_seaad_within.csv", index = False)"""),
("code", """groups = {g: [S[s] for s in S if S[s]["group"] == g] for g in sorted(set(S[s]["group"] for s in S))}
lo = pd.DataFrame(run_loso(groups, "LOSO DM", False)); lo.to_csv("results_2c_seaad_lodo.csv", index = False)
lc = pd.DataFrame(run_loso(groups, "LOSO DM + oracle context", True)); lc.to_csv("results_2c_seaad_lodo_context.csv", index = False)
ex_ = pd.DataFrame(run_loso_extra(groups, models = ("kNN regression", "ridge", "subtype-mean floor"))); ex_.to_csv("results_2c_seaad_lodo_baselines.csv", index = False)"""),
("code", """def dm(d, model = None):
    d = d if model is None else d[d.model == model]; return d.groupby(["group", "sample"]).fraction.mean().groupby("group").mean()
T = pd.DataFrame({"within donor, DM": dm(within, "DM head"), "within donor, ridge": dm(within, "ridge"), "within donor, kNN": dm(within, "kNN regression"), "within donor, floor": dm(within, "subtype-mean floor"),
                  "leave one donor out, DM": dm(lo), "leave one donor out, DM + oracle context": dm(lc), "leave one donor out, ridge": dm(ex_, "ridge"), "leave one donor out, kNN": dm(ex_, "kNN regression"), "leave one donor out, floor": dm(ex_, "subtype-mean floor")})
T.to_csv("results_2c_seaad_per_donor.csv"); summ = pd.DataFrame(dict(mean = T.mean(), median = T.median(), min = T.min(), max = T.max())); summ.to_csv("results_2c_seaad_table.csv"); print(summ.round(3).to_string())
l = T["within donor, DM"] - T["leave one donor out, DM"]; print("loss on a new donor: mean %.1f points, median %.1f; donors losing more than 15: %d of %d" % (100 * l.mean(), 100 * l.median(), (l > 0.15).sum(), len(l)))"""),
]
build("step11_2c_seaad_layers.ipynb", cells)
