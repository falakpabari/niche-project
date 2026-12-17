import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 2. An easier dataset: SEA-AD human cortex MERFISH, external pipeline unchanged

27 donors, 69 sections of middle temporal gyrus, 140 genes. The prediction and its thresholds are in `PREDICTION_item2.md`, committed before the data was downloaded.

**Choices fixed before the results.** Focal cell: microglia (`Microglia-PVM`), as for the mouse brain. Neighbor types (8): excitatory neuron, inhibitory neuron, astrocyte, oligodendrocyte, OPC, endothelial, VLMC, microglia. Floor: mean composition by `Supertype`. Graph, ceiling, 5 x 5 block holdout, DM head, kNN, ridge, oracle context (annulus 50 to 100 um and ring 100 to 200 um) and leave-one-group-out come from `experiments/external/ext_lib.py` and `ext_baselines.py` as they are; the group is the donor. The 40 blank probes are dropped. About 12% of cells are stored as log values; their counts are recovered as (2^x - 1) / smallest value (the scale cancels in the per-cell normalization), then all cells are normalized the same way."""),
("code", """import sys, os, time, pickle, h5py, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, "../external"); from ext_baselines import *
F = "../external/seaad/data/SEAAD_MTG_MERFISH.2024-12-11.h5ad"; CACHE = "../external/seaad/data/sections.pkl"
f = h5py.File(F, "r")
def col(k):
    g = f["obs"][k]
    if isinstance(g, h5py.Group): c = np.array([x.decode() for x in g["categories"][:]], dtype = object); i = g["codes"][:]; return np.where(i >= 0, c[np.maximum(i, 0)], "")
    return g[:]
genes = [x.decode() for x in f["var"]["_index"][:]]; keep = np.array([i for i, g in enumerate(genes) if "blank" not in g.lower()]); donor, section, cls, subcls, supert = col("Donor ID"), col("Section"), col("Class"), col("Subclass"), col("Supertype"); xy = f["obsm"]["X_spatial_raw"][:].astype(np.float64)
NAMES = {"Astrocyte": "astrocyte", "Oligodendrocyte": "oligodendrocyte", "OPC": "OPC", "Endothelial": "endothelial", "VLMC": "VLMC", "Microglia-PVM": "microglia"}
coarse = np.array([NAMES.get(s, "excitatory neuron" if "Glutamatergic" in c else "inhibitory neuron" if "GABAergic" in c else None) for s, c in zip(subcls, cls)], dtype = object); TYPES = sorted(set(t for t in coarse if t)); K = len(TYPES); code = np.array([TYPES.index(t) if t else -1 for t in coarse])
print("cells", len(donor), "genes", len(keep), "types", TYPES, "| unlabelled", int((code < 0).sum()), "| microglia", int((subcls == "Microglia-PVM").sum()))
depth = col("Depth from pia").astype(float); print("cells with a depth value: %.1f%%" % (100 * np.isfinite(depth).mean()))"""),
("code", """if os.path.exists(CACHE): S = pickle.load(open(CACHE, "rb"))
else:
    X = np.zeros((len(donor), len(keep)), np.float32); n_log = 0
    for a in range(0, len(donor), 100000):
        B = f["X"][a:a + 100000][:, keep].astype(np.float64); bad = np.abs(B - np.round(B)).max(1) > 1e-3
        if bad.any():
            E_ = np.exp2(B[bad]) - 1; unit = np.where(E_ > 1e-9, E_, np.inf).min(1, keepdims = True); R = E_ / unit; ok = np.abs(R - np.round(R)).max(1) < 0.05; assert ok.mean() > 0.999, ok.mean(); B[bad] = np.round(R); n_log += int(bad.sum())
        tot = B.sum(1, keepdims = True); X[a:a + len(B)] = np.log1p(B / np.maximum(tot, 1) * 1e4)
    print("cells stored as logs and recovered:", n_log)
    secs = sorted(set(section)); first = section == secs[0]; cap, gridtab, deg = choose_cap(xy[first]); print(gridtab.round(3).to_string(index = False)); print("chosen cap: %d um (uncapped mean degree %.2f)" % (cap, deg))
    S = {}
    for i, s in enumerate(secs):
        m = np.where(section == s)[0]; foc = subcls[m] == "Microglia-PVM"
        if foc.sum() < 100: print("section skipped, under 100 microglia:", s, int(foc.sum())); continue
        S[s] = build_section(s, xy[m], X[m], code[m], supert[m], foc, K, cap); d = depth[m][np.where(foc)[0]]; S[s]["depth"] = d; S[s]["group"] = donor[m][0]
        if i % 10 == 0: print(i, s, S[s]["n_focal"], np.round(np.mean(S[s]["ceil"]), 3), flush = True)
    del X; pickle.dump(S, open(CACHE, "wb"))
names = list(S); groups = {g: [S[s] for s in names if S[s]["group"] == g] for g in sorted(set(S[s]["group"] for s in names))}
info = pd.DataFrame([dict(section = s, donor = S[s]["group"], cells = S[s]["n_cells"], microglia = S[s]["n_focal"], cap_um = S[s]["cap_um"], labelled_neighbors = S[s]["mean_labelled_neighbors"], ceiling = float(np.mean(S[s]["ceil"]))) for s in names]); info.to_csv("results_2_seaad_sections.csv", index = False)
print(len(names), "sections,", len(groups), "donors | microglia", int(info.microglia.sum()), "| ceiling median %.3f (range %.3f to %.3f)" % (info.ceiling.median(), info.ceiling.min(), info.ceiling.max()))"""),
("code", """rows = []
for s in names: rows += run_within(S[s])
within = pd.DataFrame(rows); within["group"] = [S[s]["group"] for s in within["sample"]]; within.to_csv("results_2_seaad_within.csv", index = False)"""),
("code", """lo = pd.DataFrame(run_loso(groups, "LOSO DM", False)); lo.to_csv("results_2_seaad_lodo.csv", index = False)"""),
("code", """lc = pd.DataFrame(run_loso(groups, "LOSO DM + oracle context", True)); lc.to_csv("results_2_seaad_lodo_context.csv", index = False)"""),
("code", """ex = pd.DataFrame(run_loso_extra(groups, models = ("kNN regression", "ridge", "subtype-mean floor"))); ex.to_csv("results_2_seaad_lodo_baselines.csv", index = False)"""),
("code", """# depth-only baseline (kNN on depth from pia), within section, on the cells that have a depth value
dr = []
for s in names:
    q = S[s]; has = np.isfinite(q["depth"])
    for rep in range(5):
        te = np.where(q["hold"][:, rep] & (q["N"] >= 1) & has)[0]; tr = np.where(~q["hold"][:, rep] & (q["N"] >= 1) & has)[0]
        if len(te) < 50 or len(tr) < 100: continue
        idx = NearestNeighbors(n_neighbors = min(50, len(tr))).fit(q["depth"][tr, None]).kneighbors(q["depth"][te, None])[1]; p = q["Y"][tr][idx].mean(1); dr.append(dict(sample = s, group = q["group"], repeat = rep, n_test = len(te), fraction = r2(q["Y"][te], p) / q["ceil"][rep]))
dd = pd.DataFrame(dr); dd.to_csv("results_2_seaad_depth.csv", index = False); print("depth-only baseline: %d of %d sections have enough cells with a depth value" % (dd["sample"].nunique(), len(names)))"""),
("code", """# between-donor divergence of the surroundings (same definition as the earlier datasets)
from scipy.spatial import distance as ssd
def js(p, q):
    p = np.asarray(p, float) + 1e-9; q = np.asarray(q, float) + 1e-9; p /= p.sum(); q /= q.sum(); return float(ssd.jensenshannon(p, q, base = 2) ** 2)
vec = {s: (S[s]["ctx"][:, :K][S[s]["ctx"][:, :K].sum(1) > 0].mean(0), S[s]["ctx"][:, K:][S[s]["ctx"][:, K:].sum(1) > 0].mean(0)) for s in names}
pr = [0.5 * (js(vec[a][0], vec[b][0]) + js(vec[a][1], vec[b][1])) for i, a in enumerate(names) for b in names[i + 1:] if S[a]["group"] != S[b]["group"]]; JSD = float(np.mean(pr))
def donor_mean(d, model = None):
    d = d if model is None else d[d.model == model]; return d.groupby(["group", "sample"]).fraction.mean().groupby("group").mean()
T = pd.DataFrame({"within donor, DM": donor_mean(within, "DM head"), "within donor, ridge": donor_mean(within, "ridge"), "within donor, kNN": donor_mean(within, "kNN regression"), "within donor, floor": donor_mean(within, "subtype-mean floor"), "within donor, depth only": donor_mean(dd),
                  "leave one donor out, DM": donor_mean(lo), "leave one donor out, DM + oracle context": donor_mean(lc), "leave one donor out, ridge": donor_mean(ex, "ridge"), "leave one donor out, kNN": donor_mean(ex, "kNN regression"), "leave one donor out, floor": donor_mean(ex, "subtype-mean floor")})
T.to_csv("results_2_seaad_per_donor.csv"); summ = pd.DataFrame(dict(mean = T.mean(), sd_over_donors = T.std(), min = T.min(), max = T.max())); summ.to_csv("results_2_seaad_table.csv"); print(summ.round(3).to_string())
loss = summ.loc["within donor, DM", "mean"] - summ.loc["leave one donor out, DM", "mean"]; print("loss on a new donor: %.1f points | mean between-donor JS divergence: %.4f bits (GBM 0.079)" % (100 * loss, JSD))
print("prediction 'holds' (loss within 15 points):", bool(loss <= 0.15), "| prediction 'low divergence' (below 0.079):", bool(JSD < 0.079))
json_ = dict(loss_points = 100 * loss, js_bits = JSD); pd.Series(json_).to_csv("results_2_seaad_verdict.csv")"""),
]
build("step11_2_seaad.ipynb", cells)
