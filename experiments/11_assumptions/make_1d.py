import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 1d. Is the split-half ceiling the attainable maximum? A second estimator (all four patients)

**Feasibility of test-retest on adjacent sections:** a cell lies in one section only, so the two adjacent SNU25 sections do not measure the same cells twice. Matching "the same cell" across sections is not possible, and this check is not done.

**Second estimator: resampling the neighbors.** If a cell's m labelled neighbors are draws from its own composition p, the bootstrap (resampling the neighbors with replacement, rescaled by m/(m-1)) gives an unbiased estimate of the sampling variance of the observed composition, y(1-y)/(m-1) per type. The largest R2 any predictor can reach is then 1 - (sum of sampling variances) / (total variance of y). This is on the same scale as the Spearman-Brown corrected split-half correlation. Both are computed on the same held-out cells."""),
("code", open("common11.py").read()),
("code", """TY = json.load(open("../../results/type_frequencies_raw.json"))["types"]; rows = []
for p in PATS:
    obs = pd.read_csv(ROOT + p + "/step10/all_obs.csv"); Ed = np.load(ROOT + p + "/step10/all_edges.npy"); n = len(obs); A = sp.coo_matrix((np.ones(len(Ed)), (Ed[:, 0], Ed[:, 1])), shape = (n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; code = np.array([TY.index(t) if t in TY else -1 for t in obs.major]); sh = E.split_half_ceiling(A, code, mrow, len(TY), load(p)["hold"])
    U = load(p); N = U["N"].astype(np.float64); Y = U["C"] / N[:, None]
    for rep in range(5):
        s = U["hold"][:, rep] & (N >= 2); y = Y[s].astype(np.float64); noise = (y * (1 - y) / (N[s] - 1)[:, None]).sum(); total = ((y - y.mean(0)) ** 2).sum()
        rows.append(dict(patient = p, repeat = rep, cells = int(s.sum()), split_half = sh[rep], split_half_stored_mean = U["ceil"]["mean"], resampling = 1 - noise / total))
res = pd.DataFrame(rows); res.to_csv("results_1d.csv", index = False); T = res.groupby("patient")[["split_half_stored_mean", "split_half", "resampling"]].mean(); T["difference"] = T.resampling - T.split_half; T["ratio"] = T.resampling / T.split_half; T.to_csv("results_1d_table.csv"); print(T.round(3).to_string())
print("difference over patient-repeats: min %.3f, max %.3f, correlation %.3f" % ((res.resampling - res.split_half).min(), (res.resampling - res.split_half).max(), np.corrcoef(res.resampling, res.split_half)[0, 1]))"""),
]
build("step11_1d_ceiling.ipynb", cells)
