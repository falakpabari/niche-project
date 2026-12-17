from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# Delaunay checks (SNU21 pipeline; degree counts for all four patients)

**1.** Degree of the myeloid cells after the 50 um cap, per patient. **2.** Cap sensitivity on SNU21 (30, 40, 50, 70 um): mean degree, ceiling, DM within-patient fraction, five repeats. **3.** DM within-patient R2 and fraction of ceiling by degree bin (2 to 3, 4 to 5, 6 to 7, 8 or more) at 50 um, with the ceiling computed on the cells of each bin. **4.** Share of held-out and of training myeloid cells within 50 um of the section edge.

**Rule for cells with few neighbors (for Methods).** The neighborhood of a myeloid cell is the counts of its labelled Delaunay neighbors (edges up to the cap; unlabelled neighbors are not counted). A cell with no labelled neighbor has an undefined composition and a Dirichlet-multinomial likelihood of zero, so it is **left out of training and of scoring**; every cell with at least one labelled neighbor is kept, however few neighbors it has, and enters training weighted by its own counts and scoring with its measured composition. At the 50 um cap no myeloid cell of any of the four patients falls under this rule (table below); the rule matters only for the smaller caps of check 2."""),
("code", lib),
("code", """import sys, json, scipy.sparse as sp; sys.path.insert(0, "../external"); import ext_lib as E
from scipy import ndimage
TF = json.load(open("../../results/type_frequencies_raw.json")); TY = TF["types"]; K = len(TY); D10 = lambda p: ROOT + p + "/step10/"
G = {}
for p in PATS:
    obs = pd.read_csv(D10(p) + "all_obs.csv"); xy = obs[["x", "y"]].values; code = np.array([TY.index(t) if t in TY else -1 for t in obs.major]); mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]
    A50, ne = E.adjacency(xy, 50.0); deg = np.asarray(A50.sum(1)).ravel(); Es = np.load(D10(p) + "all_edges.npy"); ds = np.bincount(Es.ravel(), minlength = len(obs)); G[p] = dict(xy = xy, code = code, mrow = mrow, A50 = A50, deg = deg[mrow], match = bool((ds == deg).all()), n_cells = len(obs))
# ---------------- 1. degree of the myeloid cells at 50 um
rows1 = []
for p in PATS:
    g = G[p]; d = g["deg"]; C = E.neighbor_counts(g["A50"], g["code"], g["mrow"], K); N = C.sum(1)
    rows1.append(dict(patient = p, myeloid_cells = len(d), **{"degree %d" % k: int((d == k).sum()) for k in (0, 1, 2)}, **{"share degree %d" % k: float((d == k).mean()) for k in (0, 1, 2)}, cells_with_no_labelled_neighbor = int((N < 1).sum()), mean_degree_myeloid = float(d.mean()), median_degree_myeloid = float(np.median(d)), graph_matches_exported_edges = g["match"]))
T1 = pd.DataFrame(rows1).set_index("patient"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(T1.round(4).T.to_string())"""),
("code", """# ---------------- 2. cap sensitivity on SNU21 (DM within patient, five repeats)
U = P["SNU21"]; g = G["SNU21"]; hold = U["hold"]; X = U["X"]; xy = g["xy"]; code = g["code"]; mrow = g["mrow"]
def run_cap(cap, keep_pred = False):
    A, ne = E.adjacency(xy, float(cap)); deg_all = np.asarray(A.sum(1)).ravel(); C = E.neighbor_counts(A, code, mrow, K); N = C.sum(1).astype(np.float32); ok = N >= 1; Y = C / np.maximum(N[:, None], 1)
    ceil = E.split_half_ceiling(A, code, mrow, K, hold); rows = []; preds = {}
    for rep in range(5):
        te = np.where(hold[:, rep] & ok)[0]; tr = np.where(~hold[:, rep] & ok)[0]; o = np.random.default_rng(1000 + rep).permutation(tr); nv = E.n_val(len(tr)); val, fit = o[:nv], o[nv:]; mu, sd = E.stats(X[tr]); Z = torch.tensor(E.zs(X, mu, sd))
        net = E.train_dm(Z, torch.tensor(C.astype(np.float32)), torch.tensor(N), fit, val, rep); pred = E.predict_dm(net, E.zs(X[te], mu, sd)); r = E.r2(Y[te], pred); rows.append(dict(cap_um = cap, repeat = rep, R2 = r, ceiling = ceil[rep], fraction = r / ceil[rep], n_test = len(te), n_excluded_no_labelled_neighbor = int((~ok).sum())))
        if keep_pred: preds[rep] = (te, pred)
    return dict(cap = cap, mean_degree_all_cells = 2 * ne / len(xy), mean_degree_myeloid = float(deg_all[mrow].mean()), share_myeloid_below_degree_3 = float((deg_all[mrow] < 3).mean()), n_excluded = int((~ok).sum()), ceiling = float(np.mean(ceil)), rows = rows, A = A, C = C, N = N, Y = Y, ok = ok, preds = preds)
RES = {}
for cap in (30, 40, 50, 70):
    t0 = time.time(); RES[cap] = run_cap(cap, keep_pred = (cap == 50)); r = pd.DataFrame(RES[cap]["rows"]); print("cap", cap, "mean degree %.2f, ceiling %.3f, DM fraction %.3f (sd %.3f), excluded %d | %.0fs" % (RES[cap]["mean_degree_all_cells"], RES[cap]["ceiling"], r.fraction.mean(), r.fraction.std(), RES[cap]["n_excluded"], time.time() - t0), flush = True)
T2 = pd.DataFrame([dict(cap_um = c, mean_degree_all_cells = RES[c]["mean_degree_all_cells"], mean_degree_myeloid = RES[c]["mean_degree_myeloid"], share_myeloid_degree_below_3 = RES[c]["share_myeloid_below_degree_3"], cells_excluded_no_labelled_neighbor = RES[c]["n_excluded"], ceiling = RES[c]["ceiling"], DM_R2 = pd.DataFrame(RES[c]["rows"]).R2.mean(), DM_fraction = pd.DataFrame(RES[c]["rows"]).fraction.mean(), DM_fraction_sd = pd.DataFrame(RES[c]["rows"]).fraction.std()) for c in (30, 40, 50, 70)]).set_index("cap_um"); print(T2.round(3).to_string())
print("reference: R1 within-patient DM fraction for SNU21 (stored folds and rules): %.3f" % pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv").groupby(["unseen", "model"]).fraction.mean()[("SNU21", "DM, within patient")])"""),
("code", """# ---------------- 3. DM within patient by degree bin (cap 50)
R5 = RES[50]; A, C, N, Y, ok = R5["A"], R5["C"], R5["N"], R5["Y"], R5["ok"]; deg = np.asarray(A.sum(1)).ravel()[mrow]; BINS = [("2 to 3", 2, 3), ("4 to 5", 4, 5), ("6 to 7", 6, 7), ("8 or more", 8, 99)]; rows3 = []
for name, lo, hi in BINS:
    inb = (deg >= lo) & (deg <= hi); ce = E.split_half_ceiling(A, code, mrow, K, hold & inb[:, None]); r2s, nte = [], []
    for rep in range(5):
        te, pred = R5["preds"][rep]; m = inb[te]; r2s.append(E.r2(Y[te][m], pred[m]) if m.sum() > 30 else np.nan); nte.append(int(m.sum()))
    rows3.append(dict(degree_bin = name, cells_in_bin = int(inb.sum()), share_of_myeloid = float(inb.mean()), mean_heldout_cells_per_repeat = float(np.mean(nte)), mean_labelled_neighbors = float(N[inb].mean()), R2 = float(np.nanmean(r2s)), ceiling = float(np.mean(ce)), fraction = float(np.nanmean(r2s) / np.mean(ce))))
T3 = pd.DataFrame(rows3).set_index("degree_bin"); print(T3.round(3).to_string())"""),
("code", """# ---------------- 4. distance to the section edge: held-out vs training myeloid cells, all four patients
def edge_distance(xy, pts, pix = 25.0, close = 4):
    x0, y0 = xy.min(0); ij = np.floor((xy - [x0, y0]) / pix).astype(int); H, W = ij[:, 0].max() + 3, ij[:, 1].max() + 3; occ = np.zeros((H, W), bool); occ[ij[:, 0] + 1, ij[:, 1] + 1] = True
    mask = ndimage.binary_closing(occ, structure = np.ones((3, 3)), iterations = close); mask = ndimage.binary_fill_holes(mask) if False else mask; dist = ndimage.distance_transform_edt(mask) * pix; pj = np.floor((pts - [x0, y0]) / pix).astype(int); return dist[pj[:, 0] + 1, pj[:, 1] + 1]
rows4 = []
for p in PATS:
    de = edge_distance(G[p]["xy"], G[p]["xy"][G[p]["mrow"]]); h = P[p]["hold"]; near = de <= 50
    rows4.append(dict(patient = p, share_all_myeloid_within_50um_of_edge = float(near.mean()), share_heldout_within_50um = float(np.mean([near[h[:, r]].mean() for r in range(5)])), share_training_within_50um = float(np.mean([near[~h[:, r]].mean() for r in range(5)])), median_edge_distance_heldout_um = float(np.mean([np.median(de[h[:, r]]) for r in range(5)])), median_edge_distance_training_um = float(np.mean([np.median(de[~h[:, r]]) for r in range(5)]))))
    if p == "SNU21": near21 = near; de21 = de
T4 = pd.DataFrame(rows4).set_index("patient"); print(T4.round(3).to_string())
r = RES[50]; ce_near = None
# DM fraction for edge vs interior held-out cells of SNU21 (cap 50)
rn = [];
for rep in range(5):
    te, pred = r["preds"][rep]; m = near21[te]; rn.append((E.r2(r["Y"][te][m], pred[m]) if m.sum() > 30 else np.nan, E.r2(r["Y"][te][~m], pred[~m]), int(m.sum())))
print("SNU21 held-out cells, DM R2 within 50 um of the edge: %.3f (about %.0f cells per repeat) vs interior %.3f" % (np.nanmean([a for a, b, c in rn]), np.mean([c for a, b, c in rn]), np.mean([b for a, b, c in rn])))"""),
("code", """# ---------------- one combined table, one figure
rows = []
for p, r in T1.iterrows(): rows.append(dict(check = "1 degree at 50 um", row = p, cells = int(r.myeloid_cells), value = "degree 0: %d (%.2f%%); degree 1: %d (%.2f%%); degree 2: %d (%.2f%%); no labelled neighbor: %d" % (r["degree 0"], 100 * r["share degree 0"], r["degree 1"], 100 * r["share degree 1"], r["degree 2"], 100 * r["share degree 2"], r.cells_with_no_labelled_neighbor)))
for c, r in T2.iterrows(): rows.append(dict(check = "2 cap, SNU21", row = "%d um" % c, cells = int(len(mrow) - r.cells_excluded_no_labelled_neighbor), value = "mean degree %.2f; ceiling %.3f; DM fraction %.3f (sd %.3f); excluded %d" % (r.mean_degree_all_cells, r.ceiling, r.DM_fraction, r.DM_fraction_sd, r.cells_excluded_no_labelled_neighbor)))
for b, r in T3.iterrows(): rows.append(dict(check = "3 degree bin, SNU21", row = b, cells = int(r.cells_in_bin), value = "R2 %.3f; ceiling %.3f; fraction %.3f" % (r.R2, r.ceiling, r.fraction)))
for p, r in T4.iterrows(): rows.append(dict(check = "4 edge, 50 um", row = p, cells = int(len(G[p]["mrow"])), value = "held-out %.1f%% vs training %.1f%% within 50 um of the edge" % (100 * r.share_heldout_within_50um, 100 * r.share_training_within_50um)))
TT = pd.DataFrame(rows); TT.to_csv("results_delaunay_checks.csv", index = False); print(TT.to_string(index = False))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, figsize = (11, 7.2)); cols = {"SNU18": "#c0392b", "SNU21": "#2980b9", "SNU25": "#27ae60", "SNU33": "#8e44ad"}
for p in PATS: d = G[p]["deg"]; b = np.bincount(np.clip(d, 0, 14).astype(int), minlength = 15) / len(d); ax[0, 0].plot(range(15), b, marker = "o", ms = 3, color = cols[p], label = p)
ax[0, 0].set_xlabel("degree of the myeloid cell (50 um cap; 14 = 14 or more)"); ax[0, 0].set_ylabel("share of myeloid cells"); ax[0, 0].legend(frameon = False, fontsize = 8); ax[0, 0].set_title("1. degree distribution (no cell has degree 0)", fontsize = 9)
ax[0, 1].plot(T2.index, T2.ceiling, "o-", color = "#555555", label = "ceiling"); ax[0, 1].plot(T2.index, T2.DM_fraction, "s-", color = "#2980b9", label = "DM fraction of the ceiling"); ax[0, 1].set_xlabel("distance cap (um)"); ax[0, 1].set_xticks(T2.index); ax2 = ax[0, 1].twinx(); ax2.plot(T2.index, T2.mean_degree_all_cells, "^--", color = "#c0392b"); ax2.set_ylabel("mean degree (red)", color = "#c0392b"); ax[0, 1].legend(frameon = False, fontsize = 8, loc = "center right"); ax[0, 1].set_title("2. cap sensitivity, SNU21", fontsize = 9)
x = np.arange(4); ax[1, 0].bar(x - 0.2, T3.R2, 0.4, color = "#2980b9", label = "DM R2"); ax[1, 0].bar(x + 0.2, T3.ceiling, 0.4, color = "#999999", label = "ceiling of the bin"); ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(["%s\\n(n=%d)" % (b, n) for b, n in zip(T3.index, T3.cells_in_bin)], fontsize = 8); ax[1, 0].legend(frameon = False, fontsize = 8); ax[1, 0].set_title("3. by degree bin, SNU21 (R2 and ceiling are on the cells of the bin)", fontsize = 9)
x = np.arange(4); ax[1, 1].bar(x - 0.2, 100 * T4.share_training_within_50um, 0.4, color = "#999999", label = "training cells"); ax[1, 1].bar(x + 0.2, 100 * T4.share_heldout_within_50um, 0.4, color = "#e67e22", label = "held-out cells"); ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(PATS); ax[1, 1].set_ylabel("% within 50 um of the section edge"); ax[1, 1].legend(frameon = False, fontsize = 8); ax[1, 1].set_title("4. distance to the section edge", fontsize = 9)
for a in ax.ravel(): a.spines[["top"]].set_visible(False)
plt.tight_layout(); plt.savefig("delaunay_checks.png", dpi = 160); plt.show()"""),
("code", """b = T3
print("Sentence 1. No myeloid cell has degree 0 and only %d to %d (%.2f%% to %.2f%%) per patient have degree 1 or 2, so none is dropped at the 50 um cap and every cell has at least one labelled neighbor." % (min(T1["degree 1"] + T1["degree 2"]), max(T1["degree 1"] + T1["degree 2"]), 100 * min(T1["share degree 1"] + T1["share degree 2"]), 100 * max(T1["share degree 1"] + T1["share degree 2"])))
print("Sentence 2. Moving the cap from 30 to 70 um changes the mean degree from %.1f to %.1f and the DM fraction between %.2f and %.2f, against a repeat sd of about %.2f, so the result does not hinge on the cap (the ceiling moves from %.2f to %.2f)." % (T2.mean_degree_all_cells.iloc[0], T2.mean_degree_all_cells.iloc[-1], T2.DM_fraction.min(), T2.DM_fraction.max(), T2.DM_fraction_sd.mean(), T2.ceiling.iloc[0], T2.ceiling.iloc[-1]))
print("Sentence 3. By degree bin the DM fraction runs from %.2f (degree 2 to 3) to %.2f (8 or more) on cells whose own ceilings are %.2f and %.2f, and held-out cells lie within 50 um of the section edge %.1f%% of the time against %.1f%% for training cells (SNU21), so the block holdout does not pick out edge cells." % (T3.fraction.iloc[0], T3.fraction.iloc[-1], T3.ceiling.iloc[0], T3.ceiling.iloc[-1], 100 * T4.loc["SNU21", "share_heldout_within_50um"], 100 * T4.loc["SNU21", "share_training_within_50um"]))"""),
]
build("delaunay_checks.ipynb", cells)
