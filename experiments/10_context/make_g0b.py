from nbtools import build
lib = open("lopo_lib.py").read().replace("D_IN = 347", "D_IN = 369")
cells = [
("md", """# STEP 10, G0b: multi-resolution context without leakage

**Why this rerun.** G0 (`g0_oracle_context.ipynb`, kept only as the explanation for this rerun) is **leaked**: its 100 um region contained the cell's own Delaunay-50 neighbors, which are exactly what the head is scored on, so the input partly contained the answer (SNU21 reached 105% of its ceiling, more than the ceiling allows). Its numbers are not evidence about tissue context.

**G0b.** Same DM head, folds, seeds, scaling and scoring as G0 and R1 (three patients train, the fourth is scored on its held-out blocks; five repeats). The context inputs are now computed on the patient's all-cell Delaunay-50 graph (`step10/all_edges.npy`, all cell types) and exclude the cell and its **1-hop and 2-hop Delaunay neighbors**:

* **annulus 100**: fractions of the 11 labeled types among cells within 100 um, excluding the cell, its 1-hop and its 2-hop Delaunay neighbors;
* **ring 100-200**: fractions of the 11 labeled types among cells at 100 to 200 um;
* **both**: the two sets of fractions together.

No patient type frequencies are used (G0 showed they only hurt). The inputs are still oracle inputs (true labels of the unseen patient's tissue, no positions of the scored cells are used but their surroundings' labels are), so the result is an upper bound on what unseen-patient tissue context could give, now without the neighbor leak. A check that the leak is gone: no patient's fraction of ceiling may exceed 100%."""),
("code", lib),
("code", """import json, scipy.sparse as sp
from scipy.spatial import cKDTree
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
def context(p):
    obs = pd.read_csv(D10(p) + "all_obs.csv"); E = np.load(D10(p) + "all_edges.npy"); n = len(obs); pos = obs[["x", "y"]].values; code = np.array([TYPES.index(t) if t in TYPES else -1 for t in obs.major])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape = (n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; A1 = A[mrow]; A2 = (A1 @ A) > 0                    # rows: myeloid cells in the order of xenium_meta.csv
    tree = cKDTree(pos); ann = np.zeros((len(mrow), len(TYPES)), np.float32); ring = np.zeros_like(ann); nh = np.zeros(len(mrow))
    for r, q in enumerate(mrow):
        d = tree.query_ball_point(pos[q], 200.0); d = np.array(d); dist = np.linalg.norm(pos[d] - pos[q], axis = 1)
        excl = set(A1[r].indices) | set(A2[r].indices) | {q}; inner = np.array([c for c, dd in zip(d, dist) if dd <= 100 and c not in excl], int); outer = d[dist > 100]
        nh[r] = len(excl) - 1
        for arr, M in ((inner, ann), (outer, ring)):
            t = code[arr]; t = t[t >= 0]
            if len(t): M[r] = np.bincount(t, minlength = len(TYPES)) / len(t)
    return ann, ring, nh
for p in PATS:
    P[p]["ann"], P[p]["ring"], nh = context(p); print(p, "myeloid cells", len(nh), "| cells excluded as 1/2-hop neighbors: mean %.1f | annulus empty: %d | ring empty: %d" % (nh.mean(), int((P[p]["ann"].sum(1) == 0).sum()), int((P[p]["ring"].sum(1) == 0).sum())), flush = True)
    assert len(P[p]["ann"]) == len(P[p]["X"])
VARIANTS = [("annulus 100", True, False), ("ring 100-200", False, True), ("annulus 100 + ring 100-200", True, True)]
def features(p, a, r):
    cols = [P[p]["X"]] + ([P[p]["ann"]] if a else []) + ([P[p]["ring"]] if r else []); return np.hstack(cols).astype(np.float32)
rows = []
for vname, ua, ur in VARIANTS:
    D_IN = 347 + 11 * ua + 11 * ur
    Fe = {p: features(p, ua, ur) for p in PATS}
    for unseen in PATS:
        others = [q for q in PATS if q != unseen]; Fo = np.vstack([Fe[q] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); U = P[unseen]
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; train_u = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]
            rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd)); r_l = evaluate(net, zs(Fe[unseen][test], mu, sd), y, U["ceil"], vu)
            o = np.random.default_rng(1000 + rep).permutation(train_u); wval, wfit = o[:1000], o[1000:]; mu_w, sd_w = stats(Fe[unseen][train_u]); Zw = torch.tensor(zs(Fe[unseen], mu_w, sd_w))
            netw = train_dm(Zw, torch.tensor(U["counts"]), torch.tensor(U["total"]), wfit, wval, rep); r_w = evaluate(netw, zs(Fe[unseen][test], mu_w, sd_w), y, U["ceil"], val_unconf(netw, zs(Fe[unseen][wval], mu_w, sd_w)))
            rows.append(dict(variant = vname, unseen = unseen, repeat = rep, within = r_w["fraction"], lopo = r_l["fraction"], sp_within = r_w["spearman"], sp_lopo = r_l["spearman"]))
            print(vname[:20], unseen, rep, "within %.3f | LOPO %.3f | %.0fs" % (r_w["fraction"], r_l["fraction"], time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_g0b.csv", index = False)"""),
("code", """pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
base = pd.DataFrame({"R1 within": b.xs("DM, within patient", level=1).fraction, "R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "R1 Spearman LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman})
g = res.groupby(["variant", "unseen"])[["within", "lopo", "sp_lopo"]].mean(); T = g.join(res.groupby(["variant", "unseen"]).lopo.std().rename("lopo_sd")); T.to_csv("results_g0b_table.csv"); print(base.round(3).to_string()); print()
for v, _, _ in VARIANTS:
    t = T.xs(v, level = 0).join(base); t["change vs R1 LOPO (points)"] = t.lopo - t["R1 LOPO"]; print(v); print(t.round(3).to_string()); print()
print("leak check, largest mean fraction of ceiling over variants, settings and patients: %.3f" % max(T.lopo.max(), T.within.max()))
print("largest single-repeat fraction: %.3f" % max(res.lopo.max(), res.within.max()))"""),
]
build("g0b_context_annulus.ipynb", cells)
