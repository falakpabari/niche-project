from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, G0d: rings from sparse labels

G0b used the true labels of every cell in the unseen patient's tissue to build the context rings. G0d asks how few labelled cells are needed. For each patient, a random subset of all its cells (any cell type) is treated as **labelled** at 10%, 3% or 1% (five independent draws each; draw d goes with fold repeat d); the other cells are unlabelled and contribute nothing. Each myeloid cell's context is then computed from the labelled cells only:

* **annulus 50-100 um**: fractions of the 11 types among labelled cells at 50 to 100 um, excluding the cell, its 1-hop and 2-hop Delaunay neighbors (all-cell Delaunay-50 graph);
* **ring 100-200 um**: fractions among labelled cells at 100 to 200 um;
* a ring with no labelled cell gets all zeros.

The input is the 347 genes plus the 22 ring fractions, same DM head, folds, seeds, scaling and scoring as G0b and R1 (LOPO, five repeats, fraction of the unseen patient's block ceiling). **Training patients get rings from their own random subsets at the same rate** (independent draws), so training and test inputs have the same noise; the unseen patient's labels beyond its random subset are never used. A **100% reference** (every cell labelled, same 50-100 um annulus) is included because this annulus is narrower than G0b's (G0b: everything within 100 um after the hop exclusion); G0b numbers are shown next to it."""),
("code", lib.replace("D_IN = 347", "D_IN = 369")),
("code", """import json, scipy.sparse as sp, os
from scipy.spatial import cKDTree
os.makedirs("g0d_cache", exist_ok = True)
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]; NT = len(TYPES)
def members(p):
    f = "g0d_cache/members_%s.npz" % p
    if os.path.exists(f): z = np.load(f); return sp.csr_matrix((np.ones(len(z["ai"])), z["ai"], z["ap"]), shape = tuple(z["shape"])), sp.csr_matrix((np.ones(len(z["ri"])), z["ri"], z["rp"]), shape = tuple(z["shape"])), z["code"]
    obs = pd.read_csv(D10(p) + "all_obs.csv"); E = np.load(D10(p) + "all_edges.npy"); n = len(obs); pos = obs[["x", "y"]].values; code = np.array([TYPES.index(t) if t in TYPES else -1 for t in obs.major])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape = (n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; A1 = A[mrow]; A2 = (A1 @ A) > 0; tree = cKDTree(pos)
    ai, ap, ri, rp = [], [0], [], [0]
    for r, q in enumerate(mrow):
        d = np.array(tree.query_ball_point(pos[q], 200.0)); dist = np.linalg.norm(pos[d] - pos[q], axis = 1); excl = set(A1[r].indices) | set(A2[r].indices) | {q}
        a = [c for c, dd in zip(d, dist) if 50 < dd <= 100 and c not in excl]; o = d[dist > 100]; ai += a; ap.append(len(ai)); ri += list(o); rp.append(len(ri))
    np.savez(f, ai = np.array(ai, np.int32), ap = np.array(ap), ri = np.array(ri, np.int32), rp = np.array(rp), shape = np.array([len(mrow), n]), code = code)
    return members(p)
MB = {p: members(p) for p in PATS}
for p in PATS: assert MB[p][0].shape[0] == len(P[p]["X"]); print(p, "myeloid cells %d, cells in annulus 50-100: mean %.1f, ring 100-200: mean %.1f (all cells, before labelling)" % (MB[p][0].shape[0], np.asarray(MB[p][0].sum(1)).mean(), np.asarray(MB[p][1].sum(1)).mean()), flush = True)
def rings(p, rate, seed):
    Ma, Mr, code = MB[p]; rng = np.random.default_rng(seed); lab = (rng.random(len(code)) < rate) & (code >= 0); O = sp.csr_matrix((np.ones(lab.sum()), (np.where(lab)[0], code[lab])), shape = (len(code), NT)); out = []
    for M in (Ma, Mr):
        c = np.asarray((M @ O).todense()); s = c.sum(1, keepdims = True); out.append(np.where(s > 0, c / np.maximum(s, 1), 0).astype(np.float32)); out.append(s[:, 0])
    return out[0], out[2], out[1], out[3]
RATES = [1.0, 0.10, 0.03, 0.01]; rows, info = [], []
for rate in RATES:
    for unseen in PATS:
        others = [q for q in PATS if q != unseen]; U = P[unseen]; Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
        for rep in range(5):
            t0 = time.time(); seed0 = 10000 * int(rate * 100) + rep
            ann_u, ring_u, na_u, nr_u = rings(unseen, rate, seed0 + 7 * 1000 + PATS.index(unseen)); Fu = np.hstack([U["X"], ann_u, ring_u]).astype(np.float32)
            Fo = np.vstack([np.hstack([P[q]["X"], *rings(q, rate, seed0 + 1000 * (PATS.index(q) + 11))[:2]]) for q in others]).astype(np.float32)
            test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd)); r_l = evaluate(net, zs(Fu[test], mu, sd), y, U["ceil"], vu)
            rows.append(dict(rate = rate, unseen = unseen, repeat = rep, lopo = r_l["fraction"], sp_lopo = r_l["spearman"])); info.append(dict(rate = rate, unseen = unseen, repeat = rep, labelled_in_annulus = float(na_u.mean()), annulus_empty = float((na_u == 0).mean()), labelled_in_ring = float(nr_u.mean()), ring_empty = float((nr_u == 0).mean()))); print(rate, unseen, rep, "LOPO %.3f | %.0fs" % (r_l["fraction"], time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_g0d.csv", index = False); pd.DataFrame(info).to_csv("results_g0d_labelled_counts.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen")
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "G0b (all labels)": g0b.lopo}).join(res.groupby(["unseen", "rate"]).lopo.mean().unstack("rate").rename(columns = lambda r: "G0d %g%% labelled" % (100 * r))); T.to_csv("results_g0d_table.csv"); print(T.round(3).to_string()); print()
print("sd over repeats:"); print(res.groupby(["unseen", "rate"]).lopo.std().unstack("rate").round(3).to_string()); print()
print("Spearman LOPO:"); print(res.groupby(["unseen", "rate"]).sp_lopo.mean().unstack("rate").round(3).to_string()); print()
inf = pd.DataFrame(info).groupby(["unseen", "rate"])[["labelled_in_annulus", "annulus_empty", "labelled_in_ring", "ring_empty"]].mean(); print("labelled cells per myeloid cell in each ring, and share of empty rings (unseen patient):"); print(inf.round(2).to_string())"""),
]
build("g0d_sparse_labels.ipynb", cells)
