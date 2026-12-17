from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, G0c: estimated context instead of oracle rings

G0b showed that the true annulus (100 um, minus the cell's 1-hop and 2-hop Delaunay neighbors) and the true 100 to 200 um ring lift LOPO well above R1 (SNU18 17% to 55%), but those inputs come from the unseen patient's labels. G0c asks how much of that gain survives when the context is **estimated without any label of the unseen patient**. The local model is the same DM head as G0b and R1 (same folds, seeds, scaling, scoring, five repeats); only its context inputs change.

**Nested LOPO (no leak).** For unseen patient u, the three training patients are given *estimated* context too, each by heads trained on the other two training patients only (inner leave-one-out), so the local model learns from context of the same quality it will see at test time; the unseen patient's context comes from heads trained on all three training patients. u's labels are never used.

**(i) Predicted from expression.** Two extra DM heads (same architecture as R1, expression in, 11-type composition out) are trained to predict the annulus-100 counts and the ring 100-200 counts from expression on the training patients (one seed; 1,000 pooled validation cells for early stopping). Their predicted compositions are the 22 context inputs of the local model. Ring-prediction quality is reported as the fraction of the ring's own split-half ceiling (random split of each cell's ring members into two halves, centred Pearson r over cells and types, Spearman-Brown 2r/(1+r)), LOPO, on the same held-out blocks.

**(ii) Transductive smoothing.** The R1-type local head (expression to the Delaunay-50 neighbor composition) is trained on the training patients. For every myeloid cell of the unseen patient, its regional context is the **average of the local predictions over its k nearest cells in a Harmony space** (k = 30 and 100; k includes the cell itself; neighbors are searched within that patient only; no label of the patient is used). Harmony is run once on 50 principal components of the pooled-standardized 347 genes, batch = patient (the global run used in D5; in STEP9 Harmony followed by the DM head lowered LOPO accuracy by 11 to 22 points, here it only defines neighbors). Variants: k = 30 (11 inputs), k = 100 (11 inputs), both (22 inputs). Note this smoothed vector estimates the *immediate-neighbor* composition averaged over expression neighbors, not the annulus; it is a different quantity from the rings of (i)."""),
("code", lib),
("code", """import json, scipy.sparse as sp, pickle, os
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import harmonypy as hm
os.makedirs("g0c_cache", exist_ok = True)
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]; NT = len(TYPES)
def context(p):
    f = "g0c_cache/ctx_%s.npz" % p
    if os.path.exists(f): z = np.load(f); return {k: z[k] for k in z.files}
    obs = pd.read_csv(D10(p) + "all_obs.csv"); E = np.load(D10(p) + "all_edges.npy"); n = len(obs); pos = obs[["x", "y"]].values; code = np.array([TYPES.index(t) if t in TYPES else -1 for t in obs.major]); rng = np.random.default_rng(0)
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape = (n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; A1 = A[mrow]; A2 = (A1 @ A) > 0; tree = cKDTree(pos)
    out = {k: np.zeros((len(mrow), NT), np.int32) for k in ["ann", "ring", "annA", "annB", "ringA", "ringB"]}
    for r, q in enumerate(mrow):
        d = np.array(tree.query_ball_point(pos[q], 200.0)); dist = np.linalg.norm(pos[d] - pos[q], axis = 1); excl = set(A1[r].indices) | set(A2[r].indices) | {q}
        inner = np.array([c for c, dd in zip(d, dist) if dd <= 100 and c not in excl], int); outer = d[dist > 100]
        for name, arr in (("ann", inner), ("ring", outer)):
            t = code[arr]; t = t[t >= 0]; coin = rng.random(len(t)) < 0.5
            out[name][r] = np.bincount(t, minlength = NT); out[name + "A"][r] = np.bincount(t[coin], minlength = NT); out[name + "B"][r] = np.bincount(t[~coin], minlength = NT)
    np.savez(f, **out); return out
CT = {p: context(p) for p in PATS}
for p in PATS: assert len(CT[p]["ann"]) == len(P[p]["X"]); print(p, "annulus labeled cells per myeloid cell: mean %.1f, ring: mean %.1f" % (CT[p]["ann"].sum(1).mean(), CT[p]["ring"].sum(1).mean()), flush = True)
def frac(c): s = c.sum(1, keepdims = True); return np.where(s > 0, c / np.maximum(s, 1), 0).astype(np.float32)
def sb_ceiling(a, b):
    ok = (a.sum(1) > 0) & (b.sum(1) > 0); A, B = frac(a[ok]), frac(b[ok]); A = A - A.mean(0); B = B - B.mean(0); r = (A * B).sum() / np.sqrt((A ** 2).sum() * (B ** 2).sum()); return 2 * r / (1 + r)
# ---- Harmony space, one global run
pooled = np.vstack([P[p]["X"] for p in PATS]); mu_g, sd_g = stats(pooled); Zg = zs(pooled, mu_g, sd_g); pcs = PCA(50, random_state = 0).fit_transform(Zg); bt = np.concatenate([[p] * len(P[p]["X"]) for p in PATS])
ho = hm.run_harmony(pcs, pd.DataFrame({"batch": bt}), "batch", max_iter_harmony = 20, verbose = False); H = np.asarray(ho.Z_corr); H = H.T if H.shape[0] == pcs.shape[1] else H
off = np.cumsum([0] + [len(P[p]["X"]) for p in PATS]); KN = {}
for i, p in enumerate(PATS): Hp = H[off[i]:off[i + 1]]; KN[p] = NearestNeighbors(n_neighbors = 100).fit(Hp).kneighbors(Hp)[1]
print("Harmony space and kNN done", flush = True)
# ---- heads
def predict_frac(net, X, mu, sd):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(zs(X, mu, sd)))); return (a / a.sum(1, keepdim = True)).numpy()
TARGETS = {"comp": lambda p: P[p]["counts"], "ann": lambda p: CT[p]["ann"], "ring": lambda p: CT[p]["ring"]}
HEAD = {}
def heads(train):
    key = tuple(sorted(train))
    if key in HEAD: return HEAD[key]
    global D_IN; D_IN = 347; Xo = np.vstack([P[q]["X"] for q in train]); rng = np.random.default_rng(0); order = rng.permutation(len(Xo)); val, fit0 = order[:1000], order[1000:]; mu, sd = stats(Xo[fit0]); Zo = torch.tensor(zs(Xo, mu, sd)); res = {}
    for name, g in TARGETS.items():
        C = np.vstack([g(q) for q in train]).astype(np.float32); N = C.sum(1).astype(np.float32); fit = fit0[N[fit0] > 0]; net = train_dm(Zo, torch.tensor(C), torch.tensor(N), fit, val, 0); res[name] = (net, mu, sd)
    print("heads trained on", key, flush = True); HEAD[key] = res; return res
def head_pred(train, target):
    h = heads(train); return {name: predict_frac(*h[name][:1], P[target]["X"], *h[name][1:]) for name in h}
def smooth(pred, p, k): return pred[KN[p][:, :k]].mean(1).astype(np.float32)
rows, qual = [], []
VARS = ["(i) predicted rings", "(ii) smoothed, k=30", "(ii) smoothed, k=100", "(ii) smoothed, k=30 and 100"]
def ctx_features(variant, pr, p):
    if variant == VARS[0]: return [pr["ann"], pr["ring"]]
    s30, s100 = smooth(pr["comp"], p, 30), smooth(pr["comp"], p, 100)
    return {VARS[1]: [s30], VARS[2]: [s100], VARS[3]: [s30, s100]}[variant]
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]; pr_u = head_pred(others, unseen); pr_in = {q: head_pred([o for o in others if o != q], q) for q in others}
    # ring-prediction quality, LOPO, on the held-out blocks
    for rep in range(5):
        test = np.where(U["hold"][:, rep])[0]
        for name in ("ann", "ring"):
            ok = CT[unseen][name][test].sum(1) > 0; t = test[ok]; y = frac(CT[unseen][name][t]); ce = sb_ceiling(CT[unseen][name + "A"][t], CT[unseen][name + "B"][t]); qual.append(dict(unseen = unseen, repeat = rep, ring = name, r2 = r2(y, pr_u[name][t]), ceiling = ce, fraction = r2(y, pr_u[name][t]) / ce, spearman = spearman_mean(pr_u[name][t], y)))
    for variant in VARS:
        Fu = np.hstack([U["X"]] + ctx_features(variant, pr_u, unseen)); Fo = np.vstack([np.hstack([P[q]["X"]] + ctx_features(variant, pr_in[q], q)) for q in others]); D_IN = Fu.shape[1]
        Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd)); r_l = evaluate(net, zs(Fu[test], mu, sd), y, U["ceil"], vu)
            rows.append(dict(variant = variant, unseen = unseen, repeat = rep, lopo = r_l["fraction"], sp_lopo = r_l["spearman"])); print(variant, unseen, rep, "LOPO %.3f | %.0fs" % (r_l["fraction"], time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_g0c.csv", index = False); pd.DataFrame(qual).to_csv("results_g0c_ring_quality.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen")
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "G0b oracle, both rings": g0b.lopo}).join(res.groupby(["unseen", "variant"]).lopo.mean().unstack("variant")[VARS]); T.to_csv("results_g0c_table.csv")
print("local LOPO, fraction of the unseen patient's ceiling:"); print(T.round(3).to_string()); print()
S = pd.DataFrame({"R1 Spearman": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman, "G0b oracle": g0b.sp_lopo}).join(res.groupby(["unseen", "variant"]).sp_lopo.mean().unstack("variant")[VARS]); print("Spearman:"); print(S.round(3).to_string()); print()
print("sd over repeats:"); print(res.groupby(["unseen", "variant"]).lopo.std().unstack("variant")[VARS].round(3).to_string()); print()
q = pd.DataFrame(qual); Q = q.groupby(["unseen", "ring"])[["fraction", "ceiling", "spearman"]].mean().unstack("ring"); Q.to_csv("results_g0c_ring_quality_table.csv"); print("ring-prediction quality, LOPO (fraction of the ring's own ceiling; ceiling; Spearman):"); print(Q.round(3).to_string()); print()
T["gain over R1, (i)"] = T[VARS[0]] - T["R1 LOPO"]; T["oracle gain"] = T["G0b oracle, both rings"] - T["R1 LOPO"]; T["share of oracle gain kept, (i)"] = T["gain over R1, (i)"] / T["oracle gain"]
for v in VARS[1:]: T["share kept, " + v] = (T[v] - T["R1 LOPO"]) / T["oracle gain"]
print(T.filter(like = "share").round(3).to_string())"""),
]
build("g0c_estimated_context.ipynb", cells)
