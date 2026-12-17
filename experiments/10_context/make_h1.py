from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, H1: environmental axes as context

**Axes** (computed per myeloid cell from the Xenium section of its own patient; for the context tests they are oracle inputs like G0b):

* **hypoxia distance**: a hypoxia program score per cell (mean of the within-patient z-scored log expression of VEGFA, BNIP3, HILPDA and ALDOA, the only four canonical hypoxia genes on the 347-gene panel), smoothed as the mean over all cells within 200 um; the hypoxic region = the 10% of cells with the highest smoothed score; the axis = log(1 + distance in um to the nearest hypoxic-region cell);
* **vessel distance**: log(1 + distance in um to the nearest endothelial cell).

To avoid the leak found in G0, both distances ignore the cell itself and its **1-hop and 2-hop Delaunay neighbors** (a neighbor that is an endothelial cell would otherwise show up directly in the composition target). **LYNX pseudotime** is not part of these tests: it exists only for SNU21 (one patient, so no leave-one-patient-out is possible) and the per-cell values are on the VM (`results/lynx_snu21_t.parquet`), not in the local copy.

**Ceiling of an axis.** Random split of the reference set (hypoxic-region cells, or endothelial cells) into two halves, the axis is computed from each half, Pearson r over the patient's myeloid cells, Spearman-Brown 2r/(1+r) (the same construction as the composition ceiling; it is conservative because each half is a sparser reference).

**(a)** Predict both axes from expression (same 347-256-128 body, MSE on axes standardized with the training patients' statistics), LOPO, held-out blocks, five repeats: R2 of the unseen patient's axis divided by its ceiling, and Spearman. **(b)** DM head with the true axes as extra inputs, LOPO, same folds, seeds and scoring as R1 and G0b. **(c)** The same with *predicted* axes as the inputs, nested as in G0c (the training patients' inputs predicted by heads trained on the other two training patients; the unseen patient's by heads trained on the three)."""),
("code", lib),
("code", """import json, scipy.sparse as sp, os
from scipy.spatial import cKDTree
os.makedirs("h1_cache", exist_ok = True)
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
GENES = open(ROOT + "SNU18/genes.txt").read().split("\\n"); HYP = [GENES.index(g) for g in ["VEGFA", "BNIP3", "HILPDA", "ALDOA"]]
def nearest_dist(tree, ref_ids, qpos, qids, excl_lists):
    k = min(40, len(ref_ids)); d, j = tree.query(qpos, k = k); out = np.zeros(len(qids))
    for r in range(len(qids)):
        ok = [dd for dd, jj in zip(d[r], j[r]) if ref_ids[jj] not in excl_lists[r]]; out[r] = ok[0] if ok else d[r][-1]
    return out
def axes(p):
    f = "h1_cache/axes_%s.npz" % p
    if os.path.exists(f): z = np.load(f); return {k: z[k] for k in z.files}
    obs = pd.read_csv(D10(p) + "all_obs.csv"); E = np.load(D10(p) + "all_edges.npy"); n = len(obs); pos = obs[["x", "y"]].values; major = obs.major.values; rng = np.random.default_rng(0)
    Cn = sp.load_npz(D10(p) + "all_counts.npz").tocsr()[:, HYP].astype(np.float32).toarray(); tot = np.load(D10(p) + "all_total.npy"); L = np.log1p(Cn / np.maximum(tot, 1)[:, None] * 1e4); score = ((L - L.mean(0)) / (L.std(0) + 1e-6)).mean(1)
    tree = cKDTree(pos); smooth = np.zeros(n)
    for s in range(0, n, 20000):
        q = np.arange(s, min(n, s + 20000)); lst = tree.query_ball_point(pos[q], 200.0, workers = -1); lens = np.array([len(l) for l in lst]); flat = np.concatenate([np.array(l, int) for l in lst]); off = np.concatenate([[0], np.cumsum(lens)[:-1]])
        smooth[q] = np.add.reduceat(score[flat], off) / lens
    H = np.where(smooth >= np.percentile(smooth, 90))[0]; V = np.where(major == "endothelial")[0]
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape = (n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; A1 = A[mrow]; A2 = (A1 @ A) > 0
    excl = [set(A1[r].indices) | set(A2[r].indices) | {q} for r, q in enumerate(mrow)]; out = {}
    for name, ref in (("hyp", H), ("ves", V)):
        full = nearest_dist(cKDTree(pos[ref]), ref, pos[mrow], mrow, excl); perm = rng.permutation(len(ref)); ha, hb = ref[perm[: len(ref) // 2]], ref[perm[len(ref) // 2:]]
        da = nearest_dist(cKDTree(pos[ha]), ha, pos[mrow], mrow, excl); db = nearest_dist(cKDTree(pos[hb]), hb, pos[mrow], mrow, excl); r = np.corrcoef(np.log1p(da), np.log1p(db))[0, 1]
        out[name] = np.log1p(full).astype(np.float32); out[name + "_ceiling"] = np.array(2 * r / (1 + r)); out[name + "_nref"] = np.array(len(ref))
    np.savez(f, **out); return out
AX = {p: axes(p) for p in PATS}
for p in PATS:
    assert len(AX[p]["hyp"]) == len(P[p]["X"]); print(p, "reference cells: hypoxic region %d, endothelial %d | median distance (um): hypoxia %.0f, vessel %.0f | ceilings (Spearman-Brown): hypoxia %.2f, vessel %.2f" % (AX[p]["hyp_nref"], AX[p]["ves_nref"], np.expm1(np.median(AX[p]["hyp"])), np.expm1(np.median(AX[p]["ves"])), AX[p]["hyp_ceiling"], AX[p]["ves_ceiling"]), flush = True)
    P[p]["axes"] = np.stack([AX[p]["hyp"], AX[p]["ves"]], 1)
def make_reg(d_in, d_out): return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, d_out))
def train_reg(Z, Y, fit, val, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_reg(Z.shape[1], Y.shape[1]); opt = torch.optim.Adam(net.parameters(), lr = 5e-4, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(4000):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); loss = ((net(Z[b]) - Y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = ((net(Z[vi]) - Y[vi]) ** 2).mean().item()
            if v < best - 1e-5: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
REG = {}
def reg_heads(train):
    key = tuple(sorted(train))
    if key in REG: return REG[key]
    Xo = np.vstack([P[q]["X"] for q in train]); Yo = np.vstack([P[q]["axes"] for q in train]); rng = np.random.default_rng(0); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
    mu, sd = stats(Xo[fit]); ym, ys = Yo[fit].mean(0), Yo[fit].std(0); net = train_reg(torch.tensor(zs(Xo, mu, sd)), torch.tensor(((Yo - ym) / ys).astype(np.float32)), fit, val, 0); REG[key] = (net, mu, sd, ym, ys); print("axis heads trained on", key, flush = True); return REG[key]
def reg_pred(train, target):
    net, mu, sd, ym, ys = reg_heads(train)
    with torch.no_grad(): return net(torch.tensor(zs(P[target]["X"], mu, sd))).numpy() * ys + ym
AXN = ["hyp", "ves"]; VARS = ["hypoxia distance", "vessel distance", "both axes"]; COLS = {"hypoxia distance": [0], "vessel distance": [1], "both axes": [0, 1]}
rows, qual = [], []
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]; pred_u = reg_pred(others, unseen); pred_in = {q: reg_pred([o for o in others if o != q], q) for q in others}
    for rep in range(5):
        test = np.where(U["hold"][:, rep])[0]
        for a, nm in enumerate(AXN): ce = float(AX[unseen][nm + "_ceiling"]); y = U["axes"][test, a]; pr = pred_u[test, a]; r2a = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum(); qual.append(dict(unseen = unseen, repeat = rep, axis = nm, r2 = r2a, ceiling = ce, fraction = r2a / ce, spearman = float(spearmanr(pr, y).correlation)))
    for source in ["true", "predicted"]:
        for variant in VARS:
            c = COLS[variant]; Fu = np.hstack([U["X"], (U["axes"] if source == "true" else pred_u)[:, c]]).astype(np.float32); Fo = np.vstack([np.hstack([P[q]["X"], (P[q]["axes"] if source == "true" else pred_in[q])[:, c]]) for q in others]).astype(np.float32); D_IN = Fu.shape[1]
            Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
            for rep in range(5):
                t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
                mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd)); r_l = evaluate(net, zs(Fu[test], mu, sd), y, U["ceil"], vu)
                rows.append(dict(source = source, variant = variant, unseen = unseen, repeat = rep, lopo = r_l["fraction"], sp_lopo = r_l["spearman"])); print(source, variant, unseen, rep, "LOPO %.3f | %.0fs" % (r_l["fraction"], time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_h1.csv", index = False); pd.DataFrame(qual).to_csv("results_h1_axis_prediction.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen")
q = pd.DataFrame(qual).groupby(["unseen", "axis"])[["r2", "ceiling", "fraction", "spearman"]].mean(); q.to_csv("results_h1_axis_prediction_table.csv"); print("(a) axis prediction from expression, LOPO (R2, ceiling, fraction of ceiling, Spearman):"); print(q.round(3).to_string()); print()
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "G0b oracle rings": g0b.lopo}).join(res.groupby(["unseen", "source", "variant"]).lopo.mean().unstack(["source", "variant"])); T.to_csv("results_h1_table.csv")
print("(b) true axes and (c) predicted axes as context, DM head LOPO fraction of the unseen patient's ceiling:"); print(T.round(3).to_string()); print()
print("Spearman LOPO:"); print(res.groupby(["unseen", "source", "variant"]).sp_lopo.mean().unstack(["source", "variant"]).round(3).to_string()); print()
print("sd over repeats:"); print(res.groupby(["unseen", "source", "variant"]).lopo.std().unstack(["source", "variant"]).round(3).to_string())"""),
]
build("h1_environment_axes.ipynb", cells)
