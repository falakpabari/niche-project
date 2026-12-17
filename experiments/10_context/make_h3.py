from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, H3: quantile mapping of the predicted rings

G0c (i) predicted the annulus (100 um minus 1-hop and 2-hop neighbors) and the 100 to 200 um ring from expression: the order of cells is partly right (Spearman 0.28 to 0.47) but the levels are wrong across patients (negative R2). H3 keeps the predicted **order** and replaces the **levels**: for each of the 11 types and each ring, a cell's predicted fraction is replaced by the value at the same within-patient quantile (rank over the unseen patient's myeloid cells) of a target distribution:

* **(a) pooled training distribution**: the true ring fractions of the three training patients, pooled (no label of the unseen patient is used);
* **(b) G0e, the unseen patient's true distribution**: the true ring fractions of the unseen patient itself, per type, the marginal only (an oracle at tumor level: it uses the unseen patient's labels in aggregate, not cell by cell).

The mapped 22 fractions are the context inputs of the G0b/R1 DM head (same folds, seeds, scaling, scoring, nested as in G0c: a training patient's inputs come from heads trained on the other two training patients and are mapped to the pooled true distribution of those two (a) or to its own true distribution (b)). LOPO fraction of the unseen patient's ceiling, five repeats, against R1, G0c (i) and G0b. The ring heads are the G0c heads (one seed), retrained here with identical code."""),
("code", lib),
("code", """import json, os, pickle
from scipy.stats import rankdata
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]; NT = len(TYPES)
CT = {p: dict(np.load("g0c_cache/ctx_%s.npz" % p)) for p in PATS}
def frac(c): s = c.sum(1, keepdims = True); return np.where(s > 0, c / np.maximum(s, 1), 0).astype(np.float32)
TRUE = {p: {r: frac(CT[p][r]) for r in ("ann", "ring")} for p in PATS}; NONEMPTY = {p: {r: CT[p][r].sum(1) > 0 for r in ("ann", "ring")} for p in PATS}
for p in PATS: assert len(TRUE[p]["ann"]) == len(P[p]["X"])
def predict_frac(net, X, mu, sd):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(zs(X, mu, sd)))); return (a / a.sum(1, keepdim = True)).numpy()
HEAD = {}
def heads(train):
    key = tuple(sorted(train))
    if key in HEAD: return HEAD[key]
    global D_IN; D_IN = 347; Xo = np.vstack([P[q]["X"] for q in train]); rng = np.random.default_rng(0); order = rng.permutation(len(Xo)); val, fit0 = order[:1000], order[1000:]; mu, sd = stats(Xo[fit0]); Zo = torch.tensor(zs(Xo, mu, sd)); res = {}
    for name in ("ann", "ring"):
        C = np.vstack([CT[q][name] for q in train]).astype(np.float32); N = C.sum(1).astype(np.float32); fit = fit0[N[fit0] > 0]; res[name] = (train_dm(Zo, torch.tensor(C), torch.tensor(N), fit, val, 0), mu, sd)
    print("heads trained on", key, flush = True); HEAD[key] = res; return res
def head_pred(train, target): h = heads(train); return {n: predict_frac(*h[n][:1], P[target]["X"], *h[n][1:]) for n in h}
def qmap(pred, pool):
    out = np.zeros_like(pred); n = len(pred)
    for j in range(pred.shape[1]): u = (rankdata(pred[:, j]) - 0.5) / n; out[:, j] = np.quantile(pool[:, j], u)
    return out.astype(np.float32)
def pool_of(patients, name): return np.vstack([TRUE[q][name][NONEMPTY[q][name]] for q in patients])
VARS = ["raw predicted rings (G0c i)", "(a) mapped to pooled training distribution", "(b) mapped to the unseen patient's true distribution (G0e)"]
def feats(variant, pr, target, train_set):
    if variant == VARS[0]: return [pr["ann"], pr["ring"]]
    out = []
    for name in ("ann", "ring"):
        pool = pool_of(train_set, name) if variant == VARS[1] else TRUE[target][name][NONEMPTY[target][name]]; out.append(qmap(pr[name], pool))
    return out
rows, qual = [], []
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]; pr_u = head_pred(others, unseen); pr_in = {q: head_pred([o for o in others if o != q], q) for q in others}
    for variant in VARS:
        Fu = np.hstack([U["X"]] + feats(variant, pr_u, unseen, others)); Fo = np.vstack([np.hstack([P[q]["X"]] + feats(variant, pr_in[q], q, [o for o in others if o != q])) for q in others]); D_IN = Fu.shape[1]
        if variant != VARS[0]:
            fm = feats(variant, pr_u, unseen, others)
            for rep in range(5):
                test = np.where(U["hold"][:, rep])[0]
                for k, name in enumerate(("ann", "ring")):
                    ok = NONEMPTY[unseen][name][test]; t = test[ok]; y = TRUE[unseen][name][t]; qual.append(dict(unseen = unseen, repeat = rep, variant = variant, ring = name, r2 = r2(y, fm[k][t]), spearman = spearman_mean(fm[k][t], y)))
        Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd)); r_l = evaluate(net, zs(Fu[test], mu, sd), y, U["ceil"], vu)
            rows.append(dict(variant = variant, unseen = unseen, repeat = rep, lopo = r_l["fraction"], sp_lopo = r_l["spearman"])); print(variant[:30], unseen, rep, "LOPO %.3f | %.0fs" % (r_l["fraction"], time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_h3.csv", index = False); pd.DataFrame(qual).to_csv("results_h3_ring_quality.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen")
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "G0b oracle rings": g0b.lopo}).join(res.groupby(["unseen", "variant"]).lopo.mean().unstack("variant")[VARS]); T.to_csv("results_h3_table.csv"); print("local LOPO, fraction of the unseen patient's ceiling:"); print(T.round(3).to_string()); print()
print("Spearman LOPO:"); print(res.groupby(["unseen", "variant"]).sp_lopo.mean().unstack("variant")[VARS].round(3).to_string()); print()
print("sd over repeats:"); print(res.groupby(["unseen", "variant"]).lopo.std().unstack("variant")[VARS].round(3).to_string()); print()
q = pd.DataFrame(qual).groupby(["unseen", "variant", "ring"])[["r2", "spearman"]].mean().unstack(["variant", "ring"]); print("mapped ring quality, held-out blocks (R2, Spearman of the mapped fractions against the true ring fractions):"); print(q.round(3).to_string())"""),
]
build("h3_quantile_mapping.ipynb", cells)
