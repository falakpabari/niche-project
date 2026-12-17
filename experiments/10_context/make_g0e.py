from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, G0e: tumor-level context distribution

G0b gave the DM head each cell's own true rings (annulus and 100 to 200 um ring, 22 inputs). G0e gives it only the **tumor-level distribution** of that context: for each test cell, the 22-vector is replaced by **K = 50 independent draws** from the unseen patient's own empirical distribution of true ring vectors (random myeloid cells of that patient, drawn with replacement and unrelated to the test cell), the head is evaluated at each draw, and the 50 predicted compositions are averaged. The model is the G0b model (trained on the three training patients with their own true rings, same folds, seeds, scaling, scoring, five repeats); only the test-time input differs. This is an oracle at tumor level (it uses the unseen patient's labels in aggregate, not cell by cell) and answers: does knowing the tumor's context distribution, without knowing which cell has which context, add anything? Reference rows from the same trained nets: (i) the cell's own true rings (should reproduce G0b), (ii) G0e, (iii) a control with K = 50 draws from the pooled training patients' distribution (no information about the unseen patient)."""),
("code", lib.replace("D_IN = 347", "D_IN = 369")),
("code", """import json
CT = {p: dict(np.load("g0c_cache/ctx_%s.npz" % p)) for p in PATS}
def frac(c): s = c.sum(1, keepdims = True); return np.where(s > 0, c / np.maximum(s, 1), 0).astype(np.float32)
CTX = {p: np.hstack([frac(CT[p]["ann"]), frac(CT[p]["ring"])]) for p in PATS}
for p in PATS: assert len(CTX[p]) == len(P[p]["X"])
K = 50; rows = []
def predict_ctx(net, X, ctx, mu, sd):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(zs(np.hstack([X, ctx]), mu, sd)))); return (a / a.sum(1, keepdim = True)).numpy()
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]; Fo = np.vstack([np.hstack([P[q]["X"], CTX[q]]) for q in others]).astype(np.float32); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); pool = np.vstack([CTX[q] for q in others])
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
        mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); Xt = U["X"][test]; rg = np.random.default_rng(rep)
        p_true = predict_ctx(net, Xt, CTX[unseen][test], mu, sd)
        p_g0e = np.mean([predict_ctx(net, Xt, CTX[unseen][rg.integers(0, len(CTX[unseen]), len(test))], mu, sd) for _ in range(K)], 0)
        p_ctl = np.mean([predict_ctx(net, Xt, pool[rg.integers(0, len(pool), len(test))], mu, sd) for _ in range(K)], 0)
        for name, p in [("(i) own true rings (G0b)", p_true), ("(ii) G0e: K = 50 draws from the unseen patient's distribution", p_g0e), ("(iii) control: K = 50 draws from the training patients' distribution", p_ctl)]: rows.append(dict(variant = name, unseen = unseen, repeat = rep, lopo = r2(y, p) / U["ceil"], sp_lopo = spearman_mean(p, y)))
        print(unseen, rep, " | ".join("%s %.3f" % (r["variant"][:5], r["lopo"]) for r in rows[-3:]), "| %.0fs" % (time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_g0e.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); VG = list(res.variant.unique())
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction}).join(res.groupby(["unseen", "variant"]).lopo.mean().unstack("variant")[VG]); T.to_csv("results_g0e_table.csv"); print("LOPO fraction of the unseen patient's ceiling:"); print(T.round(3).to_string()); print()
print("Spearman:"); print(res.groupby(["unseen", "variant"]).sp_lopo.mean().unstack("variant")[VG].round(3).to_string()); print(); print("sd over repeats:"); print(res.groupby(["unseen", "variant"]).lopo.std().unstack("variant")[VG].round(3).to_string())"""),
]
build("g0e_tumor_level_context.ipynb", cells)
