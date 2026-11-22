from nbtools import build
lib = open("lopo_lib.py").read().replace("nn.Linear(128, 11)", "nn.Linear(128, NOUT)").replace("N0 = 6.0", "N0 = 6.0\nNOUT = 11")
cells = [
("md", """# STEP 9 E1b: unlabeled neighbors counted as an `unlabeled` class

**Arms** (same pipeline, cells, seeds and block folds as `step9_e1_vascular_merge.ipynb`): the neighbors of a cell that carry no `major` label are counted as an extra `unlabeled` class, so the composition is the share of **all** neighbors and the head has one more output: (c) 10 types (vascular merged) + unlabeled, (d) 11 types + unlabeled. The per-cell number of unlabeled neighbors comes from the all-cell Delaunay-50 graph (`src/40_export_unlabeled_counts.py`, run on the VM; its labeled counts matched the earlier export exactly for all four patients). Ceilings are recomputed for each arm with the same random split-half of each cell's neighbors, now including the unlabeled class. Results are shown next to the excluded-unlabeled arms of E1."""),
("code", lib),
("code", """def merge_counts(c):
    out = np.delete(c, 10, axis=1).copy(); out[:, 2] = c[:, 2] + c[:, 10]; return out          # vascular = endothelial + pericytes, placed at column 2

def ceiling_counts(counts, rng, nperm=6):
    m = counts.sum(1).astype(int); ok = np.where(m >= 2)[0]; rs = []; K = counts.shape[1]
    for _ in range(nperm):
        A = np.zeros((len(ok), K)); Bm = np.zeros_like(A)
        for k, i in enumerate(ok):
            h = m[i] // 2; a = rng.multivariate_hypergeometric(counts[i].astype(int), h); b = rng.multivariate_hypergeometric(counts[i].astype(int) - a, h); A[k] = a / h; Bm[k] = b / h
        rs.append(np.corrcoef((A - A.mean(0)).ravel(), (Bm - Bm.mean(0)).ravel())[0, 1])
    r = float(np.mean(rs)); return 2 * r / (1 + r)

def affine_apply(p, pd_, yd):
    out = np.empty_like(p)
    for j in range(p.shape[1]):
        if pd_[:, j].std() > 1e-9: a, b = np.polyfit(pd_[:, j], yd[:, j], 1)[::-1]
        else: a, b = yd[:, j].mean() - pd_[:, j].mean(), 1.0
        out[:, j] = np.clip(a + b * p[:, j], 0, 1)
    return out

ORIG = {q: dict(counts=P[q]["counts"].copy(), comp=P[q]["comp"].copy()) for q in PATS}
ARMS = {"10 types + unlabeled class": True, "11 types + unlabeled class": False}
rows = []
for arm, merge in ARMS.items():
    NOUT = (10 if merge else 11) + 1
    for q in PATS:
        c = merge_counts(ORIG[q]["counts"]) if merge else ORIG[q]["counts"]; c = np.column_stack([c, np.load(ROOT + q + "/xenium_unlabeled_counts.npy")]); tot = c.sum(1, keepdims=True); P[q]["counts"] = c.astype(np.float32); P[q]["comp"] = np.where(tot > 0, c / np.maximum(tot, 1), 0).astype(np.float32); P[q]["total"] = tot[:, 0].astype(np.float32)
    for unseen in PATS:
        others = [q for q in PATS if q != unseen]; U = P[unseen]
        Xo = np.vstack([P[q]["X"] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; train_u = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]; ceil = ceiling_counts(U["counts"][test], np.random.default_rng(55 + rep))
            rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Xo[fit]); Zo = torch.tensor(zs(Xo, mu, sd)); net = train_dm(Zo, torch.tensor(Cnt), torch.tensor(No), fit, val, rep); pall = predict_dm(net, zs(U["X"], mu, sd)); p = pall[test]
            o = np.random.default_rng(1000 + rep).permutation(train_u); wval, wfit = o[:1000], o[1000:]; mu_w, sd_w = stats(U["X"][train_u])
            netw = train_dm(torch.tensor(zs(U["X"], mu_w, sd_w)), torch.tensor(U["counts"]), torch.tensor(U["total"]), wfit, wval, rep); pw = predict_dm(netw, zs(U["X"][test], mu_w, sd_w))
            cal = []
            for dd_ in range(5):
                draw = np.random.default_rng(10000 * rep + dd_ + 31).choice(train_u, 200, replace=False); cal.append(r2(y, affine_apply(p, pall[draw], U["comp"][draw])) / ceil)
            rows.append(dict(arm=arm, unseen=unseen, repeat=rep, ceiling=ceil, within=r2(y, pw) / ceil, lopo=r2(y, p) / ceil, lopo_cal200=float(np.mean(cal)), sp_within=spearman_mean(pw, y), sp_lopo=spearman_mean(p, y)))
            print(arm[:10], unseen, rep, "ceiling %.3f | within %.3f | LOPO %.3f | LOPO+200 %.3f | %.0fs" % (ceil, rows[-1]["within"], rows[-1]["lopo"], rows[-1]["lopo_cal200"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_e1b_unlabeled_class.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
e1 = pd.read_csv("results_e1_vascular_merge.csv"); allr = pd.concat([e1, res]); g = allr.groupby(["arm", "unseen"])[["ceiling", "within", "lopo", "lopo_cal200", "sp_within", "sp_lopo"]].mean(); g["loss"] = g.within - g.lopo
print(g.round(3).to_string())
for a, b in [("11 types, unlabeled excluded", "11 types + unlabeled class"), ("10 types (vascular merged), unlabeled excluded", "10 types + unlabeled class")]:
    print("\\nchange from counting unlabeled as a class,", a, "->", b); print((g.xs(b, level=0)[["ceiling", "within", "lopo", "lopo_cal200", "loss"]] - g.xs(a, level=0)[["ceiling", "within", "lopo", "lopo_cal200", "loss"]]).round(3).to_string())"""),
]
build("step9_e1b_unlabeled_class.ipynb", cells)
