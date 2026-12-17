from nbtools import build
lib = open("lopo_lib.py").read().replace("nn.Linear(128, 11)", "nn.Linear(128, NOUT)").replace("N0 = 6.0", "N0 = 6.0\nNOUT = 11")
cells = [
("md", """# STEP 9 E1: vascular merge (endothelial + pericytes) and unlabeled neighbors

**Arms, same pipeline for each** (within-patient DM as in R1, LOPO DM as in R1 with pooled scaling, LOPO + per-type affine calibration on 200 paired cells of the unseen patient as in C3, five repeats, same cells, seeds and block folds): (a) 11 types, unlabeled neighbors excluded (the 11-type numbers of R1 and C3, recomputed here with the same ceiling method as the merged arm); (b) 10 types, endothelial and pericytes merged into one `vascular` class (neighbor counts summed, composition = counts / labeled neighbors, so the unlabeled treatment is unchanged: excluded). **Ceilings** are recomputed per arm: for each held-out block set the neighbors of every cell are split at random into two equal halves, the halves' compositions are correlated (centered, flattened), Spearman-Brown corrected (mean of 6 splits), as in `09_noise_ceiling.py` (equivalent random split of the counts); the fraction is R2 divided by the arm's own ceiling.

**Unlabeled neighbors counted as a class** needs the number of unlabeled neighbors per cell, which is not in the exported arrays and cannot be rebuilt exactly off the VM (the authors' table has coordinates in a different frame; the all-cell graph is built from the section files). `src/40_export_unlabeled_counts.py` writes it; that arm is run once the counts are exported."""),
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
ARMS = {"11 types, unlabeled excluded": False, "10 types (vascular merged), unlabeled excluded": True}
rows = []
for arm, merge in ARMS.items():
    NOUT = 10 if merge else 11
    for q in PATS:
        c = merge_counts(ORIG[q]["counts"]) if merge else ORIG[q]["counts"]; tot = c.sum(1, keepdims=True); P[q]["counts"] = c.astype(np.float32); P[q]["comp"] = np.where(tot > 0, c / np.maximum(tot, 1), 0).astype(np.float32); P[q]["total"] = tot[:, 0].astype(np.float32)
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
res = pd.DataFrame(rows); res.to_csv("results_e1_vascular_merge.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
g = res.groupby(["arm", "unseen"])[["ceiling", "within", "lopo", "lopo_cal200", "sp_within", "sp_lopo"]].mean(); g["loss"] = g.within - g.lopo; print(g.round(3).to_string())
cj = {p: __import__("json").load(open(ROOT + p + "/ceiling.json"))["composition"]["block"]["mean"] for p in PATS}; print("\\nceiling.json block mean (11 types, as in R1):", {k: round(v, 3) for k, v in cj.items()})
a = g.xs("11 types, unlabeled excluded", level=0); b = g.xs("10 types (vascular merged), unlabeled excluded", level=0)
print("\\nchange from the merge (10 minus 11 types):"); print((b[["ceiling", "within", "lopo", "lopo_cal200", "loss"]] - a[["ceiling", "within", "lopo", "lopo_cal200", "loss"]]).round(3).to_string())"""),
]
build("step9_e1_vascular_merge.ipynb", cells)
