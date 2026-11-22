from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 9 C2: relative-niche target

**Target.** Each patient's composition is z-scored per type against that patient's own myeloid-neighborhood mean and s.d. A 347-256-128-11 MLP with MSE is trained on the pooled standardized targets of three patients (1,000 pooled cells held out for early stopping), LOPO, five repeats (same cells and seeds as R1).

**Unseen patient, two ways to read the output.** (a) *own-stats*: the unseen patient's true composition is z-scored with its **own** mean and s.d. from its non-test blocks. This uses the unseen patient's neighbor labels, so it is **not honest as a deployable result**; it shows what is possible if the patient's per-type mean and scale were known. (b) *pooled-stats* (the honest version): the predicted z is mapped back with the pooled mean and s.d. of the three training patients, and scored against the unseen patient's composition z-scored with the same pooled mean and s.d. Spearman is the same in both (it is invariant to per-type affine maps).

**Ceiling.** Split-half noise ceiling on the same standardized target: the neighbors of each test cell are split at random into two halves (as in `09_noise_ceiling.py`), each half's composition is z-scored with the same mean and s.d., the correlation of the centered, flattened halves is taken (mean of 10 splits) and Spearman-Brown corrected, per fold on the held-out block cells. Fraction = R2 in the standardized space divided by that ceiling. For reference the raw fraction of the pooled-stats back-transform against the raw ceiling of R1 is also given, and a within-patient MLP on its own standardized target.

**What is lost.** The absolute composition: the model is trained to predict how a cell differs from its own patient's average neighborhood, in units of that patient's spread. The patient's average composition (its prior) and its scale are not learned and, in the honest version, are replaced by the training patients' average. **What is kept:** the ordering of cells along each type within a patient (Spearman), i.e. which cells sit in more or less of a given neighbor type than that patient's typical cell."""),
("code", lib),
("code", """def sd_of(Y):
    s = Y.std(0); return np.where(s > 1e-6, s, 1.0)

def ceiling_z(counts, mu, sd, rng, nperm=10):
    # split-half ceiling on the standardized target (R2 scale, Spearman-Brown), neighbors of each cell split at random in two equal halves
    m = counts.sum(1).astype(int); ok = np.where(m >= 2)[0]; rs = []
    for _ in range(nperm):
        A = np.zeros((len(ok), 11)); Bm = np.zeros_like(A)
        for k, i in enumerate(ok):
            h = m[i] // 2; a = rng.multivariate_hypergeometric(counts[i].astype(int), h); b = rng.multivariate_hypergeometric(counts[i].astype(int) - a, h); A[k] = a / h; Bm[k] = b / h
        A = (A - mu) / sd; Bm = (Bm - mu) / sd; rs.append(np.corrcoef((A - A.mean(0)).ravel(), (Bm - Bm.mean(0)).ravel())[0, 1])
    r = float(np.mean(rs)); return 2 * r / (1 + r)

rows = []
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]
    Xo = np.vstack([P[q]["X"] for q in others]); Yz = np.vstack([(P[q]["comp"] - P[q]["comp"].mean(0)) / sd_of(P[q]["comp"]) for q in others]).astype(np.float32)
    Co = np.vstack([P[q]["comp"] for q in others]); mu_p, sd_p = Co.mean(0), sd_of(Co)
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; train_u = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]; rng_c = np.random.default_rng(77 + rep)
        rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
        mu, sd = stats(Xo[fit]); Zo = torch.tensor(zs(Xo, mu, sd)); net = train_mlp_mse(Zo, torch.tensor(Yz), fit, val, rep)
        with torch.no_grad(): zh = net(torch.tensor(zs(U["X"][test], mu, sd))).numpy()
        mu_u, sd_u = U["comp"][train_u].mean(0), sd_of(U["comp"][train_u]); cnt = U["counts"][test]
        # own-stats
        zt = (y - mu_u) / sd_u; c_own = ceiling_z(cnt, mu_u, sd_u, rng_c); f_own = r2(zt, zh) / c_own
        # pooled-stats (honest)
        zt_p = (y - mu_p) / sd_p; c_p = ceiling_z(cnt, mu_p, sd_p, rng_c); f_p = r2(zt_p, zh) / c_p
        yhat = mu_p + sd_p * zh; f_raw = r2(y, yhat) / U["ceil"]; sp = spearman_mean(zh, y)
        # within-patient MLP on its own standardized target
        o = np.random.default_rng(1000 + rep).permutation(train_u); wval, wfit = o[:1000], o[1000:]; mu_w, sd_w = stats(U["X"][train_u]); Yw = torch.tensor(((U["comp"] - mu_u) / sd_u).astype(np.float32))
        netw = train_mlp_mse(torch.tensor(zs(U["X"], mu_w, sd_w)), Yw, wfit, wval, rep)
        with torch.no_grad(): zw = netw(torch.tensor(zs(U["X"][test], mu_w, sd_w))).numpy()
        rows.append(dict(unseen=unseen, repeat=rep, frac_own_stats=f_own, frac_pooled_stats=f_p, frac_raw_backtransform=f_raw, spearman=sp, ceiling_z_own=c_own, ceiling_z_pooled=c_p, ceiling_raw=U["ceil"], within_frac_z=r2(zt, zw) / c_own, within_spearman=spearman_mean(zw, y)))
        print(unseen, rep, "own %.3f | pooled %.3f | raw back-transform %.3f | Spearman %.3f | ceilings z own %.2f pooled %.2f raw %.2f | within z %.3f | %.0fs" % (f_own, f_p, f_raw, sp, c_own, c_p, U["ceil"], rows[-1]["within_frac_z"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_c2_relative.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
r1 = pd.read_csv("results_r1_lopo.csv"); g1 = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
m = res.groupby("unseen").mean(numeric_only=True); s = res.groupby("unseen")[["frac_own_stats", "frac_pooled_stats", "frac_raw_backtransform"]].std()
T = pd.DataFrame({"R1 LOPO DM raw fraction": g1.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "R1 within DM raw fraction": g1.xs("DM, within patient", level=1).fraction,
                  "C2 own-stats (not honest)": m.frac_own_stats, "C2 pooled-stats (honest)": m.frac_pooled_stats, "C2 raw back-transform": m.frac_raw_backtransform, "C2 within-patient MLP (z)": m.within_frac_z,
                  "R1 LOPO Spearman": g1.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman, "C2 Spearman": m.spearman, "R1 within Spearman": g1.xs("DM, within patient", level=1).spearman, "C2 within Spearman": m.within_spearman})
T.to_csv("results_c2_table.csv"); print(T.round(3).T.to_string()); print("\\nsd over repeats:"); print(s.round(3).to_string()); print("\\nceilings (z own, z pooled, raw):"); print(m[["ceiling_z_own", "ceiling_z_pooled", "ceiling_raw"]].round(3).to_string())"""),
]
build("step9_c2_relative_niche.ipynb", cells)
