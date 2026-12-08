from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, addition 1: inverted forward model

**Forward model** (the additive ridge of the 4762 project, `sherlock_spatial/interim_report`): the standardized expression of a myeloid cell is an additive function of its neighbor-type fractions, x = b0 + sum_k b_k c_k, fitted by ridge on the training cells (all 347 genes, 11 neighbor types; the penalty is chosen on 1,000 held-out training cells; residual variance per gene sigma_g^2 from the training fit). **Inversion:** a Dirichlet prior on c with mean = the training mean composition and total concentration s from the method of moments on the training compositions (mean over types of m(1-m)/var - 1), a Gaussian likelihood x ~ N(b0 + B^T c, diag(sigma^2)), and the posterior of c given x for each held-out cell. Computed in softmax coordinates (c = softmax(z), z_11 = 0, the Jacobian turns the Dirichlet prior into prod c_k^alpha_k): the MAP by gradient descent and the **Laplace** approximation (Gaussian in z at the MAP with the exact Hessian), whose **posterior mean** is the average of softmax(z) over 400 draws. Scored on the held-out cells as fraction of the patient's block ceiling and Spearman, next to the DM head (R1 numbers: same folds and cells) and a **direct ridge** x to c (penalty chosen on 1,000 training cells), within patient (block holdout, five repeats) and leave one patient out (pooled-training scaling, five repeats). No label of a held-out cell enters its inversion; the prior and the forward model come from the training cells only."""),
("code", lib),
("code", """from sklearn.linear_model import Ridge
from torch.func import hessian, vmap
K = 11; rows = []
def fit_forward(Xz, C, fit, val):
    best = min((1.0, 10.0, 100.0, 1e3, 1e4, 1e5), key = lambda a: ((Ridge(alpha = a).fit(C[fit], Xz[fit]).predict(C[val]) - Xz[val]) ** 2).mean()); m = Ridge(alpha = best).fit(C, Xz); B = m.coef_.T.astype(np.float32); b0 = m.intercept_.astype(np.float32)           # B: K x G
    res = Xz - m.predict(C); s2 = np.clip(res.var(0), 1e-3, None).astype(np.float32); return B, b0, s2, best
def dirichlet_prior(C):
    mbar = C.mean(0); v = C.var(0); s = float(np.nanmean(mbar * (1 - mbar) / np.maximum(v, 1e-9)) - 1); s = max(s, 1.0); return (s * mbar).astype(np.float32), mbar.astype(np.float32), s
def invert(Xz, B, b0, s2, alpha, mbar, n_draw = 400, steps = 250, seed = 0):
    Xt = torch.tensor(Xz); Bt = torch.tensor(B); b0t = torch.tensor(b0); s2t = torch.tensor(s2); at = torch.tensor(alpha)
    def nlp(zf, x):                                        # negative log posterior in the free logits (the last logit is fixed at 0)
        c = torch.softmax(torch.cat([zf, torch.zeros(1)]), 0); r = x - b0t - c @ Bt; return 0.5 * (r ** 2 / s2t).sum() - (at * torch.log(c + 1e-12)).sum()
    z0 = torch.log(torch.tensor(mbar) + 1e-6); z0 = (z0 - z0[-1])[:-1]; Z = z0.repeat(len(Xt), 1).clone().requires_grad_(True); opt = torch.optim.Adam([Z], lr = 0.05)
    f = vmap(nlp)
    for it in range(steps): opt.zero_grad(); loss = f(Z, Xt).sum(); loss.backward(); opt.step()
    Zm = Z.detach(); H = vmap(hessian(nlp))(Zm, Xt); H = (H + H.transpose(1, 2)) / 2 + 1e-3 * torch.eye(K - 1); Cov = torch.linalg.inv(H); Cov = (Cov + Cov.transpose(1, 2)) / 2 + 1e-8 * torch.eye(K - 1)
    L, info = torch.linalg.cholesky_ex(Cov); bad = info > 0
    if bad.any(): L[bad] = torch.diag_embed(torch.sqrt(torch.clamp(torch.diagonal(Cov[bad], dim1 = 1, dim2 = 2), min = 1e-8)))                  # non-positive-definite Hessians (rare): diagonal approximation
    g = torch.Generator().manual_seed(seed); eps = torch.randn(n_draw, len(Xt), K - 1, generator = g); draws = Zm[None] + torch.einsum("nij,dnj->dni", L, eps)
    c_draw = torch.softmax(torch.cat([draws, torch.zeros(n_draw, len(Xt), 1)], 2), 2); c_map = torch.softmax(torch.cat([Zm, torch.zeros(len(Xt), 1)], 1), 1)
    return c_draw.mean(0).numpy(), c_map.numpy(), c_draw.std(0).mean(1).numpy()
def direct_ridge(Xtr, Ytr, Xte, val, fit):
    mu, sd = stats(Xtr); a = min((10.0, 100.0, 1e3, 1e4, 1e5), key = lambda a: ((Ridge(alpha = a).fit(zs(Xtr[fit], mu, sd), Ytr[fit]).predict(zs(Xtr[val], mu, sd)) - Ytr[val]) ** 2).sum()); return Ridge(alpha = a).fit(zs(Xtr, mu, sd), Ytr).predict(zs(Xte, mu, sd))
def run(Xtr, Ytr, Xte, Yte, ceil, setting, patient, rep, rng_seed):
    perm = np.random.default_rng(rng_seed).permutation(len(Xtr)); nv = min(1000, int(0.15 * len(Xtr))); val, fit = perm[:nv], perm[nv:]; mu, sd = stats(Xtr); Xz = zs(Xtr, mu, sd); Xtez = zs(Xte, mu, sd)
    B, b0, s2, pen = fit_forward(Xz, Ytr, fit, val); alpha, mbar, s = dirichlet_prior(Ytr); pm, mp, sdraw = invert(Xtez, B, b0, s2, alpha, mbar); yd = direct_ridge(Xtr, Ytr, Xte, val, fit)
    out = {"inversion, posterior mean (Laplace)": pm, "inversion, MAP": mp, "ridge x to c (direct)": yd, "training mean composition": np.tile(Ytr.mean(0), (len(Xte), 1))}
    fwd_r2 = float(1 - ((Xtez - (b0 + Yte @ B)) ** 2).sum() / ((Xtez - Xtez.mean(0)) ** 2).sum())                 # how much of the held-out expression the forward model explains from the TRUE composition
    for m, p in out.items(): rows.append(dict(setting = setting, patient = patient, repeat = rep, model = m, fraction = r2(Yte, p) / ceil, spearman = spearman_mean(p, Yte), prior_concentration = s, ridge_penalty = pen, forward_r2_heldout = fwd_r2, posterior_sd = float(sdraw.mean())))
    print(setting, patient, rep, {m[:12]: round(r["fraction"], 3) for m, r in zip(out, rows[-4:])}, "forward R2 %.3f, s %.1f, penalty %g" % (fwd_r2, s, pen), flush = True)
for p in PATS:                                             # within patient, block holdout
    U = P[p]
    for rep in range(5):
        te = np.where(U["hold"][:, rep])[0]; tr = np.where(~U["hold"][:, rep])[0]; run(U["X"][tr], U["comp"][tr], U["X"][te], U["comp"][te], U["ceil"], "within patient (block)", p, rep, 1000 + rep)
for unseen in PATS:                                        # leave one patient out
    others = [q for q in PATS if q != unseen]; Xo = np.vstack([P[q]["X"] for q in others]); Yo = np.vstack([P[q]["comp"] for q in others]); U = P[unseen]
    for rep in range(5):
        te = np.where(U["hold"][:, rep])[0]; run(Xo, Yo, U["X"][te], U["comp"][te], U["ceil"], "leave one patient out", unseen, rep, 1000 * rep + 7)
res = pd.DataFrame(rows); res.to_csv("results_inverted.csv", index = False)"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../step9/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); dm = pd.concat([b.xs("DM, within patient", level = 1).assign(setting = "within patient (block)"), b.xs("DM, leave-one-patient-out (pooled scaling)", level = 1).assign(setting = "leave one patient out")]).reset_index().rename(columns = {"unseen": "patient"}); dm["model"] = "DM head (R1)"
g = res.groupby(["setting", "patient", "model"])[["fraction", "spearman"]].mean().reset_index(); G = pd.concat([g, dm[["setting", "patient", "model", "fraction", "spearman"]]]); G.to_csv("results_inverted_table.csv", index = False)
ORD = ["DM head (R1)", "ridge x to c (direct)", "inversion, posterior mean (Laplace)", "inversion, MAP", "training mean composition"]
for st in ("within patient (block)", "leave one patient out"): print(st); print(G[G.setting == st].pivot_table(index = "model", columns = "patient", values = "fraction").reindex(ORD).round(3).to_string()); print()
print("Spearman:"); print(G.pivot_table(index = ["setting", "model"], columns = "patient", values = "spearman").round(3).to_string()); print()
print("forward model, held-out R2 of the expression from the TRUE composition (mean over folds):", res.groupby(["setting", "patient"]).forward_r2_heldout.mean().round(4).to_dict()); print("Dirichlet total concentration s (mean):", round(res.prior_concentration.mean(), 2), "| mean posterior sd of c per type: %.3f" % res.posterior_sd.mean())
print("sd over repeats of the posterior-mean fraction:", res[res.model.str.contains("posterior")].groupby(["setting", "patient"]).fraction.std().round(3).to_dict())
fig, axes = plt.subplots(1, 2, figsize = (11, 4)); cols = ["#08519c", "#6baed6", "#2a9d5c", "#9ecae1", "#999999"]
for ax, st in zip(axes, ("within patient (block)", "leave one patient out")):
    t = G[G.setting == st].pivot_table(index = "patient", columns = "model", values = "fraction")[ORD]; x = np.arange(len(t)); w = 0.16
    for i, (m, c) in enumerate(zip(ORD, cols)): ax.bar(x + (i - 2) * w, t[m], w, color = c, label = m)
    ax.axhline(0, color = "k", linewidth = 0.6); ax.set_xticks(x); ax.set_xticklabels(t.index); ax.set_title(st, fontsize = 10); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("fraction of the patient's block ceiling"); axes[0].legend(frameon = False, fontsize = 7, loc = "lower left"); plt.tight_layout(); plt.savefig("inverted_forward_model.png", dpi = 160); plt.show()"""),
]
build("inverted_forward_model.ipynb", cells)
