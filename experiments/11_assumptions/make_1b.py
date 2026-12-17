import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 1b. Are counts over about six neighbors overdispersed relative to a multinomial? (all four patients)

**Test A, within subtype.** Cells of one subtype share one composition p (pooled). Under a multinomial with each cell's own neighbor total N, the observed variance of the counts has a known expectation. Reported: the variance ratio (observed / expected, summed over subtypes and types), the Pearson dispersion (chi-square / degrees of freedom), and a p-value from 500 simulated multinomial datasets (the smallest possible is 0.002).
Neighboring myeloid cells share neighbors, so cells are not independent. **Test A2** repeats test A on a subset of cells whose neighbor sets do not overlap.
**Test B, around the model.** The same ratio with p taken from the DM head's held-out prediction for each cell (within patient, block holdout). This is the part left over after expression; it mixes real extra-multinomial spread and model error, and the DM concentration has to absorb both."""),
("code", open("common11.py").read()),
("code", """def within_subtype(C, N, sub, nsim = 500, seed = 0, min_cells = 30):
    rng = np.random.default_rng(seed); obs_v = exp_v = x2 = df = 0.0; sim = np.zeros(nsim); groups = [np.where(sub == s)[0] for s in np.unique(sub)]; used = 0
    for g in groups:
        if len(g) < min_cells: continue
        n = C[g].astype(np.float64); Ng = N[g].astype(np.int64); p = n.sum(0) / Ng.sum(); k = p > 0; p = p[k] / p[k].sum(); n = n[:, k]; used += len(g)
        mean_exp = Ng[:, None] * p; ev = (Ng[:, None] * p * (1 - p)).sum() + ((Ng - Ng.mean()) ** 2).sum() * (p ** 2).sum()
        obs_v += ((n - n.mean(0)) ** 2).sum(); exp_v += ev; x2 += (((n - mean_exp) ** 2) / mean_exp).sum(); df += (len(g) - 1) * (len(p) - 1)
        for b in range(nsim):
            s = rng.multinomial(Ng, p); sim[b] += ((s - s.mean(0)) ** 2).sum()
    return dict(cells = used, variance_ratio = obs_v / exp_v, pearson_dispersion = x2 / df, p_value = (1 + (sim >= obs_v).sum()) / (1 + nsim), simulated_ratio_max = sim.max() / exp_v)
def independent_cells(p, seed = 0):
    obs = pd.read_csv(ROOT + p + "/step10/all_obs.csv"); Ed = np.load(ROOT + p + "/step10/all_edges.npy"); n = len(obs); A = sp.coo_matrix((np.ones(len(Ed)), (Ed[:, 0], Ed[:, 1])), shape = (n, n)).tocsr(); A = (A + A.T).tocsr()
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; used = np.zeros(n, bool); keep = []
    for i in np.random.default_rng(seed).permutation(len(mrow)):
        c = mrow[i]; nb = A.indices[A.indptr[c]:A.indptr[c + 1]]
        if len(nb) and not used[nb].any() and not used[c]: keep.append(i); used[nb] = True; used[c] = True
    return np.array(sorted(keep))
rows = []
for p in PATS:
    U = load(p); a = within_subtype(U["C"], U["N"], U["sub"]); ind = independent_cells(p); a2 = within_subtype(U["C"][ind], U["N"][ind], U["sub"][ind], min_cells = 10)
    obs_s = exp_s = 0.0; sims = np.zeros(500); rng = np.random.default_rng(1)
    for rep in range(5):
        te, pred, r, s = fit_within(U, U["X"], rep); n = U["C"][te].astype(np.float64); N = U["N"][te].astype(np.int64); pr = pred.astype(np.float64); pr = pr / pr.sum(1, keepdims = True); v = (N[:, None] * pr * (1 - pr)).sum()
        obs_s += ((n - N[:, None] * pr) ** 2).sum(); exp_s += v
        for b in range(100): sims[rep * 100 + b] = ((rng.multinomial(N, pr) - N[:, None] * pr) ** 2).sum() / v
    mB = obs_s / exp_s
    rows += [dict(patient = p, test = "A within subtype", **a), dict(patient = p, test = "A2 within subtype, non-overlapping neighborhoods", **a2),
             dict(patient = p, test = "B around the DM prediction (held out)", cells = int(U["hold"].sum() / 5), variance_ratio = mB, pearson_dispersion = np.nan, p_value = (1 + (sims >= mB).sum()) / 501, simulated_ratio_max = sims.max())]
    print(p, "done", flush = True)
T = pd.DataFrame(rows); T.to_csv("results_1b.csv", index = False); print(T.round(3).to_string(index = False))"""),
]
build("step11_1b_dispersion.ipynb", cells)
