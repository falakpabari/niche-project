from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, H2: multicellular-program context from expression only

**Idea.** The district composition of an unseen tumor is not recoverable cell by cell from expression (G0c, H3). Could it be recovered through **programs shared across cell types**, learned from all cells of the unseen patient (not only the myeloid ones) without labels or positions? A cNMF-style factorization is used: non-negative matrix factorization (k = 10, `sklearn` NMF, coordinate descent, nndsvda start) of all cells (every cell type) of a patient, on the 347 genes, log1p counts per 10,000 scaled by the training patients' gene standard deviations (no centering, so it stays non-negative); each cell's usages are normalized to sum to 1 over the 10 programs.

**Alignment across patients.** The unseen patient's own factorization is the specified method (expression only, unseen patient only, transductive). Because factor numbers are arbitrary, its 10 programs are matched to a **reference set** of 10 programs fitted on 60,000 cells sampled from the three training patients (Hungarian assignment on the cosine similarity of the gene weights), and the **top 5 reference programs by the variance of their usage over the training cells** are kept. Training patients are treated the same way (each with its own factorization matched to the same reference), so the DM head sees inputs of the same kind in training and test. A control projects every patient directly onto the reference programs (`NMF.transform` with fixed programs), with no factorization of the unseen patient.

**Outputs.** (i) Spearman between each of the 5 program usages of the unseen patient's myeloid cells and the true ring compositions (annulus 100 um, minus 1-hop and 2-hop neighbors; ring 100-200 um; 11 types each): the largest absolute value per program, and the median over all 5 x 22 pairs, with the same pairs for G0c's predicted rings for reference; (ii) the DM head with the 5 usages as extra inputs, LOPO, same folds, seeds, scaling and scoring as R1 and G0b, five repeats."""),
("code", lib),
("code", """import json, scipy.sparse as sp, os, warnings
from sklearn.decomposition import NMF
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
warnings.filterwarnings("ignore"); os.makedirs("h2_cache", exist_ok = True)
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
K = 10; NF = 5; NFIT = 60000
ALL = {}; CT = {p: dict(np.load("g0c_cache/ctx_%s.npz" % p)) for p in PATS}
for p in PATS:
    obs = pd.read_csv(D10(p) + "all_obs.csv"); C = sp.load_npz(D10(p) + "all_counts.npz").tocsr().astype(np.float32); tot = np.load(D10(p) + "all_total.npy"); L = np.log1p(C.multiply(1e4 / np.maximum(tot, 1)[:, None]).tocsr().toarray()).astype(np.float32)
    mrow = np.where(obs.is_myeloid.values == 1)[0]; mrow = mrow[np.argsort(obs.myeloid_row.values[mrow])]; ALL[p] = dict(L = L, mrow = mrow); print(p, "all cells %d, myeloid %d" % (len(L), len(mrow)), flush = True)
def frac(c): s = c.sum(1, keepdims = True); return np.where(s > 0, c / np.maximum(s, 1), 0).astype(np.float32)
def fit_nmf(Ls, seed):
    rng = np.random.default_rng(seed); X = np.vstack(Ls); X = X[rng.choice(len(X), min(NFIT, len(X)), replace = False)]; m = NMF(K, init = "nndsvda", solver = "cd", max_iter = 150, random_state = seed, tol = 1e-3); m.fit(X); return m
def usage(m, L): W = m.transform(L); return W / np.maximum(W.sum(1, keepdims = True), 1e-9)
def cos_match(Href, Hown):
    a = Href / np.linalg.norm(Href, axis = 1, keepdims = True); b = Hown / np.linalg.norm(Hown, axis = 1, keepdims = True); S = a @ b.T; r, c = linear_sum_assignment(-S); return c, S[r, c]
sd_all = {u: np.vstack([ALL[q]["L"][::20] for q in PATS if q != u]).std(0) + 1e-3 for u in PATS}
OWN = {}
rows_ctx = {}; sp_rows = []; match_rows = []
for u in PATS:
    others = [q for q in PATS if q != u]; sd = sd_all[u]; ref = fit_nmf([ALL[q]["L"] / sd for q in others], 0); Href = ref.components_
    U_ref = {q: usage(ref, ALL[q]["L"][ALL[q]["mrow"]] / sd) for q in PATS}; top = np.argsort(-np.vstack([U_ref[q] for q in others]).var(0))[:NF]
    own_u = {}
    for q in PATS:
        key = (q, u)
        mq = fit_nmf([ALL[q]["L"] / sd], 1); perm, sim = cos_match(Href, mq.components_); Uq = usage(mq, ALL[q]["L"][ALL[q]["mrow"]] / sd)[:, perm]; own_u[q] = Uq; match_rows.append(dict(unseen = u, patient = q, mean_cosine_matched_top5 = float(sim[top].mean()), mean_cosine_matched_all = float(sim.mean())))
        print("unseen", u, "own factorization of", q, "mean cosine to the reference programs (top 5): %.2f" % sim[top].mean(), flush = True)
    rows_ctx[u] = dict(own = {q: own_u[q][:, top].astype(np.float32) for q in PATS}, proj = {q: U_ref[q][:, top].astype(np.float32) for q in PATS})
    for name in ("own", "proj"):
        Fm = rows_ctx[u][name][u]; test = np.arange(len(Fm))
        for ring in ("ann", "ring"):
            Y = frac(CT[u][ring]); ok = CT[u][ring].sum(1) > 0
            for f in range(NF):
                for j, t in enumerate(TYPES):
                    if Y[ok, j].std() > 1e-9: sp_rows.append(dict(unseen = u, method = name, ring = ring, factor = f, type = t, spearman = float(spearmanr(Fm[ok, f], Y[ok, j]).correlation)))
SP = pd.DataFrame(sp_rows); SP.to_csv("results_h2_spearman.csv", index = False); pd.DataFrame(match_rows).to_csv("results_h2_matching.csv", index = False)
VARS = {"own factorization of the unseen patient (as specified)": "own", "projection onto the training reference programs (control)": "proj"}; rows = []
for vname, name in VARS.items():
    for unseen in PATS:
        others = [q for q in PATS if q != unseen]; U = P[unseen]; Fu = np.hstack([U["X"], rows_ctx[unseen][name][unseen]]).astype(np.float32); Fo = np.vstack([np.hstack([P[q]["X"], rows_ctx[unseen][name][q]]) for q in others]).astype(np.float32); D_IN = Fu.shape[1]
        Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others])
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
            mu, sd_ = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd_)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd_)); r_l = evaluate(net, zs(Fu[test], mu, sd_), y, U["ceil"], vu)
            rows.append(dict(variant = vname, unseen = unseen, repeat = rep, lopo = r_l["fraction"], sp_lopo = r_l["spearman"])); print(vname[:20], unseen, rep, "LOPO %.3f | %.0fs" % (r_l["fraction"], time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_h2.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen")
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "G0b oracle rings": g0b.lopo}).join(res.groupby(["unseen", "variant"]).lopo.mean().unstack("variant")); T.to_csv("results_h2_table.csv"); print("LOPO fraction of the unseen patient's ceiling:"); print(T.round(3).to_string()); print()
print("Spearman LOPO:"); print(res.groupby(["unseen", "variant"]).sp_lopo.mean().unstack("variant").round(3).to_string()); print(); print("sd over repeats:"); print(res.groupby(["unseen", "variant"]).lopo.std().unstack("variant").round(3).to_string()); print()
S = SP.assign(a = SP.spearman.abs()); print("Spearman of the 5 program usages with the true ring compositions: largest |rho| over the 5 programs and 22 pairs, and the median |rho| over all 110 pairs"); print(S.groupby(["method", "unseen"]).a.agg(["max", "median"]).round(3).to_string()); print()
best = S.loc[S.groupby(["method", "unseen", "factor"]).a.idxmax()].set_index(["method", "unseen", "factor"])[["ring", "type", "spearman"]]; print("strongest pair per program (own factorization):"); print(best.loc["own"].round(3).to_string()); print()
print("matching of the own factorizations to the reference programs (mean cosine of the matched top 5):"); print(pd.DataFrame(match_rows).pivot(index = "unseen", columns = "patient", values = "mean_cosine_matched_top5").round(2).to_string())"""),
]
build("h2_multicellular_programs.ipynb", cells)
