from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, Tangram baseline on SNU21

**What Tangram does and how it is used here.** Tangram (Biancalani et al., Nature Methods 2021) maps single cells onto spatial measurements of the same tissue by optimization: a soft mapping matrix M (rows = query cells, columns = spatial units, each row a softmax) is learned so that the mapped expression M^T S matches the spatial expression G, with a gene-wise cosine-similarity loss across spatial units, a cell-wise (spot-wise) cosine term and a KL density term toward uniform density (the `cells` mode defaults: learning rate 0.1). Here the Xenium cells themselves are the spatial units (cell resolution, each unit holds one cell), the query cells are the cells to be annotated, and **each query cell inherits the composition of the Xenium cells it maps to**, M-weighted: composition_q = sum_r M_qr composition_r. This is the same pseudo-labelling idea as G1 (coupling), with Tangram's objective in place of optimal transport, and it uses no spatial position of the query cells.

**Implementation.** `tangram-sc` is not installed in this environment; the objective is re-implemented in PyTorch following the paper (gene-wise cosine, cell-wise cosine, uniform-density KL, Adam, learning rate 0.1, 300 steps on a 3,000-cell query against 8,000 reference cells, which keeps M at 24 million entries). This is a re-implementation of the objective, not the package, and the number of steps and subsample are my choice; the result should be read as a Tangram-style baseline.

**Tests (SNU21, the rung-2 block-holdout folds, five folds).** (a) *Held-out Xenium as the query*: the query is 3,000 random cells of the held-out blocks with their positions never used; the reference is 8,000 random cells of the other blocks; score = R2 of the inherited composition against the measured one, as a fraction of the block ceiling, compared on **the same 3,000 cells** with the subtype-mean floor and the DM head (stored predictions of STEP9 rung 2b, n = all). (b) *The 1,287 SNU21 scRNA cells as the query*: mapped to the same reference in each fold, predictions averaged over the five folds, scored by the STEP6/R3 distance (within matched subtypes and over all cells, in sd units of the measured Xenium composition of all myeloid cells; lower is better), next to R3 and R4b/R4c for SNU21 (`experiments/09_transfer_lopo/results_r4c_scrna_labelshift.csv`)."""),
("code", lib),
("code", """import json, scipy.sparse as sp
from scipy.stats import wasserstein_distance
torch.set_num_threads(6); U = P["SNU21"]; ceil_ = U["ceil"]; comp = U["comp"]; Xall = U["X"]; sub = U["sub"]; Xs = np.load(ROOT + "SNU21/scrna_expr.npy"); sm = pd.read_csv(ROOT + "SNU21/scrna_meta.csv"); sub_s = np.array([norm(s) for s in sm.subtype])
NQ, NR, STEPS = 3000, 8000, 300
def tangram_map(Sq, G, seed, steps = STEPS, lr = 0.1, lam_g1 = 1.0, lam_g2 = 1.0, lam_d = 1.0):
    torch.manual_seed(seed); S = torch.tensor(Sq); Gt = torch.tensor(G); W = torch.randn(len(S), len(Gt), requires_grad = True); opt = torch.optim.Adam([W], lr = lr); d = torch.full((len(Gt),), 1.0 / len(Gt))
    for it in range(steps):
        M = torch.softmax(W, dim = 1); Gp = M.T @ S
        g1 = F.cosine_similarity(Gp, Gt, dim = 0).mean(); g2 = F.cosine_similarity(Gp, Gt, dim = 1).mean(); m = M.mean(0); kl = (m * (torch.log(m + 1e-12) - torch.log(d))).sum()
        loss = -lam_g1 * g1 - lam_g2 * g2 + lam_d * kl; opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return torch.softmax(W, dim = 1).numpy(), float(g1), float(g2)
def agree(pred, ref, sub_p, sub_r):
    sd = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd[j] > 1e-6]; all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in dims])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]; w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in dims] for t in ts]); return float(all_cells), float((w[:, None] * per).sum(0).mean())
d_ = pd.read_csv("../09_transfer_lopo/results_r2b_dm.csv"); rows = []; sc_preds = []
for fold in range(5):
    t0 = time.time(); test = np.where(U["hold"][:, fold])[0]; train = np.where(~U["hold"][:, fold])[0]; rng = np.random.default_rng(100 + fold); q = rng.choice(len(test), NQ, replace = False); qi = test[q]; ref = rng.choice(train, NR, replace = False)
    M, g1, g2 = tangram_map(Xall[qi], Xall[ref], fold); pred = M @ comp[ref]; y = comp[qi]
    cache = np.load("../09_transfer_lopo/cache_dm_block_all_%d.npz" % fold); assert (cache["test"] == test).all(); dm_pred = cache["dm_pred"][q]
    sub_mean = {s: comp[train][sub[train] == s].mean(0) for s in set(sub[train])}; floor = np.array([sub_mean.get(s, comp[train].mean(0)) for s in sub[qi]])
    rows.append(dict(fold = fold, tangram_fraction = r2(y, pred) / ceil_, tangram_spearman = spearman_mean(pred, y), dm_fraction = r2(y, dm_pred) / ceil_, dm_spearman = spearman_mean(dm_pred, y), floor_fraction = r2(y, floor) / ceil_, tangram_gene_cos = g1, tangram_cell_cos = g2, mean_max_weight = float(M.max(1).mean())))
    Ms, _, _ = tangram_map(Xs, Xall[ref], fold); sc_preds.append(Ms @ comp[ref]); print("fold", fold, {k: round(v, 3) for k, v in rows[-1].items() if k != "fold"}, "%.0fs" % (time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_tangram_heldout.csv", index = False); pr = np.mean(sc_preds, 0); a_, w_ = agree(pr, comp, sub_s, sub); pd.DataFrame([dict(model = "Tangram-style mapping (5-fold mean)", w1_all_cells = a_, w1_within_matched_subtypes = w_)]).to_csv("results_tangram_scrna.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
print("held-out Xenium as the query, 3,000 cells per fold, fraction of the SNU21 block ceiling (mean over five folds, sd):"); print(res[["tangram_fraction", "dm_fraction", "floor_fraction", "tangram_spearman", "dm_spearman"]].agg(["mean", "std"]).round(3).to_string()); print()
print("per fold:"); print(res.round(3).to_string()); print()
sc = pd.read_csv("results_tangram_scrna.csv"); base = pd.read_csv("../09_transfer_lopo/results_r4c_scrna_labelshift.csv"); b = base[base.patient == "SNU21"][["model", "w1_all_cells", "w1_within_matched_subtypes"]]
print("scRNA as the query, distance to the measured Xenium composition (sd units, lower is better), SNU21:"); print(pd.concat([b, sc]).round(3).to_string(index = False))"""),
]
build("tangram_baseline.ipynb", cells)
