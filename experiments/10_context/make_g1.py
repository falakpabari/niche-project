from nbtools import build
lib = open("lopo_lib.py").read(); g1 = open("g1_lib.py").read()
cells = [
("md", """# STEP 10, G1: coupling plus transductive graph convolution

**What is tested.** Pseudo-labelling by coupling (this is the method, stated plainly): (a) align Xenium and the target population in a shared space; (b) couple each target cell to training Xenium cells with entropic optimal transport and give it the soft composition of the cells it is coupled to; (c) train a two-layer graph convolution network (GCN) on the target population's own expression kNN graph (k = 15) to predict those inherited compositions, with the Dirichlet-multinomial loss at pseudo-counts, transductively on the target population only; (d) score both the coupling (pseudo-label quality) and the GCN (final quality) against the measured Delaunay-50 composition of the target cells, as fraction of the patient's own block ceiling (`ceiling.json`) and Spearman, mean of five repeats. The measured composition of the target is never used to fit anything.

**Shared space.** Harmony on 50 principal components of the 347 standardized genes (the STEP6 MMD features were to be run as a second arm only if this arm beats the DM head on some LOPO patient). In STEP9 (D5) Harmony followed by the DM head lowered LOPO accuracy by 11 to 22 points in every patient, so alignment is not free; here it is used only to define distances for the coupling and the graph. **Coupling.** Entropic OT with no structure term (alpha = 0), cost = squared distance in the shared space divided by its mean, target processed in chunks of 2,000 cells against a random subsample of 8,000 reference cells; balanced (entropy 0.1) and unbalanced (entropy 0.03, KL marginal penalty 1.0). **GCN.** 347 standardized genes in, 128 hidden units, 400 epochs, learning rate 0.003, weight decay 1e-4, dropout 0.1. These settings were chosen on an inner split of SNU21's fold-0 training blocks (`g1_dev.py`, `g1_dev_coupling.csv`, `g1_dev_gcn.csv`): the scored test cells were not used to choose them.

**Settings of the two settings.** *Within patient:* reference = the patient's training-block myeloid cells with their measured compositions; target = the held-out-block myeloid cells with positions stripped (batches for Harmony: reference vs target). *LOPO:* reference = the three training patients; target = the whole myeloid population of the unseen patient (Harmony batches = the four patients, one global run as in D5), scored on that fold's held-out blocks. Inputs are standardized with the training cells' statistics (pooled training patients for LOPO)."""),
("code", lib),
("code", g1),
("code", """import os, pickle
CACHE = "g1_cache/"; os.makedirs(CACHE, exist_ok = True)
def cached(name, fn):
    f = CACHE + name + ".pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    out = fn(); pickle.dump(out, open(f, "wb")); return out
SET = {"balanced": dict(eps = 0.1, reg_m = None), "unbalanced": dict(eps = 0.03, reg_m = 1.0)}
def score(pred, y, ceil): return dict(fraction = r2(y, pred) / ceil, spearman = spearman_mean(pred, y))
def run_target(Xr, Xt, comp_r, tot_r, Zr, Zt, y, ceil, seed):
    out = {}
    for mode, kw in SET.items():
        t0 = time.time(); comp, tot = couple(Zr, Zt, comp_r, tot_r, mode = mode, eps = kw["eps"], reg_m = kw["reg_m"] or 1.0, seed = seed); t_c = time.time() - t0
        A = knn_adjacency(Zt, 15); t0 = time.time(); pred = train_gcn(Xt, A, comp, tot, epochs = 400, lr = 3e-3, seed = seed); t_g = time.time() - t0
        out[mode] = dict(coupling = score(comp, y, ceil), gcn = score(pred, y, ceil), seconds_coupling = t_c, seconds_gcn = t_g)
    return out
rows = []
# ---------------- within patient
for p in PATS:
    U = P[p]
    for rep in range(5):
        def job(p = p, rep = rep, U = U):
            te = np.where(U["hold"][:, rep])[0]; tr = np.where(~U["hold"][:, rep])[0]; mu, sd = stats(U["X"][tr]); Xr, Xt = zs(U["X"][tr], mu, sd), zs(U["X"][te], mu, sd)
            Zr, Zt = shared_space(Xr, Xt, np.array(["ref"] * len(tr)), np.array(["tgt"] * len(te)), seed = rep)
            return run_target(Xr, Xt, U["comp"][tr], U["total"][tr], Zr, Zt, U["comp"][te], U["ceil"], rep)
        r = cached("within_%s_%d" % (p, rep), job)
        for mode, d in r.items():
            for stage in ("coupling", "gcn"): rows.append(dict(setting = "within", patient = p, repeat = rep, ot = mode, stage = stage, **d[stage]))
        print("within", p, rep, {m: (round(d["coupling"]["fraction"], 3), round(d["gcn"]["fraction"], 3)) for m, d in r.items()}, flush = True)
# ---------------- leave one patient out (one global Harmony over the four patients)
allX = {q: P[q]["X"] for q in PATS}
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]
    for rep in range(5):
        def job(unseen = unseen, others = others, U = U, rep = rep):
            Xo = np.vstack([P[q]["X"] for q in others]); mu, sd = stats(Xo); Xr = zs(Xo, mu, sd); Xt = zs(U["X"], mu, sd); b_r = np.concatenate([[q] * len(P[q]["X"]) for q in others])
            Zr, Zt = shared_space(Xr, Xt, b_r, np.array([unseen] * len(Xt)), seed = rep)
            comp_r = np.vstack([P[q]["comp"] for q in others]); tot_r = np.concatenate([P[q]["total"] for q in others]); test = np.where(U["hold"][:, rep])[0]
            res = {}
            for mode, kw in SET.items():
                t0 = time.time(); comp, tot = couple(Zr, Zt, comp_r, tot_r, mode = mode, eps = kw["eps"], reg_m = kw["reg_m"] or 1.0, seed = rep); t_c = time.time() - t0
                A = knn_adjacency(Zt, 15); t0 = time.time(); pred = train_gcn(Xt, A, comp, tot, epochs = 400, lr = 3e-3, seed = rep); t_g = time.time() - t0
                res[mode] = dict(coupling = score(comp[test], U["comp"][test], U["ceil"]), gcn = score(pred[test], U["comp"][test], U["ceil"]), seconds_coupling = t_c, seconds_gcn = t_g)
            return res
        r = cached("lopo_%s_%d" % (unseen, rep), job)
        for mode, d in r.items():
            for stage in ("coupling", "gcn"): rows.append(dict(setting = "lopo", patient = unseen, repeat = rep, ot = mode, stage = stage, **d[stage]))
        print("lopo", unseen, rep, {m: (round(d["coupling"]["fraction"], 3), round(d["gcn"]["fraction"], 3)) for m, d in r.items()}, flush = True)
res = pd.DataFrame(rows); res.to_csv("results_g1.csv", index = False)"""),
("code", """pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
base = pd.DataFrame({"DM within": b.xs("DM, within patient", level=1).fraction, "DM LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "DM LOPO Spearman": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman})
g = res.groupby(["setting", "ot", "stage", "patient"])[["fraction", "spearman"]].mean().reset_index(); g.to_csv("results_g1_table.csv", index = False)
for setting in ["within", "lopo"]:
    t = g[g.setting == setting].pivot_table(index = "patient", columns = ["ot", "stage"], values = "fraction"); t["DM head"] = base["DM within" if setting == "within" else "DM LOPO"]
    print(setting, "(fraction of ceiling)"); print(t.round(3).to_string()); print()
sd = res.groupby(["setting", "ot", "stage", "patient"]).fraction.std().unstack("patient"); print("sd over repeats:"); print(sd.round(3).to_string())"""),
]
build("g1_coupling_gcn.ipynb", cells)
