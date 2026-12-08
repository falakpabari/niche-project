"""ENVI baseline on the external datasets, SPATIAL-ONLY (run with python envi_baseline.py <brain|nsclc> [repeats ...]).
No public dissociated set is used: the dissociated input that ENVI requires is a random 20,000-cell subset of the training spatial cells with their positions removed. Spatial cells per fit: the training sections' cells (all types), all training focal cells kept, subsampled to at most ENVI_MAXN (default 100,000; the NSCLC leave-one-patient-out fits ran out of memory at 100,000 on a 17 GB laptop and were run with 70,000, as the within-slide fits used about 70,000).
Head: ridge (RidgeCV, 5-fold) on the ENVI spatial-encoder latent, trained on the paired training focal cells with their measured composition; scored on the held-out focal cells. ENVI_STEPS training steps (default 2000, the SNU21 run used 10,000 at about 25 min per fold)."""
import sys, os, time, pickle, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import scenvi
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr
dset = sys.argv[1]; reps = [int(x) for x in sys.argv[2:]] or [0, 1]; STEPS = int(os.environ.get("ENVI_STEPS", 2000)); MAXN = int(os.environ.get("ENVI_MAXN", 100000)); HERE = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(HERE, dset, "sections.pkl"), "rb")); S, raw, genes = d["S"], d["raw"], d["genes"]; names = d["names"]; groups = {g: [s["name"] for s in ss] for g, ss in d["groups"].items()}
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
def spm(p, y): return float(np.nanmean([spearmanr(p[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))
def tile_ids_ref(xy, ref, G = 5): return np.clip(np.minimum(((xy[:, 0] - ref[:, 0].min()) / np.ptp(ref[:, 0]) * G).astype(int), G - 1), 0, G - 1) * G + np.clip(np.minimum(((xy[:, 1] - ref[:, 1].min()) / np.ptp(ref[:, 1]) * G).astype(int), G - 1), 0, G - 1)
def held_tile_set(xy_focal, rep, G = 5, frac = 0.2, seed = 0):
    t_ = tile_ids_ref(xy_focal, xy_focal, G); rng = np.random.default_rng(seed + rep); held = np.zeros(len(xy_focal), bool); tiles = set()
    for t in rng.permutation(G ** 2):
        if (t_ == t).sum() == 0: continue
        held |= t_ == t; tiles.add(int(t))
        if held.mean() >= frac: break
    return tiles
def fit_envi(parts, rep):
    """parts: list of (counts csr, xy, is_train_focal bool) per training section; returns envi, positions of the training focal cells in the spatial AnnData order, seconds"""
    rng = np.random.default_rng(rep); Xs, xys, foc = [], [], []
    for i, (cnt, xy, f) in enumerate(parts): Xs.append(cnt); xys.append(xy + np.array([i * 1e7, 0.0])); foc.append(f)               # separate the slides in coordinate space
    X = sp.vstack(Xs).tocsr(); xy = np.vstack(xys); f = np.concatenate(foc); idx = np.where(f)[0]; rest = np.where(~f)[0]
    keep = np.sort(np.concatenate([idx, rng.choice(rest, min(len(rest), max(MAXN - len(idx), 0)), replace = False)])); pos = np.searchsorted(keep, idx)
    spat = ad.AnnData(np.asarray(X[keep].todense(), dtype = np.float32)); spat.var_names = genes; spat.obsm["spatial"] = xy[keep]; spat.obs["batch"] = "spatial"
    sc_i = rng.choice(len(keep), min(20000, len(keep)), replace = False); sc = ad.AnnData(np.asarray(X[keep][sc_i].todense(), dtype = np.float32)); sc.var_names = genes; sc.obs["batch"] = "dissociated_proxy"
    t0 = time.time(); envi = scenvi.ENVI(spatial_data = spat, sc_data = sc); envi.train(training_steps = STEPS); envi.latent_rep(); return envi, pos, time.time() - t0, len(keep)
def ridge_eval(envi, pos, Ytr, Xte_counts, Yte, ceil):
    lat_tr = np.asarray(envi.spatial_data.obsm["envi_latent"])[pos]; lat_te = np.asarray(envi.encode(np.asarray(Xte_counts.todense(), dtype = np.float32), mode = "spatial")); rg = RidgeCV(alphas = np.logspace(-1, 4, 11), cv = 5, scoring = "neg_mean_squared_error").fit(lat_tr, Ytr); p = np.clip(rg.predict(lat_te), 0, 1); return dict(r2 = r2(Yte, p), fraction = r2(Yte, p) / ceil, spearman = spm(p, Yte), ridge_alpha = float(rg.alpha_))
out = os.path.join(HERE, dset, "results_envi_%s.csv" % dset); rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []; done_within = {(r["sample"], r["repeat"]) for r in rows if r["setting"] == "within sample"}; done_loso = {(r["group"], r["repeat"]) for r in rows if r["setting"] == "LOSO"}     # resume: skip fits already in the CSV
for rep in reps:
    # ---------------- within sample
    for s in names:
        if (s, rep) in done_within: continue
        t_fold = time.time(); sec = S[s]; rw = raw[s]; xyf = rw["xy"][rw["focal"]]; tiles = held_tile_set(xyf, rep); tid = tile_ids_ref(rw["xy"], xyf); train_cells = ~np.isin(tid, list(tiles)); focal = rw["focal"]
        ok_tr = ~sec["hold"][:, rep] & (sec["N"] >= 1); ok_te = sec["hold"][:, rep] & (sec["N"] >= 1); is_tr_focal = np.zeros(rw["counts"].shape[0], bool); is_tr_focal[focal[ok_tr]] = True; ccap = train_cells | is_tr_focal
        sub = np.where(ccap)[0]; envi, pos, secs, n_sp = fit_envi([(rw["counts"][sub], rw["xy"][sub], is_tr_focal[sub])], rep)
        order = np.argsort(np.where(is_tr_focal[sub])[0]); r = ridge_eval(envi, pos, sec["Y"][ok_tr], rw["counts"][focal[ok_te]], sec["Y"][ok_te], sec["ceil"][rep])
        rows.append(dict(setting = "within sample", model = "ENVI latent + ridge (spatial-only)", sample = s, repeat = rep, n_test = int(ok_te.sum()), n_train = int(ok_tr.sum()), n_spatial_cells = n_sp, seconds = secs, steps = STEPS, **r)); pd.DataFrame(rows).to_csv(out, index = False)
        print(dset, "within", s, rep, round(r["fraction"], 3), "train %.0fs, total %.0fs" % (secs, time.time() - t_fold), flush = True)
    # ---------------- leave one group out
    for g, secnames in groups.items():
        if (g, rep) in done_loso: continue
        t_fold = time.time(); others = [s for h, ss in groups.items() if h != g for s in ss]; parts = []; Ytr = []
        for s in others:
            sec = S[s]; rw = raw[s]; ok = sec["N"] >= 1; f = np.zeros(rw["counts"].shape[0], bool); f[rw["focal"][ok]] = True; parts.append((rw["counts"], rw["xy"], f)); Ytr.append(sec["Y"][ok])
        envi, pos, secs, n_sp = fit_envi(parts, rep); lat_all = np.asarray(envi.spatial_data.obsm["envi_latent"])[pos]; Ytr = np.vstack(Ytr); rg = RidgeCV(alphas = np.logspace(-1, 4, 11), cv = 5, scoring = "neg_mean_squared_error").fit(lat_all, Ytr)
        for s in secnames:
            sec = S[s]; rw = raw[s]; ok_te = sec["hold"][:, rep] & (sec["N"] >= 1); lat_te = np.asarray(envi.encode(np.asarray(rw["counts"][rw["focal"][ok_te]].todense(), dtype = np.float32), mode = "spatial")); p = np.clip(rg.predict(lat_te), 0, 1); y = sec["Y"][ok_te]
            rows.append(dict(setting = "LOSO", model = "ENVI latent + ridge (spatial-only)", sample = s, group = g, repeat = rep, n_test = int(ok_te.sum()), n_train = len(Ytr), n_spatial_cells = n_sp, seconds = secs, steps = STEPS, r2 = r2(y, p), fraction = r2(y, p) / sec["ceil"][rep], spearman = spm(p, y), ridge_alpha = float(rg.alpha_)))
        pd.DataFrame(rows).to_csv(out, index = False); print(dset, "LOSO", g, rep, {r["sample"]: round(r["fraction"], 3) for r in rows[-len(secnames):]}, "train %.0fs, total %.0fs" % (secs, time.time() - t_fold), flush = True)
print("ENVI_DONE")
