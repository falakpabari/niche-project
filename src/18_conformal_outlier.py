"""Step 8 (Aim 2): leave-one-patient-out split-conformal calibration and a density / outlier score.
For each test patient: an MLP (composition head; plain, or with an MMD term fit on the test patient's unlabeled scRNA) is trained on the other three patients' Xenium cells (proper training split),
split-conformal calibration uses held-out spatial blocks of those three patients, and coverage is measured on the test patient's Xenium cells. Outlier score = mean distance to the 15 nearest
proper-training cells in the encoder hidden space (and, separately, in PCA space). Conformal novelty p-values of that score tell whether the test patient's Xenium and scRNA cells are flagged.
No per-cell ground truth exists for scRNA, so for scRNA only the novelty flags can be assessed. 5 repeats = different calibration tile sets, training subsamples and seeds.
Usage: 18_conformal_outlier.py [--repeats 5]"""
import sys, os, time, argparse, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--variants", nargs="*", default=["none", "mmd"]); ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--genes", default="all", choices=["all", "myeloid63", "excluded"]); ap.add_argument("--thin", default="none", help="depth control: none | snu33 (thin SNU18/21/25 Xenium counts to SNU33's median depth) | <number> (median counts per cell) | scrna (every patient's Xenium thinned to its own scRNA's median detected panel genes)"); ap.add_argument("--tag", default=""); ap.add_argument("--thin-test-only", action="store_true", help="with a numeric --thin: training and calibration cells stay native, only the held-out patient's Xenium cells are thinned (depth-mismatch test)"); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]
PAT = {"SNU18": (["S6"], ["SNU18"]), "SNU21": (["SNU21"], ["SNU21", "SNU21accutase"]), "SNU25": (["S1", "S2", "S5", "S34"], ["SNU25"]), "SNU33": (["SNU33"], ["SNU33"])}
thin = median_depth(cfg, ctx, "SNU33") if a.thin == "snu33" else (float(a.thin) if a.thin not in ("none", "scrna") else None); print("thin target:", a.thin, thin, flush=True)
D = {}; SC = {}
for pat, (secs, ids) in PAT.items():
    genes0 = list(sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{secs[0]}_{ctx['HD']}.h5ad"), backed="r").var_names); Xs, meta, shared = load_scrna(cfg, ids, genes0); td = float(np.median((Xs > 0).sum(1))) if a.thin == "scrna" else None
    thin_pat = None if a.thin_test_only else thin if (a.thin == "snu33" and pat != "SNU33") or a.thin not in ("none", "scrna", "snu33") else None
    parts = [load_xenium(cfg, ctx, s, thin_to=thin_pat, seed=7, thin_detect=td) for s in secs]; genes = parts[0]["genes"]; gi = [genes.index(g) for g in shared]
    if a.genes in ("myeloid63", "excluded"):
        keepg = set(open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt")).read().split("\n")); cols = [j for j, g in enumerate(shared) if (g in keepg) == (a.genes == "myeloid63")]; gi = [gi[j] for j in cols]; Xs = Xs[:, cols]
    SUBS = np.concatenate([p["sub"].subtype.map(norm_sub).values for p in parts]); SCSUB = meta["celltype"].map(norm_sub).values
    D[pat] = dict(sub=SUBS, scsub=SCSUB, X=np.vstack([p["X"][:, gi] for p in parts]), comp=np.vstack([p["comp"] for p in parts]), xy=[p["xy"] for p in parts], sizes=[len(p["X"]) for p in parts]); SC[pat] = Xs
    if a.thin_test_only:
        partsT = [load_xenium(cfg, ctx, s, thin_to=thin, seed=7) for s in secs]; D[pat]["Xt"] = np.vstack([p["X"][:, gi] for p in partsT]); del partsT
    print(pat, "Xenium cells", len(D[pat]["X"]), "scRNA cells", len(Xs), flush=True)
rows = []; res_path = P(cfg, "results", f"step8_conformal_outlier_{a.genes}{a.tag}.csv")
def knn_score(ref, Q, k=15): return NearestNeighbors(n_neighbors=k).fit(ref).kneighbors(Q)[0].mean(1)
for test in PAT:
    others = [p for p in PAT if p != test]
    for rep in range(a.repeats):
        rng = np.random.default_rng(1000 + rep); trX, trY, caX, caY = [], [], [], []
        for p in others:
            off = 0
            for sz, xy in zip(D[p]["sizes"], D[p]["xy"]):
                held = holdout_block(xy, rep, H); idx = np.arange(off, off + sz); caX.append(D[p]["X"][idx[held]]); caY.append(D[p]["comp"][idx[held]]); trX.append(D[p]["X"][idx[~held]]); trY.append(D[p]["comp"][idx[~held]]); off += sz
        trX, trY, caX, caY = np.vstack(trX), np.vstack(trY), np.vstack(caX), np.vstack(caY); s1 = rng.choice(len(trX), min(40000, len(trX)), replace=False); s2 = rng.choice(len(caX), min(15000, len(caX)), replace=False); trX, trY, caX, caY = trX[s1], trY[s1], caX[s2], caY[s2]
        s3 = rng.choice(len(D[test]["X"]), min(8000, len(D[test]["X"])), replace=False); teX, teY = D[test]["Xt" if a.thin_test_only else "X"][s3], D[test]["comp"][s3]; scX = SC[test]
        mu, sd = trX.mean(0), trX.std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32); ym, ys = trY.mean(0), trY.std(0) + 1e-6; pca = PCA(30, random_state=0).fit(z(trX))
        for var in a.variants:
            t0 = time.time(); net, ep = train_mlp(z(trX), ((trY - ym) / ys).astype(np.float32), z(scX) if var != "none" else None, var, 1.0, 40, seed=rep, threads=a.threads); secs = time.time() - t0
            Pc, hc = predict(net, z(caX)); Pt, ht = predict(net, z(teX)); Ps, hs = predict(net, z(scX)); Ps = Ps * ys + ym; ag = agree(Ps, teY, D[test]["scsub"], D[test]["sub"][s3]); ag = {("comp_" + k): v for k, v in ag.items()}; _, htr = predict(net, z(trX)); Pc, Pt = Pc * ys + ym, Pt * ys + ym
            r_c = np.linalg.norm(caY - Pc, axis=1); r_s = None; r_t = np.linalg.norm(teY - Pt, axis=1); n = len(r_c); q = np.quantile(r_c, min(1.0, np.ceil((n + 1) * (1 - a.alpha)) / n))
            ref = rng.choice(len(htr), min(20000, len(htr)), replace=False); Ptr_pca = pca.transform(z(trX))
            for space, (ref_, c_, t_, s_) in {"hidden": (htr[ref], hc, ht, hs), "pca": (Ptr_pca[ref], pca.transform(z(caX)), pca.transform(z(teX)), pca.transform(z(scX)))}.items():
                sc_c, sc_t, sc_s = knn_score(ref_, c_), knn_score(ref_, t_), knn_score(ref_, s_)
                # scaled conformal: residual / (a + b * score), fitted on the calibration set
                A_ = np.c_[np.ones(n), sc_c]; coef = np.linalg.lstsq(A_, r_c, rcond=None)[0]; sig = lambda s: np.maximum(coef[0] + coef[1] * s, 0.2 * r_c.mean()); qs = np.quantile(r_c / sig(sc_c), min(1.0, np.ceil((n + 1) * (1 - a.alpha)) / n))
                cov_s = float(np.mean(r_t / sig(sc_t) <= qs)); width_s = float(np.mean(qs * sig(sc_t))); width_s_scrna = float(np.mean(qs * sig(sc_s)))
                # novelty p-values against half of the calibration scores; the other half is the exchangeable sanity check
                half = rng.permutation(n); refc, chk = sc_c[half[: n // 2]], sc_c[half[n // 2:]]; flag = lambda s: float(np.mean((1 + (refc[None, :] >= s[:, None]).sum(1)) / (len(refc) + 1) <= a.alpha))
                rows.append(dict(test_patient=test, repeat=rep, variant=var, space=space, r2_test=r2(teY, Pt), r2_cal=r2(caY, Pc), coverage_plain=float(np.mean(r_t <= q)), radius_plain=float(q), coverage_scaled=cov_s, radius_scaled=width_s,
                                 flagged_calibration_check=flag(chk), flagged_xenium_test=flag(sc_t), flagged_scrna_test=flag(sc_s), auc_scrna_vs_xenium=float(roc_auc_score(np.r_[np.zeros(len(sc_t)), np.ones(len(sc_s))], np.r_[sc_t, sc_s])),
                                 width_scaled_scrna=width_s_scrna, **ag, median_score_cal=float(np.median(sc_c)), median_score_xenium=float(np.median(sc_t)), median_score_scrna=float(np.median(sc_s)), seconds=secs, n_train=len(trX), n_cal=n, n_test=len(teX), n_scrna=len(scX)))
            print(f"test {test} rep {rep} {var:4s}: R2 {r2(teY, Pt):.3f} (cal {r2(caY, Pc):.3f}) coverage plain {np.mean(r_t <= q):.2f} | flagged scRNA (hidden) {rows[-2]['flagged_scrna_test']:.2f}, Xenium {rows[-2]['flagged_xenium_test']:.2f}  {secs:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(res_path, index=False)
print("STEP8 done")
