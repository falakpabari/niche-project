"""Step 7: MLP encoder predicting the SIMVI spatial shift (and the neighborhood composition) from expression, with and without a domain term fit on the matched scRNA (MMD or domain-adversarial).
Same holdouts as steps 4 to 5 (spatial blocks and random cells, 5 repeats). Usage: 21_mlp_encoder.py --simvi <parquet> --tag e50 [--repeats 0 1 2 3 4] [--variants none mmd dann]"""
import sys, os, time, argparse, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--simvi", required=True); ap.add_argument("--section", default=None); ap.add_argument("--scrna-ids", nargs="*", default=["SNU21", "SNU21accutase"]); ap.add_argument("--out-suffix", default=""); ap.add_argument("--tag", required=True); ap.add_argument("--repeats", type=int, nargs="*", default=[0, 1, 2, 3, 4]); ap.add_argument("--variants", nargs="*", default=["knn", "none", "mmd", "dann"])
ap.add_argument("--regimes", nargs="*", default=["block", "random"]); ap.add_argument("--lam-mmd", type=float, default=1.0); ap.add_argument("--lam-dann", type=float, default=0.3); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--genes", default="all", choices=["all", "myeloid63", "excluded"]); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; SEC = a.section or ctx["S4"]["baseline_section"]
d = load_xenium(cfg, ctx, SEC); n = len(d["sub"]); S = pd.read_parquet(a.simvi).reindex(d["sub"].cell.values).to_numpy(np.float32); Xs_raw, meta, shared = load_scrna(cfg, a.scrna_ids, d["genes"]); gi = [d["genes"].index(g) for g in shared]
if a.genes in ("myeloid63", "excluded"):    # excluded = shared genes SIMVI never saw (circularity control)
    keepg = set(open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt")).read().split("\n")); cols = [j for j, g in enumerate(shared) if (g in keepg) == (a.genes == "myeloid63")]; gi = [gi[j] for j in cols]; Xs_raw = Xs_raw[:, cols]
X = d["X"][:, gi]; print(f"{SEC}: {n} cells, scRNA {len(Xs_raw)} cells, {len(gi)} shared genes, target dims s={S.shape[1]} comp={d['comp'].shape[1]}", flush=True)
res_path = P(cfg, "results", f"step7_mlp_{a.tag}_{a.genes}{a.out_suffix}.csv"); rows = []; done = set()
if os.path.exists(res_path): done = set(map(tuple, pd.read_csv(res_path)[["regime", "repeat", "variant"]].drop_duplicates().values))
for regime in a.regimes:
    for rep in a.repeats:
        held = holdout_block(d["xy"], rep, H) if regime == "block" else holdout_random(d["xy"], rep, H); tr = np.where(~held)[0]; te = np.where(held)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32); Xtr, Xte, Xsc = z(X[tr]), z(X[te]), z(Xs_raw)
        Y = np.hstack([S, d["comp"]]); ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6; Ytr = ((Y[tr] - ym) / ys).astype(np.float32)
        if "knn" in a.variants and (regime, rep, "knn") not in done:
            from sklearn.decomposition import PCA
            from sklearn.neighbors import NearestNeighbors
            t0 = time.time(); pca = PCA(30, random_state=0).fit(Xtr); nb = NearestNeighbors(n_neighbors=15).fit(pca.transform(Xtr)).kneighbors(pca.transform(Xte))[1]; Pk = Y[tr][nb].mean(1)
            for k_, v_ in [("r2_simvi_s", r2(S[te], Pk[:, :S.shape[1]])), ("r2_composition", r2(d["comp"][te], Pk[:, S.shape[1]:])), ("seconds", time.time() - t0)]: rows.append(dict(regime=regime, repeat=rep, variant="knn", metric=k_, value=v_))
            print(f"  {regime} rep {rep} knn  : R2 s={r2(S[te], Pk[:, :S.shape[1]]):.3f} comp={r2(d['comp'][te], Pk[:, S.shape[1]:]):.3f}", flush=True); pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False); rows = []
        for var in [v for v in a.variants if v != "knn"]:
            if (regime, rep, var) in done: continue
            t0 = time.time(); lam = a.lam_mmd if var == "mmd" else a.lam_dann; net, ep = train_mlp(Xtr, Ytr, Xsc if var != "none" else None, var, lam, a.epochs, seed=rep, threads=a.threads); secs = time.time() - t0
            P_, h_te = predict(net, Xte); Pm = P_ * ys + ym; r2_s = r2(S[te], Pm[:, :S.shape[1]]); r2_c = r2(d["comp"][te], Pm[:, S.shape[1]:])
            _, h_sc = predict(net, Xsc); m = min(len(h_sc), 1500); rng = np.random.default_rng(rep); hx = h_te[rng.choice(len(h_te), m, replace=False)]; hs = h_sc[rng.choice(len(h_sc), m, replace=False)]
            Zd = np.vstack([hx, hs]); yd = np.r_[np.zeros(m), np.ones(m)]; auc = roc_auc_score(yd, cross_val_predict(LogisticRegression(max_iter=500), (Zd - Zd.mean(0)) / (Zd.std(0) + 1e-6), yd, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
            for k_, v_ in [("r2_simvi_s", r2_s), ("r2_composition", r2_c), ("domain_auc_hidden", auc), ("seconds", secs), ("epochs", ep)]: rows.append(dict(regime=regime, repeat=rep, variant=var, metric=k_, value=v_))
            print(f"  {regime} rep {rep} {var:5s}: R2 s={r2_s:.3f} comp={r2_c:.3f}  domain AUC (hidden)={auc:.3f}  {secs:.0f}s, {ep} epochs", flush=True)
            pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False); rows = []
print("STEP7 done")
