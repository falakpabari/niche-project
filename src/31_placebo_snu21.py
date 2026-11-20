"""Shuffled-neighborhood placebo on SNU21 (progress report, Table 2).
Retrains the step-7 encoder (21_mlp_encoder.py, variant 'none') after permuting one target ('shift' or 'composition') across myeloid cells; held-out R2 is reported against true targets (r2_true) and permuted ones (r2_permuted), with split-half ceilings.
Writes results/placebo_snu21.csv. Usage: PYTHONPATH=src python 31_placebo_snu21.py [--repeats 0 1 2 3 4]"""
import sys, os, time, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, nargs="*", default=[0, 1, 2, 3, 4]); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--epochs", type=int, default=40); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; SEC = ctx["S4"]["baseline_section"]
d = load_xenium(cfg, ctx, SEC); n = len(d["sub"]); S = pd.read_parquet(os.path.join(cfg["paths"]["root"], "data", "simvi", "simvi_s_e100.parquet")).reindex(d["sub"].cell.values).to_numpy(np.float32); C = d["comp"]; ns = S.shape[1]
_, _, shared = load_scrna(cfg, ["SNU21", "SNU21accutase"], d["genes"]); gi = [d["genes"].index(g) for g in shared]; X = d["X"][:, gi]
sc = pd.read_csv(P(cfg, "results", "simvi_ceiling_e100.csv")); sc = sc[sc.latent == "s"].groupby("holdout").splithalf_spearman_brown.mean()
import glob; nc = pd.read_csv(sorted(glob.glob(P(cfg, "results", "noise_ceiling_afea06ee.csv")))[0]); nc = nc.groupby("holdout").splithalf_spearman_brown.mean()
print(f"{SEC}: {n} cells, {len(gi)} genes; ceilings shift {sc.to_dict()} composition {nc.to_dict()}", flush=True)
out = P(cfg, "results", "placebo_snu21.csv"); rows = []
for target in ["shift", "composition"]:
    for regime in ["block", "random"]:
        for rep in a.repeats:
            held = holdout_block(d["xy"], rep, H) if regime == "block" else holdout_random(d["xy"], rep, H); tr = np.where(~held)[0]; te = np.where(held)[0]
            perm = np.random.default_rng(1000 + rep).permutation(n); Sp, Cp = (S[perm], C) if target == "shift" else (S, C[perm]); Y = np.hstack([Sp, Cp])
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32); Xtr, Xte = z(X[tr]), z(X[te])
            ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6; Ytr = ((Y[tr] - ym) / ys).astype(np.float32)
            t0 = time.time(); net, ep = train_mlp(Xtr, Ytr, None, "none", 1.0, a.epochs, seed=rep, threads=a.threads); secs = time.time() - t0
            P_, _ = predict(net, Xte); Pm = P_ * ys + ym
            if target == "shift": r_true, r_perm, ceil = r2(S[te], Pm[:, :ns]), r2(Sp[te], Pm[:, :ns]), sc[regime]
            else: r_true, r_perm, ceil = r2(C[te], Pm[:, ns:]), r2(Cp[te], Pm[:, ns:]), nc[regime]
            rows.append(dict(target=target, regime=regime, repeat=rep, r2_true=r_true, r2_permuted=r_perm, ceiling=ceil, fraction_true=r_true / ceil, fraction_permuted=r_perm / ceil, epochs=ep, seconds=secs, n_train=len(tr), n_test=len(te)))
            print(f"{target:11s} {regime:6s} rep {rep}: R2 true {r_true:+.3f} permuted {r_perm:+.3f}  fraction {r_true / ceil:+.3f}  {secs:.0f}s, {ep} epochs", flush=True); pd.DataFrame(rows).to_csv(out, index=False)
print("PLACEBO done")
