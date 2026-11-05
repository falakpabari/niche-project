"""Step 10: does the MLP (with and without MMD fit on the matched scRNA) predict on scRNA cells the same niche-shift distribution that Xenium cells have?
Encoder trained on SNU21 Xenium on [SIMVI shift s (20 dims), composition (11 dims)]; per dimension 1-D Wasserstein distance and mean difference vs the reference (true SIMVI shift for SNU21, predicted Xenium shift as a proxy for SNU18/25/33).
Usage: 26_scrna_shift_eval.py --simvi <parquet> --tag e100 [--genes all|myeloid63]"""
import sys, os, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--simvi", required=True); ap.add_argument("--tag", default="e100"); ap.add_argument("--genes", default="all", choices=["all", "myeloid63"]); ap.add_argument("--repeats", type=int, nargs="*", default=[0, 1, 2, 3, 4]); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--variants", nargs="*", default=["none", "mmd"]); ap.add_argument("--patients", nargs="*", default=None); ap.add_argument("--section", default=None, help="training section with SIMVI targets (default SNU21)"); ap.add_argument("--truth-patient", default="SNU21", help="patient whose true SIMVI shift exists (the training section's patient); other patients are proxies"); ap.add_argument("--out-suffix", default=""); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; SEC = a.section or ctx["S4"]["baseline_section"]
PAT = {"SNU18": (["S6"], ["SNU18"]), "SNU21": (["SNU21"], ["SNU21", "SNU21accutase"]), "SNU25": (["S1", "S2", "S5", "S34"], ["SNU25"]), "SNU33": (["SNU33"], ["SNU33"])}
d = load_xenium(cfg, ctx, SEC); S = pd.read_parquet(a.simvi).reindex(d["sub"].cell.values).to_numpy(np.float32); ns = S.shape[1]; Y = np.hstack([S, d["comp"]]); sub21 = d["sub"].subtype.map(norm_sub).values
genes = d["genes"]; gs_ = set(open(os.path.join(cfg["paths"]["root"], "data", "scrna", "genes.txt")).read().split("\n")); sel = [j for j, g in enumerate(genes) if g in gs_]
if a.genes == "myeloid63":
    keepg = set(open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt")).read().split("\n")); sel = [j for j in sel if genes[j] in keepg]
G = [genes[j] for j in sel]; X21 = d["X"][:, sel]; rng0 = np.random.default_rng(0); SC = {}; XP = {}
for pat, (secs, ids) in PAT.items():
    Xs, meta, shared = load_scrna(cfg, ids, genes); gsh = list(G); assert all(g in shared for g in gsh); SC[pat] = (Xs[:, [shared.index(g) for g in gsh]], meta["celltype"].map(norm_sub).values)
    if pat == a.truth_patient: continue
    parts = [load_xenium(cfg, ctx, s) for s in secs]; Xp = np.vstack([p["X"] for p in parts]); sp_ = np.concatenate([p["sub"].subtype.map(norm_sub).values for p in parts]); cp = np.vstack([p["comp"] for p in parts]); k = rng0.choice(len(Xp), min(8000, len(Xp)), replace=False)
    XP[pat] = (Xp[k][:, [genes.index(g) for g in gsh]], sp_[k], cp[k])
print("genes used", len(G), flush=True)
res_path = P(cfg, "results", f"step10_scrna_shift_{a.tag}_{a.genes}{'_cmmd' if 'cmmd' in a.variants else ''}{a.out_suffix}.csv"); rows = []
def add(pat, var, rep, target, comp_to, ag): rows.append(dict(patient=pat, variant=var, repeat=rep, target=target, reference=comp_to, **ag))
for rep in a.repeats:
    held = holdout_random(d["xy"], rep, H); tr = np.where(~held)[0]; te = np.where(held)[0]; mu, sd = X21[tr].mean(0), X21[tr].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
    ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6; Ytr = ((Y[tr] - ym) / ys).astype(np.float32); Xtr = z(X21[tr]); Xte = z(X21[te])
    for var in a.variants:
        for pat in (a.patients or list(PAT)):
            if var == "none" and pat != "SNU18":  net_key = "none"
            if var == "none" and pat == (a.patients or list(PAT))[0]: net0, _ = train_mlp(Xtr, Ytr, None, "none", 1.0, 40, seed=rep, threads=a.threads)
            net = net0 if var == "none" else train_mlp(Xtr, Ytr, np.clip((SC[pat][0] - mu) / sd, -10, 10).astype(np.float32), var, 1.0, 40, seed=rep, threads=a.threads, Ltr=sub21[tr], Ldom=SC[pat][1])[0]
            Psc = predict(net, np.clip((SC[pat][0] - mu) / sd, -10, 10).astype(np.float32))[0] * ys + ym; subsc = SC[pat][1]
            if pat == a.truth_patient:
                Pte = predict(net, Xte)[0] * ys + ym
                add(pat, var, rep, "shift", "true Xenium shift (held-out cells of the training section)", agree(Psc[:, :ns], S[te], subsc, sub21[te])); add(pat, var, rep, "shift", "predicted Xenium shift (held-out cells of the training section)", agree(Psc[:, :ns], Pte[:, :ns], subsc, sub21[te]))
                add(pat, var, rep, "composition", "true Xenium composition", agree(Psc[:, ns:], d["comp"][te], subsc, sub21[te])); add(pat, var, rep, "shift", "model error on Xenium: predicted vs true shift (held-out)", agree(Pte[:, :ns], S[te]))
            else:
                Xp, sp_, cp = XP[pat]; Pp = predict(net, np.clip((Xp - mu) / sd, -10, 10).astype(np.float32))[0] * ys + ym
                add(pat, var, rep, "shift", "predicted Xenium shift, same patient (PROXY; no true shift exists)", agree(Psc[:, :ns], Pp[:, :ns], subsc, sp_)); add(pat, var, rep, "composition", "true Xenium composition (SNU21-trained encoder)", agree(Psc[:, ns:], cp, subsc, sp_))
        print(f"rep {rep} {var} done", flush=True); pd.DataFrame(rows).to_csv(res_path, index=False)
print("STEP10 done")
