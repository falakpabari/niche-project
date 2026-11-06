"""Step 10: does the MLP (with and without MMD fit on the matched scRNA) predict on scRNA cells the same distribution of niche shifts that Xenium cells have?
Encoder trained on SNU21 Xenium (random 21% holdout, 5 repeats) on [SIMVI spatial shift s (20 dims, e100), composition (11 dims)]; for each of the four patients the encoder is applied to that patient's scRNA
(and, for the proxy, to that patient's Xenium cells). Per dimension: 1-D Wasserstein distance and mean difference, also normalized by the reference s.d. and averaged over subtypes present on both platforms.
 - SNU21: reference = TRUE SIMVI shift of held-out SNU21 Xenium cells (shift exists for SNU21 only: SIMVI was trained on it) and also encoder-predicted shift on those cells.
 - SNU18/25/33: no SIMVI shift exists, so the shift comparison is a PROXY: predicted scRNA shift vs predicted shift of the same patient's Xenium cells (consistency across platforms, not accuracy). Composition truth exists for all four.
MMD variant: the domain term is fit on the evaluated patient's own scRNA (one training per patient and repeat). Usage: 26_scrna_shift_eval.py --simvi <parquet> --tag e100 [--genes all|myeloid63]"""
import sys, os, time, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--simvi", required=True); ap.add_argument("--tag", default="e100"); ap.add_argument("--genes", default="all", choices=["all", "myeloid63"]); ap.add_argument("--repeats", type=int, nargs="*", default=[0, 1, 2, 3, 4]); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--variants", nargs="*", default=["none", "mmd"]); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; SEC = ctx["S4"]["baseline_section"]
PAT = {"SNU18": (["S6"], ["SNU18"]), "SNU21": (["SNU21"], ["SNU21", "SNU21accutase"]), "SNU25": (["S1", "S2", "S5", "S34"], ["SNU25"]), "SNU33": (["SNU33"], ["SNU33"])}
d = load_xenium(cfg, ctx, SEC); S = pd.read_parquet(a.simvi).reindex(d["sub"].cell.values).to_numpy(np.float32); ns = S.shape[1]; Y = np.hstack([S, d["comp"]]); sub21 = d["sub"].subtype.map(norm_sub).values
genes = d["genes"]; gs_ = set(open(os.path.join(cfg["paths"]["root"], "data", "scrna", "genes.txt")).read().split("\n")); sel = [j for j, g in enumerate(genes) if g in gs_]
if a.genes == "myeloid63":
    keepg = set(open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt")).read().split("\n")); sel = [j for j in sel if genes[j] in keepg]
G = [genes[j] for j in sel]; X21 = d["X"][:, sel]; rng0 = np.random.default_rng(0); SC = {}; XP = {}
for pat, (secs, ids) in PAT.items():
    Xs, meta, shared = load_scrna(cfg, ids, genes); gsh = list(G); assert all(g in shared for g in gsh); SC[pat] = (Xs[:, [shared.index(g) for g in gsh]], meta["celltype"].map(norm_sub).values)
    if pat == "SNU21": continue
    parts = [load_xenium(cfg, ctx, s) for s in secs]; Xp = np.vstack([p["X"] for p in parts]); sp_ = np.concatenate([p["sub"].subtype.map(norm_sub).values for p in parts]); cp = np.vstack([p["comp"] for p in parts]); k = rng0.choice(len(Xp), min(8000, len(Xp)), replace=False)
    XP[pat] = (Xp[k][:, [genes.index(g) for g in gsh]], sp_[k], cp[k])
print("genes used", len(G), flush=True)
res_path = P(cfg, "results", f"step10_scrna_shift_{a.tag}_{a.genes}{'_cmmd' if 'cmmd' in a.variants else ''}.csv"); rows = []
def add(pat, var, rep, target, comp_to, ag): rows.append(dict(patient=pat, variant=var, repeat=rep, target=target, reference=comp_to, **ag))
for rep in a.repeats:
    held = holdout_random(d["xy"], rep, H); tr = np.where(~held)[0]; te = np.where(held)[0]; mu, sd = X21[tr].mean(0), X21[tr].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
    ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6; Ytr = ((Y[tr] - ym) / ys).astype(np.float32); Xtr = z(X21[tr]); Xte = z(X21[te])
    for var in a.variants:
        for pat in PAT:
            if var == "none" and pat != "SNU18":  net_key = "none"
            if var == "none" and pat == "SNU18": net0, _ = train_mlp(Xtr, Ytr, None, "none", 1.0, 40, seed=rep, threads=a.threads)
            net = net0 if var == "none" else train_mlp(Xtr, Ytr, np.clip((SC[pat][0] - mu) / sd, -10, 10).astype(np.float32), var, 1.0, 40, seed=rep, threads=a.threads, Ltr=sub21[tr], Ldom=SC[pat][1])[0]
            Psc = predict(net, np.clip((SC[pat][0] - mu) / sd, -10, 10).astype(np.float32))[0] * ys + ym; subsc = SC[pat][1]
            if pat == "SNU21":
                Pte = predict(net, Xte)[0] * ys + ym
                add(pat, var, rep, "shift", "true Xenium shift (held-out SNU21 cells)", agree(Psc[:, :ns], S[te], subsc, sub21[te])); add(pat, var, rep, "shift", "predicted Xenium shift (held-out SNU21 cells)", agree(Psc[:, :ns], Pte[:, :ns], subsc, sub21[te]))
                add(pat, var, rep, "composition", "true Xenium composition", agree(Psc[:, ns:], d["comp"][te], subsc, sub21[te])); add(pat, var, rep, "shift", "model error on Xenium: predicted vs true shift (held-out)", agree(Pte[:, :ns], S[te]))
            else:
                Xp, sp_, cp = XP[pat]; Pp = predict(net, np.clip((Xp - mu) / sd, -10, 10).astype(np.float32))[0] * ys + ym
                add(pat, var, rep, "shift", "predicted Xenium shift, same patient (PROXY; no true shift exists)", agree(Psc[:, :ns], Pp[:, :ns], subsc, sp_)); add(pat, var, rep, "composition", "true Xenium composition (SNU21-trained encoder)", agree(Psc[:, ns:], cp, subsc, sp_))
        print(f"rep {rep} {var} done", flush=True); pd.DataFrame(rows).to_csv(res_path, index=False)
print("STEP10 done")
