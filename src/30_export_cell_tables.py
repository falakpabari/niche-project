"""Per-cell tables for the progress-report figures (Fig 1a, 1b, 5a): same data, encoder and settings as 26_scrna_shift_eval.py, repeat 0 only.
Writes results/fig1_snu21_cells.csv, fig1_window_cells.csv, fig1_window_edges.csv and cell_shift_norms_e100.csv (per-cell L2 shift norms: true, encoder-predicted Xenium, scRNA with and without MMD).
Usage: PYTHONPATH=src python 30_export_cell_tables.py"""
import sys, os, numpy as np, pandas as pd, scanpy as sc
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *

cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; SEC = ctx["S4"]["baseline_section"]; REP = 0; THREADS = 4
SV = os.path.join(cfg["paths"]["root"], "data", "simvi", "simvi_s_e100.parquet")
d = load_xenium(cfg, ctx, SEC)
S = pd.read_parquet(SV).reindex(d["sub"].cell.values).to_numpy(np.float32); ns = S.shape[1]
norm = lambda A: np.linalg.norm(A, axis=1)

# ---- Fig 1a, 1b: section map and a 300 um window
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{ctx['HD']}.h5ad"))
xy = ad.obsm["spatial"].astype(np.float64); myel = ad.obs["is_myeloid"].values.astype(bool); major = ad.obs["major"].astype(str).values
sn = pd.Series(norm(S), index=d["sub"].cell.values)
cell_ids = np.array(ad.obs_names); shift = np.full(len(cell_ids), np.nan); m = pd.Index(cell_ids).isin(sn.index); shift[m] = sn.reindex(cell_ids[m]).values
rng = np.random.default_rng(0); keep = myel | (rng.random(len(xy)) < 0.25)
pd.DataFrame(dict(x=xy[keep, 0], y=xy[keep, 1], is_myeloid=myel[keep], shift_norm=shift[keep])).to_csv(P(cfg, "results", "fig1_snu21_cells.csv"), index=False)
W = 300.0; gx = np.floor((xy[:, 0] - xy[:, 0].min()) / W).astype(int); gy = np.floor((xy[:, 1] - xy[:, 1].min()) / W).astype(int)
tile = pd.Series(gx * 100000 + gy).value_counts(); t0 = tile.index[0]; inw = (gx * 100000 + gy) == t0
tri = Delaunay(xy); E = set()
for s_ in tri.simplices:
    for a_, b_ in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(a_, b_), max(a_, b_)))
E = np.array(sorted(E)); L = np.linalg.norm(xy[E[:, 0]] - xy[E[:, 1]], axis=1); E = E[L <= 50.0]; ew = inw[E[:, 0]] & inw[E[:, 1]]; E = E[ew]
pd.DataFrame(dict(x=xy[inw, 0], y=xy[inw, 1], major=major[inw], is_myeloid=myel[inw])).to_csv(P(cfg, "results", "fig1_window_cells.csv"), index=False)
pd.DataFrame(dict(x1=xy[E[:, 0], 0], y1=xy[E[:, 0], 1], x2=xy[E[:, 1], 0], y2=xy[E[:, 1], 1])).to_csv(P(cfg, "results", "fig1_window_edges.csv"), index=False)
print("window cells", int(inw.sum()), "edges", len(E), flush=True)

# ---- Fig 5a: per cell shift norms
PAT = {"SNU18": (["S6"], ["SNU18"]), "SNU21": (["SNU21"], ["SNU21", "SNU21accutase"]), "SNU25": (["S1", "S2", "S5", "S34"], ["SNU25"]), "SNU33": (["SNU33"], ["SNU33"])}
Y = np.hstack([S, d["comp"]]); sub21 = d["sub"].subtype.map(norm_sub).values
genes = d["genes"]; gs_ = set(open(os.path.join(cfg["paths"]["root"], "data", "scrna", "genes.txt")).read().split("\n")); sel = [j for j, g in enumerate(genes) if g in gs_]
G = [genes[j] for j in sel]; X21 = d["X"][:, sel]; rng0 = np.random.default_rng(0); SC = {}; XP = {}
for pat, (secs, ids) in PAT.items():
    Xs, meta, shared = load_scrna(cfg, ids, genes); SC[pat] = (Xs[:, [shared.index(g) for g in G]], meta["celltype"].map(norm_sub).values)
    if pat == "SNU21": continue
    parts = [load_xenium(cfg, ctx, s) for s in secs]; Xp = np.vstack([p["X"] for p in parts]); k = rng0.choice(len(Xp), min(8000, len(Xp)), replace=False)
    XP[pat] = Xp[k][:, [genes.index(g) for g in G]]
held = holdout_random(d["xy"], REP, H); tr = np.where(~held)[0]; te = np.where(held)[0]; mu, sd = X21[tr].mean(0), X21[tr].std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6; Ytr = ((Y[tr] - ym) / ys).astype(np.float32); Xtr = z(X21[tr]); Xte = z(X21[te]); rows = []
def put(pat, var, source, vals): rows.extend(dict(patient=pat, variant=var, source=source, shift_norm=float(v)) for v in vals)
net0, _ = train_mlp(Xtr, Ytr, None, "none", 1.0, 40, seed=REP, threads=THREADS)
for var in ["none", "mmd"]:
    for pat in PAT:
        net = net0 if var == "none" else train_mlp(Xtr, Ytr, z(SC[pat][0]), "mmd", 1.0, 40, seed=REP, threads=THREADS, Ltr=sub21[tr], Ldom=SC[pat][1])[0]
        Psc = predict(net, z(SC[pat][0]))[0] * ys + ym; put(pat, var, "scRNA predicted", norm(Psc[:, :ns]))
        if pat == "SNU21":
            Pte = predict(net, Xte)[0] * ys + ym; put(pat, var, "Xenium predicted", norm(Pte[:, :ns])); put(pat, var, "Xenium true", norm(S[te]))
        else:
            Pp = predict(net, z(XP[pat]))[0] * ys + ym; put(pat, var, "Xenium predicted", norm(Pp[:, :ns]))
        print(var, pat, "done", flush=True)
pd.DataFrame(rows).to_csv(P(cfg, "results", "cell_shift_norms_e100.csv"), index=False)
print("EXPORT done")
