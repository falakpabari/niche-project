"""Arrays for notebook experiments on SNU21 (no model training). Writes notebook_data/snu21/ (xenium_expr.npy, xenium_meta.csv, xenium_composition.npy, composition_columns.json,
xenium_shift.npy, xenium_delaunay_edges.npy, scrna_expr.npy, scrna_meta.csv, genes.txt, ceiling.json, baselines.json). README.md and load.py are written by hand.
Usage: PYTHONPATH=src python 32_export_notebook_data.py --out <dir>"""
import sys, os, json, glob, argparse, numpy as np, pandas as pd, scanpy as sc
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = load_config(); ctx = setup(cfg); H = ctx["S4"]["holdout"]; SEC = ctx["S4"]["baseline_section"]; R = os.path.join(cfg["paths"]["root"], cfg["paths"]["results"])
d = load_xenium(cfg, ctx, SEC); sub = d["sub"]; n = len(sub); xy = d["xy"]
S = pd.read_parquet(os.path.join(cfg["paths"]["root"], "data", "simvi", "simvi_s_e100.parquet")).reindex(sub.cell.values).to_numpy(np.float32); C = d["comp"].astype(np.float32); ns = S.shape[1]
Xs, meta, shared = load_scrna(cfg, ["SNU21", "SNU21accutase"], d["genes"]); gi = [d["genes"].index(g) for g in shared]; X = d["X"][:, gi].astype(np.float32)
assert not np.isnan(S).any(), "SIMVI shift missing for some cells"
np.save(f"{a.out}/xenium_expr.npy", X); np.save(f"{a.out}/xenium_shift.npy", S); np.save(f"{a.out}/xenium_composition.npy", C); open(f"{a.out}/genes.txt", "w").write("\n".join(shared))
types = [t for t in ctx["types"] if t != "unlabeled"]; json.dump(dict(columns=types, note="neighbor-type composition over Delaunay-50 neighbors; unlabeled neighbors are excluded and each row sums to 1 (mode %s); columns are in this order" % ctx["MODE"]), open(f"{a.out}/composition_columns.json", "w"), indent=1)
assert C.shape[1] == len(types), (C.shape, len(types))
# meta
M = pd.DataFrame(dict(cell_id=sub.cell.values, x=xy[:, 0], y=xy[:, 1], subtype=sub.subtype.values, block_id=tile_ids(xy, H["grid"])))
for rep in range(5): M[f"block_holdout_rep{rep}"] = holdout_block(xy, rep, H).astype(int)
for rep in range(5): M[f"random_holdout_rep{rep}"] = holdout_random(xy, rep, H).astype(int)
M.to_csv(f"{a.out}/xenium_meta.csv", index=False)
# scRNA
np.save(f"{a.out}/scrna_expr.npy", Xs.astype(np.float32)); SM = pd.DataFrame(dict(cell_id=meta.index.values, subtype=meta["celltype"].values, major_celltype=meta["Major.celltype"].values, sample=meta["ID1"].values)); SM.to_csv(f"{a.out}/scrna_meta.csv", index=False)
# Delaunay-50 edges among the myeloid cells, rebuilt from the annotated cells of the section
ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{ctx['HD']}.h5ad")); pos = ad.obsm["spatial"].astype(np.float64); names = np.array(ad.obs_names)
tri = Delaunay(pos); E = set()
for s_ in tri.simplices:
    for u, v in ((s_[0], s_[1]), (s_[1], s_[2]), (s_[0], s_[2])): E.add((min(u, v), max(u, v)))
E = np.array(sorted(E)); L = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1); E = E[L <= 50.0]
idx = pd.Series(np.arange(n), index=sub.cell.values); a_ = pd.Series(names).map(idx).values; ok = ~np.isnan(a_[E[:, 0]]) & ~np.isnan(a_[E[:, 1]]); Em = np.stack([a_[E[ok, 0]], a_[E[ok, 1]]], 1).astype(np.int64)
np.save(f"{a.out}/xenium_delaunay_edges.npy", Em); print("cells", n, "genes", len(shared), "scRNA cells", len(Xs), "all-cell edges", len(E), "myeloid-myeloid edges", len(Em), flush=True)
# check: recompute composition from our edges and compare with the stored one
maj = pd.Series(ad.obs["major"].astype(str).values); tcol = {t: i for i, t in enumerate(types)}; cnt = np.zeros((len(names), len(types)))
for u, v in E:
    for p, q in ((u, v), (v, u)):
        t = maj.iloc[q]
        if t in tcol: cnt[p, tcol[t]] += 1
rowsum = cnt.sum(1, keepdims=True); comp2 = np.where(rowsum > 0, cnt / np.maximum(rowsum, 1), 0)[~np.isnan(a_)]; order = a_[~np.isnan(a_)].astype(int); comp_mine = np.zeros_like(C); comp_mine[order] = comp2
diff = np.abs(comp_mine - C); print("composition check: mean abs diff %.4f, share of cells with max abs diff < 0.01: %.3f" % (diff.mean(), (diff.max(1) < 0.01).mean()), flush=True)
json.dump(dict(mean_abs_diff=float(diff.mean()), share_cells_within_0_01=float((diff.max(1) < 0.01).mean())), open(f"{a.out}/edges_composition_check.json", "w"), indent=1)
# ceilings
nc = pd.read_csv(sorted(glob.glob(os.path.join(R, "noise_ceiling_afea06ee.csv")))[0]); sc_ = pd.read_csv(os.path.join(R, "simvi_ceiling_e100.csv")); sc_ = sc_[sc_.latent == "s"]
ceil = {"definition": "split-half reliability with Spearman-Brown correction (splithalf_spearman_brown), mean and s.d. over the five repeats of each holdout regime", "source": ["results/noise_ceiling_afea06ee.csv", "results/simvi_ceiling_e100.csv"]}
for tg, df in (("composition", nc), ("shift", sc_)):
    ceil[tg] = {rg: dict(mean=float(g.splithalf_spearman_brown.mean()), sd=float(g.splithalf_spearman_brown.std()), n_repeats=int(len(g))) for rg, g in df.groupby("holdout")}
json.dump(ceil, open(f"{a.out}/ceiling.json", "w"), indent=1)
# baselines: encoder and kNN from results/step7_mlp_e100_all.csv, cell-type-only computed here (mean of the training cells of each subtype; no model is trained)
m7 = pd.read_csv(os.path.join(R, "step7_mlp_e100_all.csv")); lab = sub.subtype.map(norm_sub).values; B = {"r2": "pooled over target dimensions, 1 - SSE/SST on held-out cells (mlplib.r2)", "fraction": "r2 divided by the mean ceiling of the same regime and target",
    "encoder": "MLP encoder, no domain term, 347 genes, step7_mlp_e100_all.csv variant none", "knn": "kNN regression in PCA-30 space, k = 15, step7_mlp_e100_all.csv variant knn", "cell_type_only": "mean target of the training cells of the same authors' subtype (global mean for an unseen subtype), computed by 32_export_notebook_data.py on the same holdouts", "regimes": {}}
for rg in ("block", "random"):
    out = {}
    for name in ("encoder", "knn", "cell_type_only"):
        out[name] = {}
    for rep in range(5):
        held = holdout_block(xy, rep, H) if rg == "block" else holdout_random(xy, rep, H); tr, te = np.where(~held)[0], np.where(held)[0]
        Pc = {}
        for tg, Y in (("shift", S), ("composition", C)):
            mu = {l: Y[tr][lab[tr] == l].mean(0) for l in set(lab[tr])}; g = Y[tr].mean(0); Pc[tg] = np.stack([mu.get(l, g) for l in lab[te]]); out["cell_type_only"].setdefault(f"r2_{tg}", []).append(r2(Y[te], Pc[tg]))
        for var, nm in (("none", "encoder"), ("knn", "knn")):
            q = m7[(m7.regime == rg) & (m7.repeat == rep) & (m7.variant == var)].set_index("metric").value
            out[nm].setdefault("r2_shift", []).append(float(q["r2_simvi_s"])); out[nm].setdefault("r2_composition", []).append(float(q["r2_composition"]))
    for nm in out:
        for tg in ("shift", "composition"):
            v = np.array(out[nm][f"r2_{tg}"]); c = ceil[tg][rg]["mean"]; out[nm][f"fraction_{tg}"] = list(map(float, v / c)); out[nm][f"r2_{tg}"] = list(map(float, v))
            out[nm][f"summary_{tg}"] = dict(r2_mean=float(v.mean()), r2_sd=float(v.std(ddof=1)), fraction_mean=float((v / c).mean()), fraction_sd=float((v / c).std(ddof=1)))
    out["ceiling"] = {tg: ceil[tg][rg]["mean"] for tg in ("shift", "composition")}; B["regimes"][rg] = out
json.dump(B, open(f"{a.out}/baselines.json", "w"), indent=1); print("EXPORT done", flush=True)
