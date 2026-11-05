"""Builds results/simvi_summary.md from results/simvi_ceiling.csv and the SIMVI-target OT/kNN runs (tags simvi_block, simvi_random). Usage: 17_simvi_summary.py"""
import glob, numpy as np, pandas as pd
R = "results/"; H5 = "d69dc255"
def ms(x, p=3): x = pd.Series(x).dropna(); return f"{x.mean():.{p}f} ± {x.std():.{p}f}"
ce = pd.read_csv(R + "simvi_ceiling.csv"); cs = ce[ce.latent == "s"]; cz = ce[ce.latent == "z"]
t0 = "| regime | raw split-half R² | split-half r | Spearman-Brown reliability (ceiling) | R² of the Delaunay-50-graph latent for the kNN-10-graph latent |\n|---|---|---|---|---|\n"
for reg in ["block", "random"]:
    c = cs[cs.holdout == reg]; t0 += f"| {reg} | {ms(c.splithalf_r2)} | {ms(c.splithalf_r)} | {ms(c.splithalf_spearman_brown)} | {ms(c.crossgraph_r2_delaunay_to_knn)} |\n"
out = []
for reg in ["block", "random"]:
    d = pd.read_csv(f"{R}step5_ot_{H5}_simvi_{reg}.csv"); d = d[d.metric == "r2_simvi_s"].drop_duplicates(["repeat", "method", "alpha", "epsilon", "tau"])
    sb = cs[cs.holdout == reg].set_index("repeat").splithalf_spearman_brown; cg = cs[cs.holdout == reg].set_index("repeat").crossgraph_r2_delaunay_to_knn
    for m, nm in [("permuted-landmarks", "permuted (random landmark)"), ("knn-regression-full", "kNN regression, all training cells"), ("knn-regression-landmarks", "kNN regression, 6,000 landmarks"), ("hier", "OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)"), ("flat", "OT flat (alpha 0.1, epsilon 0.1, tau 0.1)")]:
        x = d[d.method == m].set_index("repeat").value
        if x.empty: continue
        rp = x.index.intersection(sb.index); out.append(dict(regime=reg, method=nm, r2=ms(x), frac=f"{(x[rp] / sb[rp]).mean():.0%} ± {(x[rp] / sb[rp]).std():.0%}", frac_cg=f"{(x[rp] / cg[rp]).mean():.0%}"))
T = pd.DataFrame(out); t1 = "| regime | method | R² of the SIMVI spatial shift | fraction of the split-half ceiling | fraction of the cross-graph R² |\n|---|---|---|---|---|\n" + "".join(f"| {r.regime} | {r.method} | {r.r2} | {r.frac} | {r.frac_cg} |\n" for r in T.itertuples())
md = f"""SIMVI (Dong et al. 2025; `simvi` 0.1.2 in its own environment) was trained on all 95,210 annotated SNU21 cells with the 63 myeloid and microglia marker genes (the 285 genes assigned to other cell types in the authors' panel table are excluded as neighbor-type spillover genes), 20 intrinsic and 20 spatial-induced dimensions, kNN-10 neighbor graph, 50 epochs (15 warm-up epochs; 8,603 s on CPU; the tutorial uses 100). The spatial-induced latent `s` (20 dimensions, posterior mean) is the "SIMVI spatial shift" target; the OT mapping and kNN regression predict it for held-out cells by transport-row-weighted (or neighbor-averaged) landmark latents, and R² is pooled over the 20 dimensions with the held-out mean as baseline, exactly as for the composition.

**Ceiling of the target** (same held-out cells and repeats as the composition ceiling): (a) *split-half*: `s` recomputed by the trained model on two disjoint random halves of every cell's 10 neighbors (5 + 5) and compared; (b) *cross-graph*: `s` computed on the Delaunay-50 graph as a predictor of `s` from the kNN-10 graph. The intrinsic latent `z` gives identical values on every graph (R² 1.000 in both comparisons), as it must, since SIMVI's intrinsic encoder uses only the cell's own expression; this is a check of the setup.
{t0}
**Prediction from expression alone** (best OT config, no retuning; 5 repeats per regime):
{t1}"""
open(R + "simvi_summary.md", "w").write(md); print(md)
