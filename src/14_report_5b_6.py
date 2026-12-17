"""Tables for docs/notes/06_ceiling.md (noise ceiling, holdout regimes, positive control, per-patient step 6). Reads results/*.csv, writes results/step5b_pieces.json.
Usage: 14_report_5b_6.py"""
import json, numpy as np, pandas as pd, os
R = "results/"; H4 = "afea06ee"; H5 = "d69dc255"
def ms(x, p=3): x = pd.Series(x).dropna(); return f"{x.mean():.{p}f} ± {x.std():.{p}f}" if len(x) > 1 else (f"{x.mean():.{p}f}" if len(x) else "-")
def load(f): return pd.read_csv(f) if os.path.exists(f) else None
def piece(section, tag4, tag5, ceil_file):
    out = {}
    cl = load(ceil_file); s4 = load(f"{R}step4_baselines_{H4}{tag4}.csv"); b2 = load(f"{R}step5_ot_{H5}_{tag5}.csv") if tag5 else None
    return cl, s4, b2
def r2_of(d, method, graph="delaunay_50", metric="r2"):
    x = d[(d.method == method) & (d.metric == metric) & ((d.graph == graph) if metric == "r2" else True)]; return x.drop_duplicates("repeat").set_index("repeat").value
def frac_table(cl_reg, series_by_name):
    """cl_reg: ceiling rows of one regime (index repeat); series_by_name: name -> per-repeat R2 series. Returns markdown rows with R2 and fraction of the Spearman-Brown ceiling and of the cross-graph R2."""
    sb = cl_reg.set_index("repeat").splithalf_spearman_brown; cg = cl_reg.set_index("repeat").crossgraph_r2_r75_to_d50; rows = []
    for name, s in series_by_name.items():
        s = s.dropna(); rp = s.index.intersection(sb.index); fr = (s[rp] / sb[rp]); fg = (s[rp] / cg[rp])
        rows.append(f"| {name} | {ms(s[rp])} | {fr.mean():.0%} ± {fr.std():.0%} | {s[rp].mean() / sb[rp].mean():.0%} | {fg.mean():.0%} |")
    return "| method | R² (mean ± sd over repeats) | fraction of ceiling (per-repeat mean ± sd) | ratio of means | fraction of cross-graph R² |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
out = {}
# ---------- SNU21
cl = load(f"{R}noise_ceiling_{H4}.csv"); s4 = load(f"{R}step4_baselines_{H4}.csv"); s4 = s4[s4["mode"] == "exclude"]; blk = load(f"{R}step5_ot_{H5}_block2.csv"); rnd = load(f"{R}step5_ot_{H5}_random.csv")
bal = load(f"{R}step5_ot_011612f9.csv"); bal["tau"] = bal["tau"].fillna(1.0) if "tau" in bal else 1.0
ct = cl.groupby("holdout")[["splithalf_r2", "splithalf_r", "splithalf_spearman_brown", "crossgraph_r2_r75_to_d50", "crossgraph_r2_d50_to_r75", "mean_labeled_neighbors_d50", "mean_labeled_neighbors_r75"]].agg(["mean", "std"])
tc = "| regime | raw split-half R² | split-half r | Spearman-Brown reliability (ceiling) | R² of radius-75 composition for the Delaunay-50 composition | reverse | labeled neighbors (Delaunay-50 / radius-75) |\n|---|---|---|---|---|---|---|\n"
for reg in ["block", "random"]:
    c = cl[cl.holdout == reg]; tc += f"| {reg} | {ms(c.splithalf_r2)} | {ms(c.splithalf_r)} | {ms(c.splithalf_spearman_brown)} | {ms(c.crossgraph_r2_r75_to_d50)} | {ms(c.crossgraph_r2_d50_to_r75)} | {c.mean_labeled_neighbors_d50.mean():.1f} / {c.mean_labeled_neighbors_r75.mean():.1f} |\n"
out["ceiling_table"] = tc
def best_series(d, method): return r2_of(d, method)
ser_b = {"permuted (step 4)": r2_of(s4, "permuted"), "cell-type-only (step 4)": r2_of(s4, "cell-type-only"), "nearest centroid (step 4)": r2_of(s4, "nearest-centroid"), "kNN regression, all training cells (step 4)": r2_of(s4, "knn-regression"),
         "kNN regression, 6,000 landmarks": r2_of(blk, "knn-regression-landmarks"), "OT hierarchical, alpha 0.1 / epsilon 0.1 / tau 0.1": r2_of(blk, "hier"), "OT flat, alpha 0.1 / epsilon 0.1 / tau 0.1": r2_of(blk, "flat")}
# balanced best of the specified grid, restated
g = bal[(bal.method == "hier") & (bal.structure == "euclid") & (bal.alpha == 0.3) & (bal.epsilon == 0.1) & (bal.tau == 1.0) & (bal.metric == "r2") & (bal.graph == "delaunay_50")].drop_duplicates("repeat").set_index("repeat").value
ser_b["OT hierarchical, best balanced config of the specified grid (alpha 0.3, epsilon 0.1, tau 1)"] = g
out["fraction_block"] = frac_table(cl[cl.holdout == "block"], ser_b)
ser_r = {"permuted (random assignment of landmarks)": r2_of(rnd, "permuted-landmarks"), "kNN regression, all training cells": r2_of(rnd, "knn-regression-full"), "kNN regression, 6,000 landmarks": r2_of(rnd, "knn-regression-landmarks")}
for m, nm in [("hier", "OT hierarchical"), ("flat", "OT flat")]:
    x = rnd[(rnd.method == m) & (rnd.alpha == 0.1) & (rnd.epsilon == 0.1) & (rnd.metric == "r2") & (rnd.graph == "delaunay_50")].drop_duplicates("repeat").set_index("repeat").value; ser_r[f"{nm}, alpha 0.1 / epsilon 0.1 / tau 0.1"] = x
out["fraction_random"] = frac_table(cl[cl.holdout == "random"], ser_r)
# regimes side by side (R2, hit)
def mh(d, method, metric, graph=None, extra=None):
    x = d[(d.method == method) & (d.metric == metric)]
    if graph: x = x[x.graph == graph]
    if extra is not None: x = x[extra(x)]
    return x.drop_duplicates("repeat").set_index("repeat").value
tr = "| method | block: R² | block: hit rate | random: R² | random: hit rate | block: median location error (um) | random: median location error (um) |\n|---|---|---|---|---|---|---|\n"
def rowfor(name, bm, rm, bd=blk, rd=rnd, bsel=None, rsel=None):
    f = lambda d, m, met, gr=None, sel=None: mh(d, m, met, gr, sel)
    return f"| {name} | {ms(f(bd, bm, 'r2', 'delaunay_50', bsel))} | {ms(f(bd, bm, 'neighbor_hit_rate', None, bsel), 4)} | {ms(f(rd, rm, 'r2', 'delaunay_50', rsel))} | {ms(f(rd, rm, 'neighbor_hit_rate', None, rsel), 4)} | {ms(f(bd, bm, 'loc_err_median_um', None, bsel), 0)} | {ms(f(rd, rm, 'loc_err_median_um', None, rsel), 0)} |\n"
sel_best = lambda x: (x.alpha == 0.1) & (x.epsilon == 0.1)
tr += rowfor("permuted (random landmark)", "permuted-landmarks", "permuted-landmarks") + rowfor("kNN regression, all training cells", "knn-regression-full", "knn-regression-full") + rowfor("kNN regression, 6,000 landmarks", "knn-regression-landmarks", "knn-regression-landmarks")
tr += rowfor("OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)", "hier", "hier", bsel=sel_best, rsel=sel_best) + rowfor("OT flat (alpha 0.1, epsilon 0.1, tau 0.1)", "flat", "flat", bsel=sel_best, rsel=sel_best)
out["regimes"] = tr
# positive control
pc = rnd[rnd.method.isin(["hier", "flat"]) & rnd.metric.isin(["loc_err_median_um", "loc_err_median_argmax_um", "neighbor_hit_rate"]) | (rnd.metric == "r2") & (rnd.graph == "delaunay_50") & rnd.method.isin(["hier", "flat"])]
w = pc.pivot_table(index=["method", "epsilon", "alpha"], columns="metric", values="value", aggfunc=["mean", "std"])
t = "| method | epsilon | alpha | median location error, barycentre (um) | median location error, argmax landmark (um) | R² | hit rate |\n|---|---|---|---|---|---|---|\n"
for (m, e, a), r in w.iterrows(): t += f"| {m} | {e} | {a} | {r[('mean','loc_err_median_um')]:.0f} ± {r[('std','loc_err_median_um')]:.0f} | {r[('mean','loc_err_median_argmax_um')]:.0f} ± {r[('std','loc_err_median_argmax_um')]:.0f} | {r[('mean','r2')]:.3f} | {r[('mean','neighbor_hit_rate')]:.4f} |\n"
out["positive_control"] = t
mc = load(f"{R}moscot_crosscheck.csv"); out["moscot"] = "| alpha | epsilon | plan correlation | mean row TV distance | location error OTT-JAX (um) | location error moscot (um) | plan entropy OTT / moscot |\n|---|---|---|---|---|---|---|\n" + "".join(f"| {r.alpha} | {r.epsilon} | {r.plan_corr:.3f} | {r.mean_row_tv:.3f} | {r.loc_err_ott_um:.0f} | {r.loc_err_moscot_um:.0f} | {r.entropy_ott:.2f} / {r.entropy_moscot:.2f} |\n" for r in mc.itertuples()) if mc is not None else ""
# ---------- other patients (step 6b)
rows = "| patient (section) | myeloid cells | ceiling (Spearman-Brown, block) | kNN regression R² | OT hier R² | OT hier fraction of ceiling | kNN fraction of ceiling | kNN hit rate | OT hier hit rate | nearest centroid R² | cell-type-only R² |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
for pat, sec, tag in [("SNU21", "SNU21", ""), ("SNU18", "S6", "_S6"), ("SNU25", "S34", "_S34"), ("SNU33", "SNU33", "_SNU33")]:
    if pat == "SNU21": c = cl[cl.holdout == "block"]; s4x = s4; o = blk; ok_ = lambda x: (x.alpha == 0.1) & (x.epsilon == 0.1)
    else:
        c = load(f"{R}noise_ceiling_{H4}{tag}.csv"); s4x = load(f"{R}step4_baselines_{H4}{tag}.csv"); o = load(f"{R}step5_ot_{H5}_{sec}.csv"); ok_ = lambda x: (x.alpha == 0.1) & (x.epsilon == 0.1)
        if c is None or s4x is None or o is None: rows += f"| {pat} ({sec}) | not finished | | | | | | | | | |\n"; continue
        c = c[c.holdout == "block"]; s4x = s4x[s4x["mode"] == "exclude"]
    sb = c.set_index("repeat").splithalf_spearman_brown; hier = mh(o, "hier", "r2", "delaunay_50", ok_); knn = r2_of(s4x, "knn-regression"); knnf = mh(o, "knn-regression-full", "r2", "delaunay_50"); knnl = mh(o, "knn-regression-landmarks", "r2", "delaunay_50")
    rp = hier.index.intersection(sb.index); nm = f"{pat} ({sec})"
    n_my = int(c.n_heldout.mean() / 0.21) if "n_heldout" in c else 0
    rows += f"| {nm} | ~{n_my:,} | {ms(sb[rp])} | {ms(knnl)} | {ms(hier)} | {(hier[rp] / sb[rp]).mean():.0%} | {(knnl[rp] / sb[rp]).mean():.0%} | {ms(mh(o,'knn-regression-landmarks','neighbor_hit_rate'),4)} | {ms(mh(o,'hier','neighbor_hit_rate',None,ok_),4)} | {ms(r2_of(s4x,'nearest-centroid'))} | {ms(r2_of(s4x,'cell-type-only'))} |\n"
out["patients"] = rows
# scRNA mapping per patient
sr = "| patient | scRNA myeloid cells | k | true Xenium niche shares | scRNA predicted shares | TV scRNA vs true | TV held-out Xenium vs true | mean niche entropy scRNA / held-out | abstain scRNA at 0.5 / 1.0 / 1.5 nats | abstain held-out Xenium at 0.5 / 1.0 / 1.5 nats |\n|---|---|---|---|---|---|---|---|---|---|\n"
for pat in ["SNU21", "SNU18", "SNU25", "SNU33"]:
    d = load(f"{R}step6_scrna_{pat}.csv")
    if d is None: continue
    for _, r in d[d.k.isin([4, 5])].iterrows():
        tr_ = [f"{r[c]:.2f}" for c in d.columns if c.endswith("_true_xenium") and not np.isnan(r[c])]; pr_ = [f"{r[c]:.2f}" for c in d.columns if c.endswith("_pred_scrna") and not np.isnan(r[c])]
        ab_s = " / ".join("%.0f%%" % (100 * r["abstain_scrna_" + t]) for t in ("0.5", "1.0", "1.5")); ab_h = " / ".join("%.0f%%" % (100 * r["abstain_heldout_" + t]) for t in ("0.5", "1.0", "1.5"))
        sr += f"| {pat} | {int(r.n_scrna):,} | {int(r.k)} | {' / '.join(tr_)} | {' / '.join(pr_)} | {r.tv_scrna_vs_true:.2f} | {r.tv_heldout_pred_vs_true:.2f} | {r.mean_entropy_scrna:.2f} / {r.mean_entropy_heldout:.2f} | {ab_s} | {ab_h} |\n"
out["scrna"] = sr
# SIMVI (if present)
sv = load(f"{R}simvi_targets.csv"); out["simvi"] = sv.to_markdown(index=False) if sv is not None else ""
json.dump(out, open(f"{R}step5b_pieces.json", "w"), indent=1); print("\n\n".join(f"== {k}\n{v}" for k, v in out.items() if k not in ("simvi",)))
