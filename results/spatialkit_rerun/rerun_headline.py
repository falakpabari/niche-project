"""Rerun the 4480 headline table through spatialkit (graph, composition, holdout, matched ceiling) and compare with the submitted numbers.
Run from the repo root:  python results/spatialkit_rerun/rerun_headline.py --patients <dir with SNU18/ SNU21/ SNU25/ SNU33/ (notebook_data/patients layout, step10/ included)>
Writes headline_old_vs_new.csv / .md and equivalence_checks.csv next to this file. Reads results/*.csv and report/report_numbers.py but writes nothing outside this folder.

What is recomputed through spatialkit: Delaunay-50 graph of all annotated cells, neighbor counts and composition of the myeloid cells, the 5 block holdouts, the split-half
reliability of the composition target (matched ceiling for an R2 score = Spearman-Brown reliability). Every headline score is an R2 divided by that ceiling and the
predictions' R2 do not depend on it, so a headline fraction is rescaled as  new = old * ceiling_old / ceiling_new  (exact; the DM heads are not retrained).
Two new values: 'formula' = ceilings from the stored per-repeat split-half r (results/noise_ceiling*.csv) through spatialkit.ceiling (checks the code move and the matching);
'rederived' = ceilings re-estimated from the raw graph with spatialkit's split-half estimator in the draw order of the submitted prepare_gbm step.
Rounding rule: a row is 'beyond rounding' if |new - old| exceeds half a unit of the last printed digit (percent rows print whole points: 0.5; one decimal: 0.05; d2: 0.005; d3: 0.0005), old = unrounded CSV value."""
import argparse, json, os, re, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import spatialkit as sk
ap = argparse.ArgumentParser(); ap.add_argument("--patients", default=os.path.join(ROOT, "notebook_data/patients")); args = ap.parse_args(); RP = args.patients.rstrip("/") + "/"
PAT = ["SNU18", "SNU21", "SNU25", "SNU33"]; SUF = ["Eighteen", "Twentyone", "Twentyfive", "Thirtythree"]; NC = {"SNU18": "_S6", "SNU21": "", "SNU25": "_S34", "SNU33": "_SNU33"}
types = json.load(open("results/type_frequencies_raw.json"))["types"]; tix = {t: i for i, t in enumerate(types)}

# ---------- part 1: the code move changed nothing (graph, composition, holdout, ceiling formula) and the re-derived ceilings
checks, ceil_json, ceil_formula, ceil_rederived, rnd_formula, rnd_rederived = [], {}, {}, {}, {}, {}
for p in PAT:
    o = pd.read_csv(RP + p + "/step10/all_obs.csv"); xy = o[["x", "y"]].to_numpy(); A, _ = sk.build_graph(xy, "delaunay_50"); mr = o.myeloid_row.values; my = np.where(mr >= 0)[0]; my = my[np.argsort(mr[my])]
    code = o.major.astype(str).map(lambda t: tix.get(t, -1)).values; m = pd.read_csv(RP + p + "/xenium_meta.csv")
    import scipy.sparse as sp
    U = sp.triu(A).tocoo(); E = np.load(RP + p + "/step10/all_edges.npy"); checks.append((p, "Delaunay-50 edge set equals all_edges.npy", float(set(zip(U.row.tolist(), U.col.tolist())) != set(map(tuple, E.tolist())))))
    C = sk.neighbor_counts(A, code, my, len(types)); checks.append((p, "neighbor counts equal xenium_neighbor_counts.npy (max abs diff)", float(np.abs(C - np.load(RP + p + "/xenium_neighbor_counts.npy")).max())))
    F, _ = sk.neighbor_composition(A, code, len(types), cells=my); checks.append((p, "composition equals xenium_composition.npy (max abs diff; file is float32)", float(np.abs(F - np.load(RP + p + "/xenium_composition.npy")).max())))
    H = sk.block_folds(o[["x", "y"]].to_numpy()[my]); checks.append((p, "5 block holdouts equal xenium_meta block_holdout_rep0-4 (cells differing)", float((H != np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1)).sum())))
    nb = pd.read_csv("results/noise_ceiling%s.csv" % NC[p]); rr = nb.splithalf_r.values
    checks.append((p, "ceiling(r,'r2') equals stored splithalf_spearman_brown (max abs diff, 10 rows)", float(np.abs(np.array([sk.ceiling(x, "r2") for x in rr]) - nb.splithalf_spearman_brown.values).max())))
    checks.append((p, "ceiling(r,'r2',legacy=True) equals ceiling(r,'r2') (max abs diff)", float(np.abs(np.array([sk.ceiling(x, "r2", legacy=True) - sk.ceiling(x, "r2") for x in rr])).max())))
    j = json.load(open(RP + p + "/ceiling.json"))["composition"]; ceil_json[p] = j["block"]["mean"]
    blk = nb[nb.holdout == "block"].splithalf_r.values; rnd = nb[nb.holdout == "random"].splithalf_r.values
    ceil_formula[p] = float(np.mean([sk.ceiling(x, "r2") for x in blk])); rnd_formula[p] = float(np.mean([sk.ceiling(x, "r2") for x in rnd]))
    checks.append((p, "block ceiling mean via spatialkit.ceiling equals ceiling.json (abs diff)", abs(ceil_formula[p] - ceil_json[p])))
    HA, HB, ok = sk.split_half_halves([A.indices[A.indptr[i]: A.indptr[i + 1]] for i in my], code, len(types), 20, 0, "split", np.float64); xm = o[["x", "y"]].to_numpy()[my]
    rb = [sk.ceiling(sk.split_half_stats(HA, HB, sk.holdout_block(xm, k) & ok)["r"], "r2") for k in range(5)]; rn = [sk.ceiling(sk.split_half_stats(HA, HB, sk.holdout_random(xm, k) & ok)["r"], "r2") for k in range(5)]
    ceil_rederived[p] = float(np.mean(rb)); rnd_rederived[p] = float(np.mean(rn))
    checks.append((p, "re-derived block ceiling vs ceiling.json (max abs per-repeat diff vs stored; estimator draws)", float(np.abs(np.array(rb) - nb[nb.holdout == "block"].splithalf_spearman_brown.values).max())))
    checks.append((p, "re-derived block ceiling mean minus ceiling.json (signed)", ceil_rederived[p] - ceil_json[p]))
pd.DataFrame(checks, columns=["patient", "check", "value"]).to_csv(os.path.join(HERE, "equivalence_checks.csv"), index=False)

# ---------- part 2: old values (macro, printed string, unrounded CSV value) from report_numbers.py without writing numbers.tex
src = open("report/report_numbers.py").read(); src = src[: src.index("# ---- write outputs")]
src = src.replace("MACROS[name] = (v, src)", "MACROS[name] = (v, src); RAW[name] = (float(x), kind)"); g = {"__file__": os.path.abspath("report/report_numbers.py"), "RAW": {}, "__name__": "rn"}
exec(compile(src, "report_numbers.py", "exec"), g); RAW, MAC = g["RAW"], g["MACROS"]
old_tex = dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", open("report/numbers.tex").read(), re.M))
for k, (v, _) in MAC.items():
    t = old_tex[k].replace("\\ensuremath{-}", "-"); assert t == v, (k, t, v)    # the unrounded values reproduce every printed macro of the submitted numbers.tex

DEC = {"p0": 0, "p1": 1, "d2": 2, "d3": 3}; SC = {"p0": 100.0, "p1": 100.0, "d2": 1.0, "d3": 1.0}
PER = [("dmWithin", "DM head, within patient"), ("dmLopo", "DM head, leave one patient out"), ("ctxTrue", "oracle rings (true-label context), LOPO"), ("ctxPredicted", "rings predicted from expression, LOPO"),
       ("ctxHarmonySmoothed", "smoothed over Harmony neighbors, LOPO"), ("surveyOne", "1% labelled, LOPO"), ("surveyThree", "3% labelled, LOPO"), ("surveyTen", "10% labelled, LOPO"),
       ("ctxEnvironmentAxes", "true environmental axes, LOPO"), ("ctxPrograms", "multicellular programs, LOPO"), ("tumorLevel", "tumor-level context distribution, LOPO"),
       ("neighborMeanFifteen", "neighbor mean k=15, LOPO"), ("neighborMeanFifty", "neighbor mean k=50, LOPO"), ("graphSage", "GraphSAGE, LOPO"), ("graphSageHarmony", "GraphSAGE on Harmony graph, LOPO")]
ONE = [("ridgeTwentyone", "ridge on 347 genes, SNU21 block"), ("knnTwentyone", "kNN regression, SNU21 block"), ("mlpTwentyone", "MLP, SNU21 block"), ("enviTwentyone", "ENVI latent + ridge, SNU21 block"),
       ("tangramTwentyone", "Tangram, SNU21"), ("floorTwentyone", "subtype-mean floor, SNU21"), ("allGenesTwentyone", "all genes, SNU21"), ("stateGenesTwentyone", "63 state genes, SNU21"),
       ("stateGenesRenormalizedTwentyone", "63 state genes renormalized, SNU21"), ("markerGenesOnlyTwentyone", "284 marker genes, SNU21"), ("programsAllTwentyone", "response programs, all genes, SNU21"),
       ("programsNotMarkerTwentyone", "response programs not marker, SNU21"), ("nucleusAllGenesTwentyone", "nucleus only, all genes, SNU21"), ("nucleusMarkerGenesTwentyone", "nucleus only, marker genes, SNU21"),
       ("thinnedAllGenesTwentyone", "whole cell thinned, all genes, SNU21"), ("thinnedMarkerGenesTwentyone", "whole cell thinned, marker genes, SNU21"), ("otCompositionBlockTwentyone", "OT composition, block, SNU21")]
rows = []
def add(name, desc, kind, old, new_f, new_r, route):
    sc = SC[kind]; d = DEC[kind]; tol = 0.5 * 10 ** (-d); pr = lambda x: ("%.*f" % (d, sc * x))
    rec = dict(row=name, description=desc, printed_in_report=MAC[name][0], old_value=sc * old, route=route)
    for tag, new in (("formula", new_f), ("rederived", new_r)):
        rec["new_" + tag] = sc * new; rec["diff_" + tag] = sc * (new - old); rec["printed_new_" + tag] = pr(new); rec["beyond_rounding_" + tag] = bool(abs(sc * (new - old)) > tol)
    rows.append(rec)
for i, p in enumerate(PAT):
    n = "ceilingSplitHalf" + SUF[i]; add(n, "split-half ceiling (Spearman-Brown reliability), block holdout, " + p, "d3", RAW[n][0], ceil_formula[p], ceil_rederived[p], "ceiling")
for base, desc in PER:
    for i, p in enumerate(PAT):
        n = base + SUF[i]
        if n in RAW: x = RAW[n][0]; add(n, desc + ", " + p, RAW[n][1], x, x * ceil_json[p] / ceil_formula[p], x * ceil_json[p] / ceil_rederived[p], "R2 / reliability")
for n, desc in ONE:
    x = RAW[n][0]; p = "SNU21"; add(n, desc, RAW[n][1], x, x * ceil_json[p] / ceil_formula[p], x * ceil_json[p] / ceil_rederived[p], "R2 / reliability")
n = "otCompositionRandomTwentyone"; x = RAW[n][0]; nb = pd.read_csv("results/noise_ceiling.csv"); old_r = nb[nb.holdout == "random"].splithalf_spearman_brown.mean()
add(n, "OT composition, random holdout, SNU21", RAW[n][1], x, x * old_r / rnd_formula["SNU21"], x * old_r / rnd_rederived["SNU21"], "R2 / reliability")
dw = {k: [r for r in rows if r["row"] == "dmWithin" + s][0] for k, s in zip(PAT, SUF)}
for nm, f in (("dmWithinMin", min), ("dmWithinMax", max)):
    x = RAW[nm][0]; add(nm, "min/max over patients of within-patient DM", RAW[nm][1], x, f(dw[p]["new_formula"] for p in PAT) / 100, f(dw[p]["new_rederived"] for p in PAT) / 100, "R2 / reliability")
T = pd.DataFrame(rows)
T["change_source"] = np.where(T.beyond_rounding_formula, "ceiling formula (intended matching)", np.where(T.beyond_rounding_rederived, "re-estimated ceiling: different random half draws (unintended code-path difference, not the formula)", "none"))
T.to_csv(os.path.join(HERE, "headline_old_vs_new.csv"), index=False)
nf, nr = int(T.beyond_rounding_formula.sum()), int(T.beyond_rounding_rederived.sum())
with open(os.path.join(HERE, "headline_old_vs_new.md"), "w") as f:
    f.write("# 4480 headline table: submitted vs through spatialkit\n\nRows: %d. Units as printed (percent points for fractions, raw for ceilings/d2/d3). Rounding rule: beyond rounding = |new - old| > half a unit of the last printed digit.\n\n" % len(T))
    f.write("- formula route (ceilings from stored split-half r through `spatialkit.ceiling(r, 'r2')`): %d of %d rows beyond rounding; max |diff| %.2e\n" % (nf, len(T), T.diff_formula.abs().max()))
    f.write("- re-derived route (ceilings re-estimated from the raw graph with spatialkit): %d of %d rows beyond rounding; max |diff| %.3f\n\n" % (nr, len(T), T.diff_rederived.abs().max()))
    f.write("| row | printed | old | new (formula) | new (re-derived) | diff re-derived | beyond rounding (formula / re-derived) |\n|---|---|---|---|---|---|---|\n")
    for _, r in T.iterrows(): f.write("| %s | %s | %.4f | %.4f | %.4f | %+.4f | %s / %s |\n" % (r.row, r.printed_in_report, r.old_value, r.new_formula, r.new_rederived, r.diff_rederived, "YES" if r.beyond_rounding_formula else "no", "YES" if r.beyond_rounding_rederived else "no"))
    f.write("\n## Ceilings (block mean over 5 repeats)\n\n| patient | submitted (ceiling.json) | formula route | re-derived | re-derived minus submitted |\n|---|---|---|---|---|\n")
    for p in PAT: f.write("| %s | %.6f | %.6f | %.6f | %+.6f |\n" % (p, ceil_json[p], ceil_formula[p], ceil_rederived[p], ceil_rederived[p] - ceil_json[p]))
print(open(os.path.join(HERE, "headline_old_vs_new.md")).read()[:1500]); print(pd.DataFrame(checks, columns=["patient", "check", "value"]).to_string())
