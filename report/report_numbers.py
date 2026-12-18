"""Write numbers.tex (one \\newcommand per number) and macro_map.txt from result CSVs.

Every printed number is computed here from a CSV value. The `expect` strings only
check the result against what FINAL_REPORT.md prints; they never reach numbers.tex.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAT = ["SNU18", "SNU21", "SNU25", "SNU33"]
SUF = ["Eighteen", "Twentyone", "Twentyfive", "Thirtythree"]
MACROS, MISMATCH = {}, []


def csv(path, **kw):
    # read a result CSV; raise if the file is missing
    p = os.path.join(ROOT, path)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    return pd.read_csv(p, **kw)


def col(df, c):
    if c not in df.columns:
        raise KeyError("column %s missing; have %s" % (c, list(df.columns)))
    return df[c]


def row(df, key, prefix):
    # the single row whose key column starts with prefix
    k = df[key].astype(str)
    m = df[k == prefix]
    if m.empty:
        m = df[k.str.startswith(prefix)]
    if len(m) != 1:
        raise KeyError("%d rows match %r in %s" % (len(m), prefix, key))
    return m.iloc[0]


def F(x, kind):
    # format a value as it prints: p0/p1 = percent without sign, d2/d3 = decimals, i = integer with comma
    if kind == "p0":
        s = "%.0f" % (100 * x)
    elif kind == "p1":
        s = "%.1f" % (100 * x)
    elif kind == "d2":
        s = "%.2f" % x
    elif kind == "d3":
        s = "%.3f" % x
    elif kind == "i":
        s = "{:,}".format(int(round(x)))
    elif kind == "n":
        s = "%d" % int(round(x))
    else:
        raise ValueError(kind)
    return "0" if s in ("-0", "-0.0", "-0.00", "-0.000") else s


def reg(name, x, kind, src, expect=None):
    # register one macro; compare with the Markdown value if given
    if name in MACROS:
        raise ValueError("duplicate macro " + name)
    v = F(float(x), kind)
    MACROS[name] = (v, src)
    if expect is not None and v != expect:
        MISMATCH.append("%s: csv=%s markdown=%s" % (name, v, expect))


def regp(base, vals, kind, src, expect=None):
    # register four per-patient macros (Eighteen..Thirtythree)
    vals = list(vals)
    assert len(vals) == 4
    ex = expect.split() if expect else ["-"] * 4
    for s, v, e in zip(SUF, vals, ex):
        reg(base + s, v, kind, src, None if e == "-" else e)


def mean_by(df, key, val, order=PAT):
    g = df.groupby(key)[val].mean()
    return [g[k] for k in order]


# ---- Section 1: dataset counts
chk = csv("results/delaunay_checks.csv")
chk = chk[chk["check"] == "1 degree at 50 um"].set_index("row")
regp("myeloidCells", [chk.loc[p, "cells"] for p in PAT], "i", "results/delaunay_checks.csv :: cells of '1 degree at 50 um'", "23,454 34,321 44,502 20,407")
runs = csv("results/runs.csv")
runs = runs[(runs["step"] == "01_prepare") & (runs["metric"] == "n_cells_kept")]
runs = runs.groupby("config_hash").filter(lambda g: g["section"].nunique() == 7)  # the one configuration that kept all 7 sections
assert runs["config_hash"].nunique() == 1
reg("atlasCells", runs.groupby("section")["value"].last().sum(), "i", "results/runs.csv :: 01_prepare n_cells_kept summed over the 7 sections of the config that holds all 7", "729,307")
cp = csv("results/scrna_counterpart.csv").set_index("patient")
regp("scrnaCells", [cp.loc[p, "scrna_cells"] for p in PAT], "i", "results/scrna_counterpart.csv :: scrna_cells", "4,657 1,287 2,900 10,795")
regp("scrnaMatchedShare", [cp.loc[p, "share_cells_with_xenium_counterpart"] for p in PAT], "p0", "results/scrna_counterpart.csv :: share_cells_with_xenium_counterpart x 100", "73 75 80 53")
g1a = csv("results/gene_sets_table.csv")
reg("panelGenes", row(g1a, "gene_set", "all genes")["genes"], "n", "results/gene_sets_table.csv :: genes of 'all genes'", "347")
diag = csv("results/predictability_diagnostic.csv").set_index("dataset")
reg("lungGenes", diag.loc["NSCLC (CosMx)", "panel_genes"], "n", "results/predictability_diagnostic.csv :: panel_genes NSCLC", "960")
reg("brainGenes", diag.loc["brain (MERFISH)", "panel_genes"], "n", "results/predictability_diagnostic.csv :: panel_genes brain", "1122")
reg("lungPatients", csv("results/nsclc_section_info.csv")["patient"].nunique(), "n", "results/nsclc_section_info.csv :: distinct patient", "5")
ss = csv("results/seaad_sections.csv")
reg("seaadDonors", ss["donor"].nunique(), "n", "results/seaad_sections.csv :: distinct donor", "27")
reg("seaadSections", len(ss), "n", "results/seaad_sections.csv :: row count", "69")
reg("seaadMicroglia", col(ss, "microglia").sum(), "i", "results/seaad_sections.csv :: sum microglia", "195,620")
ceil = csv("results/ceiling_resampling_table.csv").set_index("patient")
regp("ceilingSplitHalf", [ceil.loc[p, "split_half_stored_mean"] for p in PAT], "d3", "results/ceiling_resampling_table.csv :: split_half_stored_mean", "0.425 0.411 0.292 0.601")

# ---- 4.1, 4.4 and Table 2: step10 summary (fraction of ceiling)
s10 = csv("results/context_summary.csv", index_col=0)
S10 = "results/context_summary.csv :: "


def s10row(prefix):
    r = row(s10.reset_index(), "index", prefix)
    return [r[p] for p in PAT]


within = s10row('R1 DM head, within patient')
regp("dmWithin", within, "p0", S10 + "R1 DM head, within patient x 100", "77 85 79 76")
reg("dmWithinMin", min(within), "p0", S10 + "min over patients of within-patient DM", "76")
reg("dmWithinMax", max(within), "p0", S10 + "max over patients of within-patient DM", "85")
lopo = s10row('R1 DM head, LOPO')
regp("dmLopo", lopo, "p0", S10 + "R1 DM head, LOPO x 100", "17 63 30 54")
regp("ctxTrue", s10row("G0b"), "p0", S10 + "G0b oracle rings (true-label context) x 100", "55 90 71 73")
regp("ctxPredicted", s10row("G0c (i)"), "p0", S10 + "G0c (i) rings predicted from expression x 100", "20 60 29 53")
regp("ctxHarmonySmoothed", s10row("G0c (ii)"), "p0", S10 + "G0c (ii) smoothed over Harmony neighbors x 100", "18 63 27 54")
regp("surveyOne", s10row("G0d rings from 1%"), "p0", S10 + "G0d 1% labelled x 100", "22 67 37 57")
regp("surveyThree", s10row("G0d rings from 3%"), "p0", S10 + "G0d 3% labelled x 100", "28 74 43 61")
regp("surveyTen", s10row("G0d rings from 10%"), "p0", S10 + "G0d 10% labelled x 100", "38 80 56 66")
regp("ctxEnvironmentAxes", s10row("H1 true environmental"), "p0", S10 + "H1 true environmental axes x 100", "18 65 25 54")
regp("ctxPrograms", s10row("H2"), "p0", S10 + "H2 multicellular programs x 100", "17 54 27 53")
regp("tumorLevel", s10row("G0e"), "p0", S10 + "G0e tumor-level context distribution x 100", "28 - 50 40")
coup = s10row("G1")
reg("couplingMin", min(coup), "p0", S10 + "min over patients of G1 best of four x 100", "-10")
reg("couplingMax", max(coup), "p0", S10 + "max over patients of G1 best of four x 100", "19")

# ---- 4.1 baselines in SNU21 (block holdout)
bt = csv("results/baselines_table.csv")
B9 = "results/baselines_table.csv :: block_fraction x 100 of "
reg("ridgeTwentyone", row(bt, "method", "ridge")["block_fraction"], "p0", B9 + "ridge on 347 genes", "77")
reg("knnTwentyone", row(bt, "method", "kNN")["block_fraction"], "p0", B9 + "kNN regression", "71")
reg("mlpTwentyone", row(bt, "method", "MLP")["block_fraction"], "p0", B9 + "MLP", "80")
reg("enviTwentyone", row(bt, "method", "ENVI latent")["block_fraction"], "p0", B9 + "ENVI latent + ridge head", "78")
tg = csv("results/tangram_heldout.csv")
reg("tangramTwentyone", col(tg, "tangram_fraction").mean(), "p0", "results/tangram_heldout.csv :: mean tangram_fraction x 100", "36")
reg("floorTwentyone", col(tg, "floor_fraction").mean(), "p0", "results/tangram_heldout.csv :: mean floor_fraction x 100", "-1")
# OT: hierarchical, alpha 0.1, epsilon 0.1, Delaunay-50, R2 divided by split-half ceiling of the same holdout
ot_b = csv("results/ot_composition.csv")
ot_r = csv("results/ot_composition_random.csv")
ot_s = csv("results/ot_shift_simvi_block_e100.csv")
nc = csv("results/noise_ceiling.csv").groupby("holdout")["splithalf_spearman_brown"].mean()
sc = csv("results/simvi_ceiling_e100.csv")
sc = sc[sc["latent"] == "s"].groupby("holdout")["splithalf_spearman_brown"].mean()


def ot_r2(d, metric="r2", graph="delaunay_50"):
    m = d[(d["metric"] == metric) & (d["method"] == "hier") & (d["alpha"] == 0.1) & (d["epsilon"] == 0.1) & (d["graph"] == graph)]
    if m.empty:
        raise KeyError("no OT rows")
    return m["value"].mean()


OT = "OT hier alpha 0.1 eps 0.1 mean R2 / split-half ceiling x 100 :: "
reg("otCompositionBlockTwentyone", ot_r2(ot_b) / nc["block"], "p0", "results/ot_composition.csv + noise_ceiling.csv :: " + OT + "composition, block")
reg("otCompositionRandomTwentyone", ot_r2(ot_r) / nc["random"], "p0", "results/ot_composition_random.csv + noise_ceiling.csv :: " + OT + "composition, random")
ot_sh = ot_s[(ot_s["metric"] == "r2_simvi_s") & (ot_s["method"] == "hier")]["value"].mean()
reg("otShiftBlockTwentyone", ot_sh / sc["block"], "p0", "results/ot_shift_simvi_block_e100.csv + simvi_ceiling_e100.csv :: " + OT + "SIMVI shift, block")

# ---- 4.2 gene sets and nuclear counts (SNU21)
G1 = "results/gene_sets_table.csv :: fraction_of_ceiling x 100 of "
allg = row(g1a, "gene_set", "all genes")["fraction_of_ceiling"]
state = row(g1a, "gene_set", "63 state genes")
reg("allGenesTwentyone", allg, "p0", G1 + "all genes", "85")
reg("stateGenesTwentyone", state["fraction_of_ceiling"], "p0", G1 + "63 state genes", "39")
reg("stateGenesRenormalizedTwentyone", row(g1a, "gene_set", "63 state genes, renorm")["fraction_of_ceiling"], "p0", G1 + "63 state genes renormalized", "33")
reg("markerGenesOnlyTwentyone", row(g1a, "gene_set", "neighbor-type marker")["fraction_of_ceiling"], "p0", G1 + "284 neighbor-type marker genes", "83")
reg("programsAllTwentyone", row(g1a, "gene_set", "response programs, all")["fraction_of_ceiling"], "p0", G1 + "response programs, all panel genes", "17")
reg("programsNotMarkerTwentyone", row(g1a, "gene_set", "response programs, not")["fraction_of_ceiling"], "p0", G1 + "response programs not another type's marker", "-8")
reg("stateShareOfSignalTwentyone", state["fraction_of_ceiling"] / allg, "p0", "results/gene_sets_table.csv :: 63 state genes / all genes x 100")
n1e = csv("results/nuclear_table.csv")


def nuc(genes, counts):
    m = n1e[(n1e["genes"] == genes) & (n1e["counts"] == counts)]
    if len(m) != 1:
        raise KeyError((genes, counts))
    return m["mean"].iloc[0]


N = "results/nuclear_table.csv :: mean x 100 of "
reg("nucleusAllGenesTwentyone", nuc("all 347 genes", "nucleus only"), "p0", N + "all 347 genes, nucleus only", "39")
reg("nucleusMarkerGenesTwentyone", nuc("284 neighbor-marker genes", "nucleus only"), "p0", N + "284 marker genes, nucleus only", "33")
reg("thinnedAllGenesTwentyone", nuc("all 347 genes", "whole cell thinned to nuclear depth"), "p0", N + "all 347 genes, whole cell thinned", "63")
reg("thinnedMarkerGenesTwentyone", nuc("284 neighbor-marker genes", "whole cell thinned to nuclear depth"), "p0", N + "284 marker genes, whole cell thinned", "58")
reg("nuclearShareOfThinnedTwentyone", nuc("all 347 genes", "nucleus only") / nuc("all 347 genes", "whole cell thinned to nuclear depth"), "p0", "results/nuclear_table.csv :: nucleus only / thinned, all 347 genes x 100")

# ---- 4.3 platform transfer and Table 1
dist = csv("results/scrna_distance.csv")
fl = csv("results/scrna_flags.csv")
D = "results/scrna_distance.csv :: mean over folds of w1_within_matched_subtypes, lam="
L = "results/scrna_flags.csv :: mean over folds of flag_scrna x 100, lam="
regp("distanceNone", mean_by(dist[dist.lam == 0], "patient", "w1_within_matched_subtypes"), "d2", D + "0 (no alignment)", "0.56 0.72 0.57 0.68")
regp("distanceMmd", mean_by(dist[dist.lam == 1], "patient", "w1_within_matched_subtypes"), "d2", D + "1 (MMD)", "0.53 0.64 0.45 0.54")
regp("flagNone", mean_by(fl[fl.lam == 0], "patient", "flag_scrna"), "p0", L + "0", "67 88 10 71")
regp("flagMmd", mean_by(fl[fl.lam == 1], "patient", "flag_scrna"), "p0", L + "1", "18 16 12 33")
reg("tangramDistanceTwentyone", col(csv("results/tangram_scrna.csv"), "w1_within_matched_subtypes").iloc[0], "d2", "results/tangram_scrna.csv :: w1_within_matched_subtypes", "0.75")
t3s = csv("results/population_context_scrna_table.csv").set_index("variant")
reg("distancePlainDmTwentyone", t3s.loc["plain DM", "SNU21"], "d2", "results/population_context_scrna_table.csv :: plain DM SNU21", "0.72")
reg("distancePlainDmThirtythree", t3s.loc["plain DM", "SNU33"], "d2", "results/population_context_scrna_table.csv :: plain DM SNU33", "0.68")
reg("distanceGraphSageHarmonyThirtythree", t3s.loc["c: GraphSAGE, Harmony graph", "SNU33"], "d2", "results/population_context_scrna_table.csv :: variant c SNU33", "0.84")

# ---- 4.5 and Table 3 (unseen patient)
t3 = csv("results/population_context_lopo_table.csv").set_index("variant")
T3 = "results/population_context_lopo_table.csv :: x 100 of "
for base, key, ex in [("neighborMeanFifteen", "a: neighbor mean, k = 15", "16 69 28 56"), ("neighborMeanFifty", "a: neighbor mean, k = 50", "17 69 29 57"),
                      ("graphSage", "b: GraphSAGE", "13 65 27 55"), ("graphSageHarmony", "c: GraphSAGE, Harmony graph", "15 65 29 56")]:
    regp(base, [t3.loc[key, p] for p in PAT], "p0", T3 + key, ex)
tw = csv("results/population_context_within_table.csv").set_index("variant")
gain = lambda key: [100 * (tw.loc[key, p] - tw.loc["plain DM", p]) for p in PAT]
TW = "results/population_context_within_table.csv :: points = 100 x (variant - plain DM) "
g_nm = gain("a: neighbor mean, k = 15") + gain("a: neighbor mean, k = 50")
reg("withinGainNeighborMeanMin", min(g_nm) / 100, "p0", TW + "min over patients and k in (15, 50)", "1")
reg("withinGainNeighborMeanMax", max(g_nm) / 100, "p0", TW + "max over patients and k in (15, 50)", "3")
reg("withinGainGraphSageMean", np.mean(gain("b: GraphSAGE")) / 100, "p1", TW + "mean over patients of GraphSAGE", None)
w = csv("results/population_context_within.csv")
pw = w.pivot_table(index=["patient", "repeat"], columns="variant", values="fraction")
reg("repeatsBeatPlainFifty", (pw["a50"] > pw["plain"]).sum(), "n", "results/population_context_within.csv :: repeats (patient x repeat) where a50 fraction > plain", "18")
reg("repeatsTotal", len(pw), "n", "results/population_context_within.csv :: patient x repeat pairs", "20")

# ---- 4.6 SEA-AD and other datasets
for tag, f in [("Tile", "seaad"), ("Layer", "seaad_layers")]:
    t = csv("results/%s_table.csv" % f, index_col=0)
    ex = {"Tile": "9 -10 75 -43", "Layer": "33 17 82 -6"}[tag].split()
    src = "results/%s_table.csv :: mean x 100 of " % f
    for nm, key, e in zip(["Within", "Lopo", "Context", "Floor"], ["within donor, DM", "leave one donor out, DM", "leave one donor out, DM + oracle context", "within donor, floor"], ex):
        reg("seaad%s%s" % (tag, nm), t.loc[key, "mean"], "p0", src + key, e)
    pdn = csv("results/%s_per_donor.csv" % f)
    loss = col(pdn, "within donor, DM") - col(pdn, "leave one donor out, DM")
    ps = "results/%s_per_donor.csv :: per donor (within DM - LODO DM) x 100, " % f
    reg("seaad%sLoss" % tag, loss.mean(), "p1" if tag == "Layer" else "p0", ps + "mean", "16.5" if tag == "Layer" else "19")
    reg("seaad%sLossMedian" % tag, loss.median(), "p0", ps + "median", "7" if tag == "Layer" else "8")
    reg("seaad%sDonorsOverFifteen" % tag, (loss > 0.15).sum(), "n", ps + "count of donors with loss > 15 points", "8" if tag == "Layer" else None)
reg("seaadDivergence", csv("results/seaad_verdict.csv", index_col=0).loc["js_bits", "0"], "d3", "results/seaad_verdict.csv :: js_bits", "0.045")
js = csv("results/ring_js_dataset_summary.csv").set_index("dataset")
J = "results/ring_js_dataset_summary.csv :: "
for nm, ds, ed, el in [("gbm", "GBM", "0.079", "38"), ("brain", "brain", "0.005", "-9"), ("lung", "nsclc", "0.164", "52")]:
    reg(nm + "Divergence", js.loc[ds, "mean JS between samples of different patients (bits)"], "d3", J + "mean JS between samples of different patients, " + ds, ed)
    reg(nm + "Loss", js.loc[ds, "LOPO_loss"], "p0", J + "LOPO_loss x 100, " + ds, el)

# ---- Next steps: first neuron run (5 of 27 donors)
nv = csv("results/cortex_neurons/seaad_neurons_verdict_first5.csv", index_col=0)["0"]
NV = "results/cortex_neurons/seaad_neurons_verdict_first5.csv :: "
reg("neuronFocal", float(nv["focal_neurons"]), "i", NV + "focal_neurons", "684,807")
reg("neuronLodoDonors", float(nv["n_lodo_donors"]), "n", NV + "n_lodo_donors", "5")
reg("neuronAllDonors", float(nv["n_within_donors"]), "n", NV + "n_within_donors", "27")
reg("neuronWithin", float(nv["within_all_donors"]), "p0", NV + "within_all_donors x 100", "30")
reg("neuronLossPoints", float(nv["loss_points"]) / 100, "p0", NV + "loss_points", "14")

# ====================================================================
# ---- Additions for the Results section (controls, learning curve, across patients, routes, datasets, assumptions)
# ====================================================================
import json
import re

# ---- A. Controls within patient (SNU21 unless stated)
rt = csv("results/ridge_baseline_table.csv").set_index("regime")
RT = "results/ridge_baseline_table.csv :: %s_fraction x 100, regime "
reg("dmBlockTwentyone", rt.loc["block", "dm_fraction"], "p0", RT % "dm" + "block", "85")
reg("dmRandomTwentyone", rt.loc["random", "dm_fraction"], "p0", RT % "dm" + "random", "91")
reg("ridgeRandomTwentyone", rt.loc["random", "ridge_fraction"], "p0", RT % "ridge" + "random", "84")
reg("knnRandomTwentyone", rt.loc["random", "knn_fraction"], "p0", RT % "knn" + "random", "84")
pl = csv("results/placebo_snu21.csv")
pl = pl[pl["target"] == "composition"].groupby("regime")["fraction_true"].mean()
PL = "results/placebo_snu21.csv :: composition target, encoder retrained on targets permuted across cells, mean fraction_true x 100, "
reg("placeboBlockTwentyone", pl["block"], "p0", PL + "block", "-11")
reg("placeboRandomTwentyone", pl["random"], "p0", PL + "random", "-4")
# depth control: held-out Xenium flag rate under binomial thinning (STEP7 section 6b; hidden space, no domain term, repeats 0 to 2)
DEPTH = [("flagDepthNative", "all_native", "native depth"), ("flagDepthMatchedSnuThirtythree", "all_thin_snu33", "SNU18/21/25 thinned to SNU33 median depth"),
         ("flagDepthHundred", "all_thin_100", "all thinned to at most 100 counts"), ("flagDepthSixty", "all_thin_60", "all thinned to at most 60 counts"),
         ("flagDepthScrnaLevel", "all_thin_scrna", "each patient thinned to its scRNA detection level"),
         ("flagDepthTestOnlyHundredFortyFive", "all_testonly_145", "test cells only thinned to 145"), ("flagDepthTestOnlySixty", "all_testonly_60", "test cells only thinned to 60")]
for nm, f, desc in DEPTH:
    d = csv("results/conformal_%s.csv" % f)
    d = d[(d["variant"] == "none") & (d["space"] == "hidden") & (d["repeat"] < 3)]
    regp(nm, mean_by(d, "test_patient", "flagged_xenium_test"), "p0", "results/conformal_%s.csv :: flagged_xenium_test x 100, variant none, space hidden, repeats 0-2, %s" % (f, desc))
# held-out sections: SNU25, train on S34, test on S1, S2, S5 (all 347 genes), fraction of each test section's ceiling
hs = csv("results/heldout_sections_S34_all.csv").groupby(["test", "method"])["fraction"].mean()
HS = "results/heldout_sections_S34_all.csv :: SNU25 train S34, mean fraction x 100 of "
for sec_, suf in [("S1", "One"), ("S2", "Two"), ("S5", "Five")]:
    ex = {"S1": ("60", "31", "22", "-11"), "S2": ("67", "6", "-12", "-50"), "S5": ("41", "-24", "-43", "-72")}[sec_]
    for nm, meth, e in zip(["sectionMlp", "sectionKnn", "sectionOt", "sectionFloor"], ["MLP encoder", "kNN regression (Harmony space)", "OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)", "cell-type-only"], ex):
        reg(nm + suf, hs.loc[(sec_, meth)], "p0", HS + meth + ", test " + sec_, e)
# DM vs multinomial vs squared error (M1)
m1 = csv("results/multinomial_head_table.csv").set_index(["regime", "n"])
for regime in ["block", "random"]:
    for n_, ns_ in [("1000", "Thousand"), ("all", "All")]:
        for nm, c in [("headMse", "mlp_fraction"), ("headMultinomial", "multinomial_fraction"), ("headDm", "dm_fraction")]:
            ex = {("block", "1000"): ("48", "57", "64")}.get((regime, n_))
            e = None if ex is None else dict(zip(["headMse", "headMultinomial", "headDm"], ex))[nm]
            reg("%s%s%s" % (nm, regime.capitalize(), ns_), m1.loc[(regime, n_), c], "p0", "results/multinomial_head_table.csv :: %s x 100, %s holdout, n = %s" % (c, regime, n_), e)

# ---- B. Learning curve and the unpaired formulations (step9, SNU21, block holdout)
lc = csv("results/learning_curve.csv")
lc["grid"] = lc["n"].where(lc["n"] <= 20000, 99999)  # the five "all training cells" rows have n of about 26,000 (fold sizes)
LC = "results/learning_curve.csv :: mean over the five block folds of fraction x 100, "
GRID = [(50, "Fifty"), (200, "TwoHundred"), (1000, "Thousand"), (5000, "FiveThousand"), (20000, "TwentyThousand"), (99999, "All")]
lcp = lc[(lc["method"] == "paired") & (lc["lam"] == 0)].groupby("grid")["fraction"]
for (g, nm), e in zip(GRID, ["18", "32", "48", "66", "79", "80"]):
    reg("lcPaired" + nm, lcp.mean()[g], "p0", LC + "paired model, n = %s" % ("all training cells" if g == 99999 else g), e)
lcs = lc[lc["method"] == "semi"].groupby("grid")["fraction"].mean()
for (g, nm), e in zip(GRID[:5], ["18", "32", "44", "62", "77"]):
    reg("lcSemi" + nm, lcs[g], "p0", LC + "paired + joint MMD on the unpaired rest (semi, lam chosen), n = %s" % g, e)
j91 = csv("results/joint_training.csv")
j91 = j91[j91["variant"] == "pca"].groupby("regime")[["fraction", "fraction_rescaled_upper_bound"]].mean()
J91 = "results/joint_training.csv :: variant pca (x = 50 PCs), mean over five repeats x 100 of "
reg("unpairedRawBlock", j91.loc["block", "fraction"], "p0", J91 + "fraction, block", "-38")
reg("unpairedRawRandom", j91.loc["random", "fraction"], "p0", J91 + "fraction, random", "-19")
reg("unpairedBoundBlock", j91.loc["block", "fraction_rescaled_upper_bound"], "p0", J91 + "fraction_rescaled_upper_bound (oracle rescaling), block", "44")
reg("unpairedBoundRandom", j91.loc["random", "fraction_rescaled_upper_bound"], "p0", J91 + "fraction_rescaled_upper_bound (oracle rescaling), random", "48")
j91b = csv("results/stochastic_pairing.csv").groupby("regime")[["fraction", "fraction_rescaled_upper_bound"]].mean()
J91B = "results/stochastic_pairing.csv :: mean over five repeats x 100 of "
reg("unpairedStochasticBlock", j91b.loc["block", "fraction"], "p0", J91B + "fraction, block", "-26")
reg("unpairedStochasticRandom", j91b.loc["random", "fraction"], "p0", J91B + "fraction, random", "-11")
reg("unpairedStochasticBoundBlock", j91b.loc["block", "fraction_rescaled_upper_bound"], "p0", J91B + "fraction_rescaled_upper_bound, block", "46")
cal = csv("results/pairing_calibration.csv")
cal = cal[cal["kind"] == "calibrated_200_paired"].groupby("regime")["fraction"].mean()
C91 = "results/pairing_calibration.csv :: calibrated_200_paired, mean of 10 draws x 5 repeats, fraction x 100, "
reg("calibratedTwoHundredBlock", cal["block"], "p0", C91 + "block", "31")
reg("calibratedTwoHundredRandom", cal["random"], "p0", C91 + "random", "45")
# paired cells at which the paired curve reaches the unpaired bound: log-linear interpolation between grid points of the paired mean curve
curve = lcp.mean().drop(99999)
bound = j91.loc["block", "fraction_rescaled_upper_bound"]
below = curve[curve < bound].index.max()
above = curve[curve >= bound].index.min()
frac_ = (bound - curve[below]) / (curve[above] - curve[below])
reg("pairedMatchesBoundCells", 10 ** (np.log10(below) + frac_ * (np.log10(above) - np.log10(below))), "i",
    "results/learning_curve.csv + results/joint_training.csv :: n at which the paired mean curve crosses the unpaired oracle-rescaling bound (block), log-linear interpolation between n = %d and %d" % (below, above))

# ---- C. Across patients: separability, simple baselines, leaked G0, closest vs farthest, loss
ps = csv("results/patient_similarity.csv").set_index("held_out")
PS = "results/patient_similarity.csv :: "
regp("silhouettePatient", [ps.loc[p, "silhouette_by_patient"] for p in PAT], "d2", PS + "silhouette_by_patient")
regp("domainAucPcs", [ps.loc[p, "domain_AUC_PCs"] for p in PAT], "d3", PS + "domain_AUC_PCs (patient classifier on expression PCs)")
regp("domainAucHidden", [ps.loc[p, "domain_AUC_DM_hidden"] for p in PAT], "d3", PS + "domain_AUC_DM_hidden (patient classifier on DM hidden features)")
regp("expressionDistance", [ps.loc[p, "centroid_distance_to_pooled_training"] for p in PAT], "d2", PS + "centroid_distance_to_pooled_training (held-out patient centroid to pooled training centroid)")
regp("expressionDistanceMean", [ps.loc[p, "mean_distance_to_each_training_centroid"] for p in PAT], "d2", PS + "mean_distance_to_each_training_centroid")
regp("patientMmd", [ps.loc[p, "MMD"] for p in PAT], "d2", PS + "MMD to pooled training")
reg("domainAucPcsMin", ps["domain_AUC_PCs"].min(), "d3", PS + "min over patients of domain_AUC_PCs")
reg("domainAucPcsMax", ps["domain_AUC_PCs"].max(), "d3", PS + "max over patients of domain_AUC_PCs")
inv = csv("results/inverted_model_table.csv")
inv = inv[inv["model"] == "ridge x to c (direct)"].pivot(index="patient", columns="setting", values="fraction")
IV = "results/inverted_model_table.csv :: 'ridge x to c (direct)' fraction x 100, "
regp("ridgeLopo", [inv.loc[p, "leave one patient out"] for p in PAT], "p0", IV + "leave one patient out", "14 50 32 43")
regp("ridgeWithin", [inv.loc[p, "within patient (block)"] for p in PAT], "p0", IV + "within patient (block)", "73 75 73 63")
se = csv("results/subtype_embedding_table.csv").set_index(["setting", "patient"])
SE = "results/subtype_embedding_table.csv :: fraction with subtype embedding x 100, "
regp("embedLopo", [se.loc[("leave one patient out", p), "fraction with subtype embedding"] for p in PAT], "p0", SE + "leave one patient out")
regp("embedWithin", [se.loc[("within patient", p), "fraction with subtype embedding"] for p in PAT], "p0", SE + "within patient")
r1 = csv("results/lopo.csv").groupby(["model", "unseen"])["fraction"].mean()
R1 = "results/lopo.csv :: mean over repeats of fraction x 100, "
regp("knnLopo", [r1.loc[("kNN, leave-one-patient-out", p)] for p in PAT], "p0", R1 + "kNN, leave-one-patient-out")
regp("floorLopo", [r1.loc[("subtype mean, leave-one-patient-out", p)] for p in PAT], "p0", R1 + "subtype mean, leave-one-patient-out")
g0 = csv("results/context_oracle_table.csv")
g0 = g0[g0["variant"] == "regional + frequencies (the G0 test)"].set_index("unseen")
regp("ctxLeakedGlobal", [g0.loc[p, "lopo"] for p in PAT], "p0", "results/context_oracle_table.csv :: lopo x 100 of 'regional + frequencies (the G0 test)', leaked version (100 um region contained the neighbors)", "82 105 92 80")
regp("ctxLeakedGlobalWithin", [g0.loc[p, "within"] for p in PAT], "p0", "results/context_oracle_table.csv :: within x 100 of 'regional + frequencies (the G0 test)', leaked version", "94 110 117 91")
regp("lossPoints", [100 * (w_ - l_) for w_, l_ in zip(within, lopo)], "n", S10 + "points of ceiling lost on a new patient = 100 x (R1 within - R1 LOPO)", "60 22 49 22")
reg("lossPointsMin", min(100 * (w_ - l_) for w_, l_ in zip(within, lopo)), "n", S10 + "min over patients of (within - LOPO) x 100", "22")
reg("lossPointsMax", max(100 * (w_ - l_) for w_, l_ in zip(within, lopo)), "n", S10 + "max over patients of (within - LOPO) x 100", "60")
regp("gainTrueContext", [100 * (c_ - l_) for c_, l_ in zip(s10row("G0b"), lopo)], "n", S10 + "points gained by true-label rings = 100 x (G0b - R1 LOPO)")
cv = csv("results/closest_vs_farthest_patient.csv").set_index("role")
CV = "results/closest_vs_farthest_patient.csv :: "
for tag, role in [("closest", "most similar to the others"), ("farthest", "least similar to the others")]:
    reg(tag + "Distance", cv.loc[role, "centroid_distance_to_pooled_training"], "d2", CV + "centroid_distance_to_pooled_training, " + role)
    reg(tag + "Mmd", cv.loc[role, "MMD"], "d2", CV + "MMD, " + role)
    reg(tag + "Auc", cv.loc[role, "domain_AUC_PCs"], "d3", CV + "domain_AUC_PCs, " + role)
    reg(tag + "Within", cv.loc[role, "within_patient_DM"], "p0", CV + "within_patient_DM x 100, " + role)
    reg(tag + "Lopo", cv.loc[role, "LOPO_DM"], "p0", CV + "LOPO_DM x 100, " + role, {"closest": "63", "farthest": "17"}[tag])
    reg(tag + "Context", cv.loc[role, "LOPO_DM_with_true_label_context"], "p0", CV + "LOPO_DM_with_true_label_context x 100, " + role, {"closest": "90", "farthest": "55"}[tag])

# ---- D. Label-free routes on an unseen patient (one row per route, one column per patient; the rows already registered are dmLopo, ctx*, tumorLevel)
ROUTES = [("routeCouplingGcnBest", "G1", "G1 best of four (coupling or GCN, balanced or unbalanced)"),
          ("routeAffinityTruePi", "G4 affinity", "G4 affinity-availability, true pi"),
          ("routeEnvironmentPredicted", "H1 predicted", "H1 predicted environmental axes"),
          ("routeQuantileTraining", "H3 (a)", "H3 (a) predicted rings quantile-mapped to the training distribution"),
          ("routeQuantileTrue", "H3 (b)", "H3 (b) predicted rings mapped to the unseen patient's true distribution"),
          ("routeHierarchical", "H4 hierarchical", "H4 hierarchical DM (population prior)"),
          ("routeHierarchicalShift", "H4b", "H4b hierarchical DM, patient shift on the mean")]
for nm, key, desc in ROUTES:
    regp(nm, s10row(key), "p0", S10 + desc + " x 100")
# Tangram-style mapping exists for SNU21 only (within patient, held-out tiles); no leave-one-patient-out run exists
# ---- E. Other datasets: within dataset, leave one sample out, LOSO with true-label context
rj = csv("results/ring_js_dataset_summary.csv").set_index("dataset")
RJ = "results/ring_js_dataset_summary.csv :: "
gp = csv("results/gbm_per_patient.csv")
reg("gbmWithin", rj.loc["GBM", "within_slide_DM"], "p0", RJ + "within_slide_DM x 100, GBM (mean of 4 patients)", "79")
reg("gbmLopo", rj.loc["GBM", "LOPO_DM"], "p0", RJ + "LOPO_DM x 100, GBM (mean of 4 patients)", "41")
reg("gbmContext", col(gp, "LOPO DM + oracle context").mean(), "p0", "results/gbm_per_patient.csv :: mean over 4 patients of LOPO DM + oracle context x 100 (G0d with all labels, not the G0b run of ctxTrue)", "71")
nsp = csv("results/nsclc_pooled_table.csv")
reg("lungWithin", rj.loc["nsclc", "within_slide_DM"], "p0", RJ + "within_slide_DM x 100, nsclc (mean over 5 patients' within-slide means)", "33")
reg("lungLopo", rj.loc["nsclc", "LOPO_DM"], "p0", RJ + "LOPO_DM x 100, nsclc (mean of 5 patients)", "-19")
reg("lungContext", col(nsp, "LOPO DM + oracle context").mean(), "p0", "results/nsclc_pooled_table.csv :: mean over 5 patients of LOPO DM + oracle context x 100", "42")
bp = csv("results/brain_pooled_table.csv")
reg("brainWithin", rj.loc["brain", "within_slide_DM"], "p0", RJ + "within_slide_DM x 100, brain (mean of 2 animals)", "30")
reg("brainLopo", rj.loc["brain", "LOPO_DM"], "p0", RJ + "LOPO_DM x 100, brain (mean of 2 animals)", "40")
reg("brainContext", col(bp, "LOPO DM + oracle context").mean(), "p0", "results/brain_pooled_table.csv :: mean over 2 animals of LOPO DM + oracle context x 100", "62")
bw = csv("results/breast_within.csv")
BW = "results/breast_within.csv :: mean over 5 repeats of fraction x 100, "
bm = bw.groupby("model")["fraction"].mean()
reg("breastWithin", bm["DM head"], "p0", BW + "DM head", "64")
reg("breastRidge", bm["ridge"], "p0", BW + "ridge", "55")
reg("breastKnn", bm["kNN regression"], "p0", BW + "kNN regression", "55")
reg("breastFloor", bm["subtype-mean floor"], "p0", BW + "subtype-mean floor", "2")
dmb = bw[bw["model"] == "DM head"]
reg("breastCeiling", (dmb["r2"] / dmb["fraction"]).mean(), "d2", "results/breast_within.csv :: mean over repeats of r2 / fraction, DM head (the split-half ceiling)", "0.55")
reg("breastWithinMin", dmb["fraction"].min(), "p0", BW + "DM head, minimum over repeats", "60")
reg("breastWithinMax", dmb["fraction"].max(), "p0", BW + "DM head, maximum over repeats", "67")
bd = csv("results/breast_scffpe_distance.csv").set_index("model")
BD = "results/breast_scffpe_distance.csv :: w1_within_matched_subtypes of "
reg("breastDistanceAligned", bd.loc["DM head, MMD lambda = 1", "w1_within_matched_subtypes"], "d3", BD + "DM head with MMD lambda = 1", "0.338")
reg("breastDistanceNone", bd.loc["DM head, MMD lambda = 0", "w1_within_matched_subtypes"], "d3", BD + "DM head, MMD lambda = 0", "0.387")
bf = csv("results/breast_scffpe_flags.csv").groupby("lam")[["flag_scffpe", "flag_heldout_xenium"]].mean()
BF = "results/breast_scffpe_flags.csv :: mean over 5 repeats x 100 of "
reg("breastFlagAligned", bf.loc[1.0, "flag_scffpe"], "p0", BF + "flag_scffpe, lam = 1", "17")
reg("breastFlagNone", bf.loc[0.0, "flag_scffpe"], "p0", BF + "flag_scffpe, lam = 0", "35")
reg("breastFlagXenium", bf.loc[1.0, "flag_heldout_xenium"], "p0", BF + "flag_heldout_xenium, lam = 1", "10")
reg("breastGenes", csv("results/predictability_diagnostic.csv").set_index("dataset").loc["breast (Xenium Rep1)", "panel_genes"], "n", "results/predictability_diagnostic.csv :: panel_genes breast", "313")
reg("seaadVerdictLoss", csv("results/seaad_verdict.csv", index_col=0).loc["loss_points", "0"], "n", "results/seaad_verdict.csv :: loss_points (first holdout, already in points)", "19")

# ---- F. Assumption checks (Sections 4.2 and 5)
b1 = csv("results/dispersion.csv")
DB = "results/dispersion.csv :: variance_ratio of "
a_ = b1[b1["test"] == "A within subtype"]["variance_ratio"]
a2_ = b1[b1["test"].str.startswith("A2")]["variance_ratio"]
b_ = b1[b1["test"].str.startswith("B")]["variance_ratio"]
reg("dispersionSubtypeMin", a_.min(), "d2", DB + "'A within subtype', min over 4 patients", "1.35")
reg("dispersionSubtypeMax", a_.max(), "d2", DB + "'A within subtype', max over 4 patients", "1.99")
reg("dispersionNonOverlapMin", a2_.min(), "d2", DB + "'A2 within subtype, non-overlapping neighborhoods', min", "1.41")
reg("dispersionNonOverlapMax", a2_.max(), "d2", DB + "'A2 within subtype, non-overlapping neighborhoods', max", "2.35")
reg("dispersionModelMin", b_.min(), "d2", DB + "'B around the DM prediction (held out)', min", "1.12")
reg("dispersionModelMax", b_.max(), "d2", DB + "'B around the DM prediction (held out)', max", "1.38")
reg("dispersionP", col(b1, "p_value").max(), "d3", "results/dispersion.csv :: largest p_value of the 12 tests (floor of a 500-draw simulation)", "0.002")
reg("dispersionSimulatedMax", col(b1, "simulated_ratio_max").max(), "d2", "results/dispersion.csv :: largest simulated multinomial variance ratio over all 12 tests", "1.04")
cd = csv("results/ceiling_resampling_table.csv")
reg("ceilingResamplingGapMin", col(cd, "difference").min(), "d2", "results/ceiling_resampling_table.csv :: min over patients of (resampling - split_half)", "0.02")
reg("ceilingResamplingGapMax", col(cd, "difference").max(), "d2", "results/ceiling_resampling_table.csv :: max over patients of (resampling - split_half)", "0.03")
c1d = csv("results/ceiling_resampling.csv")
reg("ceilingEstimatorCorrelation", np.corrcoef(c1d["split_half"], c1d["resampling"])[0, 1], "d3", "results/ceiling_resampling.csv :: Pearson correlation of split_half and resampling over the 20 patient x repeat rows", "1.000")
nb = json.load(open(os.path.join(ROOT, "notebooks", "09_assumption_checks.ipynb")))
nb_out = " ".join("".join(o.get("text", [])) if isinstance(o.get("text", ""), list) else str(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
mshare = re.search(r"median nuclear share ([0-9.]+)", nb_out)
reg("nuclearShareTranscripts", float(mshare.group(1)), "p0", "notebooks/09_assumption_checks.ipynb :: printed output 'median nuclear share' (per-cell median share of transcripts overlapping the nucleus) x 100 (no CSV holds it)", "19")
dg = csv("results/delaunay_checks.csv")
dg = dg[dg["check"] == "1 degree at 50 um"].set_index("row")["value"]
deg12 = [sum(float(x) for x in re.findall(r"degree [12]: \d+ \(([0-9.]+)%\)", dg[p])) / 100 for p in PAT]
regp("degreeOneTwoShare", deg12, "p1", "results/delaunay_checks.csv :: share of cells with Delaunay degree 1 plus degree 2 at 50 um, x 100", "0.4 1.2 0.5 0.1")
reg("degreeOneTwoMin", min(deg12), "p1", "results/delaunay_checks.csv :: min over patients of degree 1 plus 2 share x 100", "0.1")
reg("degreeOneTwoMax", max(deg12), "p1", "results/delaunay_checks.csv :: max over patients of degree 1 plus 2 share x 100", "1.2")
reg("degreeZeroCells", sum(int(re.search(r"degree 0: (\d+)", dg[p]).group(1)) for p in PAT), "n", "results/delaunay_checks.csv :: cells with degree 0 at 50 um, summed over the 4 patients", "0")

def xpath(p):
    q = os.path.join(ROOT, p)
    if not os.path.isfile(q):
        raise FileNotFoundError(q)
    return q


EXTRA, GROUP = set(), {}
DC = "design constant (fixed in the code of niche/ and the notebooks/)"


def xreg(group, name, value, src):
    # extra macros: value prints as given (LaTeX allowed), not passed through F
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError("macro name must be letters only: " + name)
    if name in MACROS:
        raise ValueError("duplicate macro " + name)
    MACROS[name] = (str(value), src)
    EXTRA.add(name)
    GROUP[name] = group


def xconst(name, value, where, group="design constants"):
    xreg(group, name, value, "%s :: %s" % (DC, where))


def xI(x):
    return "{:,}".format(int(round(float(x))))


def xN(x):
    return "%d" % int(round(float(x)))


import sys
import yaml

# ---- 1. patient and section labels
cp = csv("results/scrna_counterpart.csv")
assert list(cp["patient"]) == PAT, list(cp["patient"])
for s, p in zip(SUF, PAT):
    xreg("labels", "patient" + s, p, "results/scrna_counterpart.csv :: patient column, in the order of report_numbers.py PAT")
cfg = yaml.safe_load(open(xpath("config.yaml")))
secs = cfg["data"]["sections"]
CFG = "config.yaml :: "
for key, name in [("S1", "One"), ("S2", "Two"), ("S5", "Five"), ("S34", "Thirtyfour")]:
    if key not in secs:
        raise KeyError(key)
    assert secs[key]["patient"] == "SNU25", key
    xreg("labels", "section%sLabel" % name, secs[key]["sample"], CFG + "data.sections.%s.sample (section of SNU25)" % key)

# ---- 2. design constants
diag = csv("results/predictability_diagnostic.csv").set_index("dataset")
xreg("design constants", "nTypes", xN(diag.loc["GBM (Xenium)", "n_types"]), "results/predictability_diagnostic.csv :: n_types of GBM (Xenium)")
xreg("design constants", "edgeCapUm", xN(cfg["graph"]["long_edge_um"]), CFG + "graph.long_edge_um (= delaunay_50 default setting)")
xconst("ringInnerUm", 50, "niche/context.py rings(), r_in=50, r_mid=100, r_out=200; the code uses an annulus within 100 um plus a ring 100-200 um, the text says 50 to 100")
xconst("ringMidUm", 100, "niche/context.py rings(), r_mid=100")
xconst("ringOuterUm", 200, "niche/context.py rings(), r_out=200")
h = cfg["step4"]["holdout"]
xreg("design constants", "gridSize", xN(h["grid"]), CFG + "step4.holdout.grid")
xreg("design constants", "holdoutPercent", xN(100 * h["fraction"]), CFG + "step4.holdout.fraction x 100")
xreg("design constants", "nRepeats", xN(h["repeats"]), CFG + "step4.holdout.repeats")
xconst("hiddenOne", 256, "niche/model.py make_head, first hidden layer")
xconst("hiddenTwo", 128, "niche/model.py make_head, second hidden layer")
xconst("dropoutRate", "0.1", "niche/model.py make_head, nn.Dropout(0.1)")
xconst("learningRate", r"\ensuremath{5\times10^{-4}}", "niche/model.py train_dm, lr=5e-4")
xconst("weightDecay", r"\ensuremath{10^{-4}}", "niche/model.py train_dm, weight_decay=1e-4")
xconst("batchSize", 128, "niche/model.py train_dm, rng.choice(fit, 128)")
xconst("flagPercentile", 10, "notebooks/06_context.ipynb, np.percentile(own_v0, 10) on validation cells")
xconst("simDraws", 500, "notebooks/09_assumption_checks.ipynb, nsim = 500")
lc = csv("results/learning_curve.csv")
xsizes = sorted(set(lc["n"]))
XGRID = [(50, "Fifty"), (200, "TwoHundred"), (1000, "Thousand"), (5000, "FiveThousand"), (20000, "TwentyThousand")]
for n, w in XGRID:
    if n not in xsizes:
        raise ValueError("learning-curve size %d not in CSV: %s" % (n, xsizes))
    xreg("design constants", "trainSize" + w, xN(n), "results/learning_curve.csv :: values of column n")
xconst("calibrationCells", 200, "notebooks/04_paired_cells.ipynb, calibrated_200_paired (n_paired=200)")
xconst("surveyPercentTen", 10, "notebooks/06_context.ipynb, RATES = [1.0, 0.10, 0.03, 0.01]")
xconst("surveyPercentThree", 3, "notebooks/06_context.ipynb, RATES")
xconst("surveyPercentOne", 1, "notebooks/06_context.ipynb, RATES")
xconst("kNeighborsFifteen", 15, "niche/graph.py knn_adjacency, k=15")
xconst("kNeighborsFifty", 50, "notebooks/07_population_graph.ipynb (neighbor-mean variant, k = 50)")
gs = json.load(open(xpath("results/gene_sets.json")))
xreg("design constants", "stateGeneCount", xN(len(gs["state63"])), "results/gene_sets.json :: length of state63")
pred = open(xpath("docs/PREREGISTRATION_SEAAD.md")).read()
m = re.search(r"within (\d+) points", pred)
if not m:
    raise ValueError("threshold line not found in PREREGISTRATION_SEAAD.md")
xreg("design constants", "preregLossPoints", m.group(1), "docs/PREREGISTRATION_SEAAD.md :: 'Holds' threshold line (within N points)")
xconst("logScale", r"\ensuremath{10^{4}}", "niche/data.py, normalize_total(target_sum=1e4), counts per 10,000 before log1p")
tm = json.load(open(xpath("results/dm_baseline_time.json")))
xreg("design constants", "fitSeconds", xN(tm["dm_train_seconds_fold0"]), "results/dm_baseline_time.json :: dm_train_seconds_fold0, rounded")
xconst("nSplits", 20, "niche/ceiling.py split-half ceiling, nsplit: int = 20")

# ---- 3. dataset table
XD = "datasets"
xreg(XD, "gbmPatients", xN(len({v["patient"] for v in secs.values()})), CFG + "distinct patient over data.sections")
xreg(XD, "gbmSections", xN(len(secs)), CFG + "number of data.sections")
ns = csv("results/nsclc_section_info.csv")
xreg(XD, "lungSections", xN(len(ns)), "results/nsclc_section_info.csv :: row count")
xreg(XD, "lungFocalCells", xI(ns["n_focal"].sum()), "results/nsclc_section_info.csv :: sum n_focal")
bs = csv("results/brain_section_info.csv")
xreg(XD, "brainAnimals", xN(bs["animal"].nunique()), "results/brain_section_info.csv :: distinct animal")
xreg(XD, "brainSections", xN(len(bs)), "results/brain_section_info.csv :: row count")
xreg(XD, "brainFocalCells", xI(bs["n_focal"].sum()), "results/brain_section_info.csv :: sum n_focal")
br = csv("results/breast_section_info.csv")
xreg(XD, "breastSections", xN(len(br)), "results/breast_section_info.csv :: row count")
xreg(XD, "breastFocalCells", xI(br["n_focal"].sum()), "results/breast_section_info.csv :: sum n_focal")


def xnb_out(p):
    nb = json.load(open(xpath(p)))
    return " ".join("".join(o["text"]) if isinstance(o.get("text"), list) else str(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))


bo = xnb_out("notebooks/08_external_datasets.ipynb")
a = re.search(r"scFFPE cells \(>= 2,000 UMI\): (\d+)", bo)
b = re.search(r"scFFPE myeloid cells selected .*?: (\d+);", bo)
if not (a and b):
    raise ValueError("scFFPE counts not found in 08_external_datasets.ipynb output")
xreg(XD, "breastScffpeCells", xI(a.group(1)), "notebooks/08_external_datasets.ipynb :: printed output 'scFFPE cells (>= 2,000 UMI)' (barcodes with at least 2,000 UMIs; no CSV holds it)")
xreg(XD, "breastScffpeMyeloid", xI(b.group(1)), "notebooks/08_external_datasets.ipynb :: printed output 'scFFPE myeloid cells selected' (label transfer, at least 60% myeloid neighbors; no CSV holds it)")
so = xnb_out("notebooks/08_external_datasets.ipynb")
g = re.search(r"cells \d+ genes (\d+) types \[[^\]]*\] \| unlabelled", so)  # the SEA-AD line; the merged notebook also prints the mouse-brain line
if not g:
    raise ValueError("SEA-AD gene count not found in 08_external_datasets.ipynb output")
xreg(XD, "seaadGenes", xN(g.group(1)), "notebooks/08_external_datasets.ipynb :: printed output 'cells ... genes ... types' of the SEA-AD section (no CSV holds it)")

# totals over the four patients, from the macros that report_numbers.py wrote
_nums = {k: v[0] for k, v in MACROS.items()}
for _name, _stem in (("gbmFocalCells", "myeloidCells"), ("gbmScrnaCells", "scrnaCells")):
    _tot = sum(int(_nums[_stem + s].replace(",", "")) for s in ("Eighteen", "Twentyone", "Twentyfive", "Thirtythree"))
    xreg(XD, _name, "{:,}".format(_tot), "sum of \\%sEighteen..Thirtythree (results/delaunay_checks.csv; results/scrna_counterpart.csv)" % _stem)

# derived gaps used in the Discussion
_loss = float(_nums["seaadLayerLoss"]); _thr = float(MACROS["preregLossPoints"][0])
xreg(XD, "seaadLayerOverThreshold", "{:.1f}".format(_loss - _thr), "seaadLayerLoss minus preregLossPoints (results/seaad_layers_per_donor.csv; PREREGISTRATION_SEAAD.md)")
for _s, _n in (("Twentyone", "SNU21"), ("Thirtythree", "SNU33")):
    xreg(XD, "popGainLopo" + _s, str(int(_nums["neighborMeanFifty" + _s]) - int(_nums["dmLopo" + _s])), "neighborMeanFifty%s minus dmLopo%s (results/population_context_lopo_table.csv; results/context_summary.csv)" % (_s, _s))

xreg(XD, "seaadLayerDonorsWithin", str(int(_nums["seaadDonors"]) - int(_nums["seaadLayerDonorsOverFifteen"])), "seaadDonors minus seaadLayerDonorsOverFifteen (results/seaad_layers_per_donor.csv)")
_fl = csv("results/flow_vs_mlp.csv")
_fl = _fl[(_fl["regime"] == "block") & (_fl["n"].astype(str) == "all")]
xreg(XD, "flowBlockAll", str(int(round(100 * _fl["flow_fraction"].mean()))), "results/flow_vs_mlp.csv :: normalizing flow on compositions, block holdout, all cells, mean flow_fraction x 100")


# ---- write outputs
names = sorted(MACROS)
with open(os.path.join(HERE, "numbers.tex"), "w") as f:
    f.write("% generated by report_numbers.py; do not edit\n")
    for n in names:
        v = MACROS[n][0] if n in EXTRA else MACROS[n][0].replace("-", "\\ensuremath{-}")
        f.write("\\newcommand{\\%s}{%s}\n" % (n, v))
with open(os.path.join(HERE, "macro_map.txt"), "w") as f:
    for n in names:
        f.write("\\%s = %s | %s\n" % (n, MACROS[n][0], MACROS[n][1]))

UNTRACED = [
    "SEA-AD gene count (140): only in the text of the removed step 11 report, no CSV",
    "preregistered thresholds (15 points; the 0.079 bits is traced as gbmDivergence): in the removed PREDICTION_item2.md (git history) only",
    "design constants without a result CSV: 11 neighbor types, 50 um cap, survey fractions 10%/3%/1%, k = 15/50",
    "Abstract and 4.4 'labels for 10% recover most of the gain' (no number printed)",
]
print("%d macros written (%d from extra constants and counts)" % (len(MACROS), len(EXTRA)))
print("mismatches vs FINAL_REPORT.md: %d" % len(MISMATCH))
for m in MISMATCH:
    print("  MISMATCH", m)
print("untraced:")
for u in UNTRACED:
    print("  -", u)
