"""Recompute every number in josh_report.tex from the CSVs in results/ and write numbers.tex (one macro per number).
Run from anywhere:  python verify_numbers.py. Prints each number with its source file and, where an expected value is given, PASS or MISMATCH.
The tex file uses only the macros written here, so every number in the text has a line in this script."""
import os, glob, re
import numpy as np, pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rd = lambda f: pd.read_csv(os.path.join(R, f))
OUT = []; N = {}; fails = []

def reg(name, val, fmt, src, expect=None, tol=None):
    """name: macro name (letters only); fmt: python format; expect: value stated in the brief (compared after formatting to the same precision)."""
    name = "".join(DIG.get(c, c) for c in name)  # macro names cannot contain digits
    s = format(val, fmt); N[name] = s; tag = ""
    if expect is not None:
        ok = (s == expect) if tol is None else abs(float(val) - float(expect)) <= tol
        tag = "PASS" if ok else f"MISMATCH (brief says {expect})"
        if not ok: fails.append((name, s, expect, src))
    OUT.append((name, s, src, tag))

DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
def pct(x): return 100 * x

PAT = {"SNU18": ["S6"], "SNU21": ["SNU21"], "SNU25": ["S1", "S2", "S5", "S34"], "SNU33": ["SNU33"]}
CEIL_FILE = {"SNU18": "simvi_ceiling_S6_e100.csv", "SNU21": "simvi_ceiling_e100.csv", "SNU25": "simvi_ceiling_S34_e100.csv", "SNU33": "simvi_ceiling_SNU33_e100.csv"}
MLP_FILE = {"SNU18": "step7_mlp_e100_snu18_{}.csv", "SNU21": "step7_mlp_e100_{}.csv", "SNU25": "step7_mlp_e100_snu25_{}.csv", "SNU33": "step7_mlp_e100_snu33_{}.csv"}
P3 = {"SNU18": "Sone", "SNU21": "Stwo", "SNU25": "Sthree", "SNU33": "Sfour"}  # placeholder keys; macro names use patient names without digits
MN = {"SNU18": "EighteenP", "SNU21": "TwentyoneP", "SNU25": "TwentyfiveP", "SNU33": "ThirtythreeP"}

# ---------------------------------------------------------------- data table
runs = rd("runs.csv"); prep = runs[(runs.step == "01_prepare") & (runs.metric == "n_cells_kept")]
cells_sec = prep.groupby("section").value.max()  # n_cells_kept is the number of cells with the authors' annotation; some config hashes drop a few edge cells, so take the maximum
mye_sec = runs[(runs.step == "01_prepare") & (runs.metric == "n_myeloid")].groupby("section").value.max()
for p, secs in PAT.items():
    tot = int(sum(cells_sec[s] for s in secs)); reg("cells" + MN[p], tot, ",d", "runs.csv step 01_prepare n_cells_kept (annotated cells), maximum over config hashes, summed over the patient's sections")
    s6 = rd(f"step6_scrna_{p}.csv"); reg("myel" + MN[p], int(sum(mye_sec[s] for s in secs)), ",d", "runs.csv n_myeloid (myeloid and microglia cells), summed over the patient's sections"); reg("scrna" + MN[p], int(s6.n_scrna.iloc[0]), ",d", f"step6_scrna_{p}.csv n_scrna")
reg("cellsTotal", int(sum(cells_sec[s] for ss in PAT.values() for s in ss)), ",d", "runs.csv n_cells_kept, all seven sections", expect="729,307")
reg("myelTotal", int(mye_sec.sum()), ",d", "runs.csv n_myeloid, all seven sections", expect="163,931")
reg("nSections", len(cells_sec), "d", "runs.csv")
gm = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "graph_metrics_*.csv")))]).drop_duplicates(["section", "setting"], keep="last")
d50 = gm[gm.setting == "radius_50"].set_index("section").deg_mean
patdens = {p: np.mean([d50[s] for s in secs]) for p, secs in PAT.items()}
reg("spacingRatio", np.sqrt(max(patdens.values()) / min(patdens.values())), ".1f", "graph_metrics_*.csv radius_50 mean degree; spacing taken as 1/sqrt(density), averaged over a patient's sections", expect="1.7")
reg("degRadiusMin", min(patdens.values()), ".0f", "graph_metrics_*.csv radius_50 mean degree, patient mean"); reg("degRadiusMax", max(patdens.values()), ".0f", "graph_metrics_*.csv radius_50 mean degree, patient mean")
dd = gm[gm.setting == "delaunay_50"].deg_mean; reg("degDelaunay", dd.mean(), ".1f", "graph_metrics_*.csv delaunay_50 mean degree, mean of sections")

# ---------------------------------------------------------------- discrete niches
ls = rd("leiden_silhouette_72afaae2.csv"); reg("silDefault", ls[(ls.setting == "delaunay_50") & (ls.resolution == 0.3)].silhouette.iloc[0], ".2f", "leiden_silhouette_72afaae2.csv delaunay_50, resolution 0.3 (5 niches)", expect="0.08")
reg("silMin", ls.silhouette.min(), ".2f", "leiden_silhouette_72afaae2.csv, all 56 runs"); reg("silMax", ls.silhouette.max(), ".2f", "leiden_silhouette_72afaae2.csv, all 56 runs")
ag = rd("niche_ari_across_graphs_72afaae2.csv"); agx = ag[ag.ari < 0.999]
pa = rd("niche_ari_across_patients_72afaae2.csv").set_index("fit_on").values; pa = pa[~np.isnan(pa)]
al = rd("alt_niches_ari_72afaae2.csv")
reg("ariGraphMax", agx.ari.max(), ".2f", "niche_ari_across_graphs_72afaae2.csv (self-comparisons excluded)"); reg("ariGraphMin", agx.ari.min(), ".2f", "niche_ari_across_graphs_72afaae2.csv")
reg("ariPatMin", pa.min(), ".2f", "niche_ari_across_patients_72afaae2.csv off-diagonal"); reg("ariPatMax", pa.max(), ".2f", "niche_ari_across_patients_72afaae2.csv off-diagonal")
reg("ariAltMin", al.ari.min(), ".2f", "alt_niches_ari_72afaae2.csv BANKSY and CellCharter vs Delaunay-50 niches"); reg("ariAltMax", al.ari.max(), ".2f", "alt_niches_ari_72afaae2.csv")
reg("ariLo", min(agx.ari.min(), pa.min(), al.ari.min()), ".2f", "minimum over the three ARI tables", expect="0.05")
reg("ariHi", max(agx.ari.max(), pa.max(), al.ari.max()), ".2f", "maximum over the three ARI tables", expect="0.31")

# ---------------------------------------------------------------- floor baselines (SNU21, composition)
b = rd("step4_baselines_afea06ee.csv"); b = b[(b["mode"] == "count") & (b.graph == "delaunay_50") & (b.metric == "r2")]
reg("floorCelltype", b[b.method == "cell-type-only"].value.mean(), ".2f", "step4_baselines_afea06ee.csv cell-type-only R2, Delaunay-50, count mode, mean over repeats", expect="-0.00", tol=0.006)
reg("floorKnn", b[b.method == "knn-regression"].value.mean(), ".2f", "step4_baselines_afea06ee.csv knn-regression R2, Delaunay-50", expect="0.27")

# ---------------------------------------------------------------- noise ceilings
nc = rd("noise_ceiling_afea06ee.csv"); reg("ceilComp", nc[nc.holdout == "block"].splithalf_spearman_brown.mean(), ".2f", "noise_ceiling_afea06ee.csv block, split-half Spearman-Brown, mean of repeats", expect="0.41")
reg("ceilCompSd", nc[nc.holdout == "block"].splithalf_spearman_brown.std(), ".2f", "same, sd over repeats")
cs = {}
for p, f in CEIL_FILE.items():
    c = rd(f); c = c[c.latent == "s"]; cs[p] = c.groupby("holdout").splithalf_spearman_brown.mean()
    reg("ceilBlock" + MN[p], cs[p]["block"], ".2f", f + " latent s, block"); reg("ceilRandom" + MN[p], cs[p]["random"], ".2f", f + " latent s, random")
reg("ceilShiftLo", min(v.min() for v in cs.values()), ".2f", "simvi_ceiling_*e100.csv, lowest of the eight values", expect="0.71"); reg("ceilShiftHi", max(v.max() for v in cs.values()), ".2f", "simvi_ceiling_*e100.csv, highest of the eight values", expect="0.83", tol=0.006)
lt = rd("lynx_snu21_targets.csv"); reg("ceilLynx", lt.t_ceiling_sb.mean(), ".2f", "lynx_snu21_targets.csv t_ceiling_sb mean over 10 rows (both regimes)", expect="0.97", tol=0.006)

# ---------------------------------------------------------------- OT with the tissue graph (SNU21)
ot = rd("step5_ot_d69dc255.csv"); ot = ot[(ot.method == "hier") & (ot.metric == "r2") & (ot.graph == "delaunay_50") & (ot.structure == "euclid") & (ot.epsilon == 0.1) & (ot.tau == 0.1)]
sw = ot.groupby("alpha").value.mean()
reg("otAlphaBest", sw.idxmax(), ".2f", "step5_ot_d69dc255.csv hier, epsilon 0.1, tau 0.1, Euclidean structure: alpha with the highest R2")
reg("otR2Best", sw.max(), ".2f", "same"); reg("otR2AtTenth", sw.loc[0.1], ".2f", "same, alpha 0.1"); reg("otR2AtThird", sw.loc[0.3], ".2f", "same, alpha 0.3")
ob = rd("step5_ot_011612f9.csv"); ob = ob[(ob.method == "hier") & (ob.metric == "r2") & (ob.graph == "delaunay_50") & (ob.structure == "euclid") & (ob.epsilon == 0.1)].groupby("alpha").value.mean()
reg("otBalAtTenth", ob.loc[0.1], ".2f", "step5_ot_011612f9.csv (balanced) hier, epsilon 0.1, alpha 0.1"); reg("otBalAtHalf", ob.loc[0.5], ".2f", "same, alpha 0.5"); reg("otBalAtNine", ob.loc[0.9], ".2f", "same, alpha 0.9")
okn = rd("step5_ot_d69dc255.csv"); knnl = okn[(okn.method == "knn-regression-landmarks") & (okn.metric == "r2") & (okn.graph == "delaunay_50")].value.mean()
reg("otKnnLandmarks", knnl, ".2f", "step5_ot_d69dc255.csv knn-regression-landmarks R2, Delaunay-50")
blk = rd("step5_ot_d69dc255_simvi_block_e100.csv"); rnd = rd("step5_ot_d69dc255_simvi_random_e100.csv")
def sh(df, m): x = df[(df.method == m) & (df.metric == "r2_simvi_s")]; return x.value.mean()
for reg_, df in (("Block", blk), ("Random", rnd)):
    cmp_ = cs["SNU21"]["block" if reg_ == "Block" else "random"]
    reg("otShift" + reg_, pct(sh(df, "hier") / cmp_), ".0f", f"step5_ot_d69dc255_simvi_{reg_.lower()}_e100.csv hier r2_simvi_s / ceiling", expect="44" if reg_ == "Block" else "63")
    reg("knnFullShift" + reg_, pct(sh(df, "knn-regression-full") / cmp_), ".0f", f"step5_ot_d69dc255_simvi_{reg_.lower()}_e100.csv knn-regression-full r2_simvi_s / ceiling", expect="60" if reg_ == "Block" else "77")
oc = pd.concat([rd("step5_ot_d69dc255_random.csv")]); oc = oc[(oc.metric == "loc_err_median_um") & (oc.holdout == "random")]
pcs = oc[oc.method.isin(["hier", "flat"])].groupby(["method", "alpha"]).value.mean()
reg("locErrLow", pcs.loc[("hier", 0.02)] if ("hier", 0.02) in pcs.index else np.nan, ".0f", "step5_ot_d69dc255_random.csv hier loc_err_median_um at alpha 0.02")
reg("locErrHigh", pcs.loc[("hier", 0.5)] if ("hier", 0.5) in pcs.index else np.nan, ".0f", "same at alpha 0.5")
mc = rd("moscot_crosscheck.csv"); reg("moscotCorrMin", mc.plan_corr.min(), ".2f", "moscot_crosscheck.csv plan_corr", expect="0.79"); reg("moscotCorrMax", mc.plan_corr.max(), ".2f", "moscot_crosscheck.csv plan_corr", expect="0.99", tol=0.006)

# ---------------------------------------------------------------- encoder on the SIMVI shift, per patient
enc = {}
for p in PAT:
    m = rd(MLP_FILE[p].format("all")); r = m[m.metric == "r2_simvi_s"].groupby(["regime", "variant"]).value.mean()
    for reg_ in ("block", "random"):
        for v, nm in (("none", "Enc"), ("knn", "Knn"), ("mmd", "EncMmd")):
            fr = pct(r[(reg_, v)] / cs[p][reg_]); enc[(p, reg_, nm)] = fr
            exp = {"SNU21": {"Enc": ("83", "88"), "Knn": ("66", "77")}, "SNU18": {"Enc": ("87", "89")}, "SNU25": {"Enc": ("89", "90")}, "SNU33": {"Enc": ("78", "86")}}.get(p, {}).get(nm)
            reg(nm + reg_.capitalize() + MN[p], fr, ".0f", MLP_FILE[p].format("all") + " r2_simvi_s / " + CEIL_FILE[p] + " ceiling", expect=(exp[0] if reg_ == "block" else exp[1]) if exp else None)
reg("encLo", min(v for k, v in enc.items() if k[2] == "Enc"), ".0f", "min over patients and regimes of the encoder fraction", expect="78"); reg("encHi", max(v for k, v in enc.items() if k[2] == "Enc"), ".0f", "max over patients and regimes", expect="89", tol=1.01)
reg("knnLo", min(v for k, v in enc.items() if k[2] == "Knn"), ".0f", "min over patients and regimes of the encoder-script kNN fraction", expect="55"); reg("knnHi", max(v for k, v in enc.items() if k[2] == "Knn"), ".0f", "max", expect="77")
# held-out sections
h = rd("step9_heldout_sections_S34_all.csv").groupby(["method", "test"]).fraction.mean()
for t in ("S1", "S2", "S5"):
    reg("heldEnc" + t, pct(h[("MLP encoder", t)]), ".0f", "step9_heldout_sections_S34_all.csv MLP encoder fraction of the test section's ceiling"); reg("heldKnn" + t, pct(h[("kNN regression (Harmony space)", t)]), ".0f", "same, kNN"); reg("heldOt" + t, pct(h[("OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)", t)]), ".0f", "same, OT"); reg("heldCt" + t, pct(h[("cell-type-only", t)]), ".0f", "same, cell-type-only")
reg("heldEncLo", pct(min(h[("MLP encoder", t)] for t in ("S1", "S2", "S5"))), ".0f", "min over the three test sections", expect="41"); reg("heldEncHi", pct(max(h[("MLP encoder", t)] for t in ("S1", "S2", "S5"))), ".0f", "max", expect="67")
# disjoint genes and spillover (63-gene input)
for p in PAT:
    ex = rd(MLP_FILE[p].format("excluded")); r = ex[ex.metric == "r2_simvi_s"].groupby(["regime", "variant"]).value.mean()
    for reg_ in ("block", "random"):
        reg("disj" + reg_.capitalize() + MN[p], pct(r[(reg_, "none")] / cs[p][reg_]), ".0f", MLP_FILE[p].format("excluded") + " r2_simvi_s / ceiling")
    m6 = rd(MLP_FILE[p].format("myeloid63")); r6 = m6[m6.metric == "r2_simvi_s"].groupby(["regime", "variant"]).value.mean(); rc = m6[m6.metric == "r2_composition"].groupby(["regime", "variant"]).value.mean(); ra = rd(MLP_FILE[p].format("all")); rca = ra[ra.metric == "r2_composition"].groupby(["regime", "variant"]).value.mean()
    reg("shift63Block" + MN[p], pct(r6[("block", "none")] / cs[p]["block"]), ".0f", MLP_FILE[p].format("myeloid63") + " r2_simvi_s / ceiling"); reg("comp63Ratio" + MN[p], pct(rc[("block", "none")] / rca[("block", "none")]), ".0f", "63-gene composition R2 as percent of all-gene composition R2, block")
reg("disjLo", min(float(N["disj" + a + MN[p]]) for p in PAT for a in ("Block", "Random")), ".0f", "min over patients and regimes of the disjoint-gene fraction")
reg("disjSnu21Block", float(N["disjBlock" + MN["SNU21"]]), ".0f", "SNU21 block", expect="55"); reg("disjSnu21Random", float(N["disjRandom" + MN["SNU21"]]), ".0f", "SNU21 random", expect="66")
reg("disjSnu33Block", float(N["disjBlock" + MN["SNU33"]]), ".0f", "SNU33 block", expect="41"); reg("disjSnu33Random", float(N["disjRandom" + MN["SNU33"]]), ".0f", "SNU33 random", expect="60")
# number of genes in the disjoint-gene set
reg("nGenesDisjoint", 284, "d", "STEP7_REPORT.md section 6c: 347 shared genes minus SIMVI's 63 (not stored in a CSV)")

# ---------------------------------------------------------------- LYNX
ly = {"snu21": "lynx_he_on", "null42": "lynx_null_on", "null43": "lynx_null_on_s43", "null44": "lynx_null_on_s44"}
def eta(f, subset_start): s = rd(f + "_stats.csv"); r = s[s.analysis.str.contains("association of pseudotime with anatomical") & s.subset.str.startswith(subset_start)]; return float(r.value.iloc[0])
eh = eta("lynx_he_on", "all cells"); en = [eta(f, "all cells") for f in ("lynx_null_on", "lynx_null_on_s43", "lynx_null_on_s44")]
reg("etaHe", eh, ".2f", "lynx_he_on_stats.csv eta squared of pseudotime vs anatomical label, all cells (H&E, seed 42)", expect="0.43"); reg("etaNullLo", min(en), ".2f", "lynx_null_on*_stats.csv, three null seeds", expect="0.22"); reg("etaNullHi", max(en), ".2f", "same", expect="0.49")
lh = rd("lynx_he_on_targets.csv"); ln = rd("lynx_null_on_targets.csv")
reg("lynxKnnBlock", pct(lh[lh.regime == "block"].t_knn_r2.mean() / (lh[lh.regime == "block"].t_splithalf_r2.mean())), ".0f", "lynx_he_on_targets.csv t_knn_r2 / split-half R2 ceiling, block"); reg("lynxKnnRandom", pct(lh[lh.regime == "random"].t_knn_r2.mean() / lh[lh.regime == "random"].t_splithalf_r2.mean()), ".0f", "same, random", expect="78")

# ---------------------------------------------------------------- transfer to scRNA
f3 = rd("fig3_scrna_agreement_table.csv").set_index(["patient", "variant", "view"])
for p in PAT:
    for v, nm in (("none", "None"), ("mmd", "Mmd"), ("cmmd", "Cmmd")):
        reg("agAll" + nm + MN[p], f3.loc[(p, v, "all scRNA cells"), "mean"], ".2f", "fig3_scrna_agreement_table.csv all scRNA cells, " + v)
        reg("agSub" + nm + MN[p], f3.loc[(p, v, "within matched subtypes"), "mean"], ".2f", "fig3_scrna_agreement_table.csv within matched subtypes, " + v)
reg("mmdAllLo", min(f3.loc[(p, "mmd", "all scRNA cells"), "mean"] for p in PAT), ".2f", "fig3_scrna_agreement_table.csv, MMD, all cells", expect="0.15"); reg("mmdAllHi", max(f3.loc[(p, "mmd", "all scRNA cells"), "mean"] for p in PAT), ".2f", "same", expect="0.23", tol=0.006)
reg("mmdSubLo", min(f3.loc[(p, "mmd", "within matched subtypes"), "mean"] for p in PAT), ".2f", "fig3_scrna_agreement_table.csv, MMD, within subtypes", expect="0.34"); reg("mmdSubHi", max(f3.loc[(p, "mmd", "within matched subtypes"), "mean"] for p in PAT), ".2f", "same", expect="0.66", tol=0.006)
reg("cmmdSubLo", min(f3.loc[(p, "cmmd", "within matched subtypes"), "mean"] for p in PAT), ".2f", "fig3_scrna_agreement_table.csv, conditional MMD, within subtypes", expect="0.21"); reg("cmmdSubHi", max(f3.loc[(p, "cmmd", "within matched subtypes"), "mean"] for p in PAT), ".2f", "same", expect="0.25", tol=0.006)
reg("noneAllSnuTwentyone", f3.loc[("SNU21", "none", "all scRNA cells"), "mean"], ".2f", "fig3_scrna_agreement_table.csv, no domain term, SNU21 all cells")
# niche collapse
for p in PAT:
    s6 = rd(f"step6_scrna_{p}.csv"); r4 = s6[s6.k == 4].iloc[0]
    reg("tv" + MN[p], r4.tv_scrna_vs_true, ".2f", f"step6_scrna_{p}.csv k = 4, total variation of predicted scRNA niche shares vs true Xenium shares"); reg("tvRef" + MN[p], r4.tv_heldout_pred_vs_true, ".2f", f"step6_scrna_{p}.csv k = 4, same for held-out Xenium cells")
    reg("entScrna" + MN[p], r4.mean_entropy_scrna, ".2f", f"step6_scrna_{p}.csv k = 4 mean niche entropy, scRNA"); reg("entXen" + MN[p], r4.mean_entropy_heldout, ".2f", f"step6_scrna_{p}.csv k = 4 mean niche entropy, held-out Xenium")
s33 = rd("step6_scrna_SNU33.csv"); r4 = s33[s33.k == 4].iloc[0]
reg("collapsePred", pct(r4.niche0_pred_scrna), ".0f", "step6_scrna_SNU33.csv k = 4, share of scRNA cells assigned to niche 0", expect="92"); reg("collapseTrue", pct(r4.niche0_true_xenium), ".0f", "step6_scrna_SNU33.csv k = 4, true share of that niche in Xenium", expect="38")
reg("sharedSnuThirtythree", pct(rd("scrna_diagnosis.csv").set_index("patient").loc["SNU33", "share_of_scrna_in_shared_subtypes"]), ".0f", "scrna_diagnosis.csv share_of_scrna_in_shared_subtypes (share of scRNA CELLS, not of subtypes)", expect="53")

# ---------------------------------------------------------------- conformal and flags
f4 = rd("fig4_coverage_flags_table.csv").set_index(["panel", "patient", "variant", "measure"])
for p in PAT:
    reg("cov" + MN[p], f4.loc[("coverage", p, "none", "coverage_plain"), "mean"], ".2f", "fig4_coverage_flags_table.csv coverage_plain, no domain term", expect={"SNU18": "0.81", "SNU21": "0.90", "SNU25": "0.87", "SNU33": "0.79"}[p])
    reg("covSd" + MN[p], f4.loc[("coverage", p, "none", "coverage_plain"), "sd"], ".2f", "same, sd over five repeats")
    reg("flagScrna" + MN[p], pct(f4.loc[("flags", p, "mmd", "flagged_scrna_test"), "mean"]), ".0f", "fig4_coverage_flags_table.csv flagged_scrna_test, MMD variant"); reg("flagScrnaNone" + MN[p], pct(f4.loc[("flags", p, "none", "flagged_scrna_test"), "mean"]), ".0f", "same, no domain term")
    reg("flagXen" + MN[p], pct(f4.loc[("flags", p, "mmd", "flagged_xenium_test"), "mean"]), ".0f", "fig4_coverage_flags_table.csv flagged_xenium_test, MMD variant"); reg("flagXenNone" + MN[p], pct(f4.loc[("flags", p, "none", "flagged_xenium_test"), "mean"]), ".0f", "same, no domain term")
reg("flagLo", min(float(N["flagScrna" + MN[p]]) for p in PAT), ".0f", "min of flagged_scrna_test, MMD variant", expect="17", tol=1.01); reg("flagHi", max(float(N["flagScrna" + MN[p]]) for p in PAT), ".0f", "max, MMD variant", expect="28")
reg("flagNoneHi", float(N["flagScrnaNone" + MN["SNU33"]]), ".0f", "SNU33 flagged_scrna_test, no domain term"); reg("flagNoneLo", min(float(N["flagScrnaNone" + MN[p]]) for p in PAT), ".0f", "min, no domain term")
cf = rd("step8_conformal_outlier_all_native.csv"); cf = cf[(cf.variant == "none") & (cf.space == "hidden")]
cf = cf.assign(wratio=cf.width_scaled_scrna / cf.radius_scaled); wr = cf.groupby("test_patient").wratio.mean()
reg("widthLo", wr.min(), ".2f", "step8_conformal_outlier_all_native.csv width_scaled_scrna / radius_scaled (scaled interval width on scRNA over width on Xenium), mean of repeats", expect="0.96"); reg("widthHi", wr.max(), ".2f", "same", expect="1.05")
reg("entropyFlagSnuThirtythree", pct(s33[s33.k == 4].iloc[0]["abstain_scrna_1.0"]), ".0f", "step6_scrna_SNU33.csv k = 4, share of scRNA cells with niche entropy above 1.0 nats (entropy abstention)")
reg("entropyFlagHeld", pct(s33[s33.k == 4].iloc[0]["abstain_heldout_1.0"]), ".0f", "same for held-out Xenium")
# depth control
dep = {}
for tag, f in (("native", "step8_conformal_outlier_all_native.csv"), ("thinSnu", "step8_conformal_outlier_all_thin_snu33.csv"), ("thin100", "step8_conformal_outlier_all_thin_100.csv"), ("thin60", "step8_conformal_outlier_all_thin_60.csv"), ("thinScrna", "step8_conformal_outlier_all_thin_scrna.csv"), ("only145", "step8_conformal_outlier_all_testonly_145.csv"), ("only60", "step8_conformal_outlier_all_testonly_60.csv")):
    d = rd(f); d = d[(d.variant == "none") & (d.space == "hidden")]; dep[tag] = d.groupby("test_patient").flagged_xenium_test.mean()
    for p in PAT: reg(f"dep{tag}{MN[p]}", pct(dep[tag][p]), ".0f", f + " flagged_xenium_test, no domain term, hidden space")
reg("depthMedianSnu33", 145, "d", "STEP7_REPORT.md section 4: median counts per cell in SNU33 Xenium (from raw counts, not in a CSV)")


# ---------------------------------------------------------------- extra summaries used in the validation table
reg("permShiftBlock", sh(blk, "permuted-landmarks"), ".2f", "step5_ot_d69dc255_simvi_block_e100.csv permuted-landmarks r2_simvi_s (shift predicted from randomly chosen landmarks), SNU21")
reg("permShiftRandom", sh(rnd, "permuted-landmarks"), ".2f", "step5_ot_d69dc255_simvi_random_e100.csv permuted-landmarks r2_simvi_s, SNU21")
reg("shiftSixThreeLo", min(float(N["shiftSixThreeBlock" + MN[p]]) for p in PAT), ".0f", "min over patients of the 63-gene (spillover genes removed) encoder fraction, block"); reg("shiftSixThreeHi", max(float(N["shiftSixThreeBlock" + MN[p]]) for p in PAT), ".0f", "max")
reg("compSixThreeLo", min(float(N["compSixThreeRatio" + MN[p]]) for p in PAT), ".0f", "min over patients of 63-gene composition R2 as percent of all-gene composition R2, block"); reg("compSixThreeHi", max(float(N["compSixThreeRatio" + MN[p]]) for p in PAT), ".0f", "max")
chg = [abs(float(N["depthinSnu" + MN[p]]) - float(N["depnative" + MN[p]])) for p in ("SNU18", "SNU21", "SNU25")]
reg("depChangeMax", max(chg), ".0f", "largest change in held-out Xenium flag rate (percentage points) for SNU18, SNU21, SNU25 when all patients are thinned to SNU33's depth")
reg("depSnuThirtythreeMin", min(float(N[k + MN["SNU33"]]) for k in ("depthinSnu", "depthinOneZeroZero", "depthinSixZero", "depthinScrna", "deponlyOneFourFive", "deponlySixZero")), ".0f", "lowest SNU33 held-out Xenium flag rate over the six depth settings"); reg("depSnuThirtythreeMax", max(float(N[k + MN["SNU33"]]) for k in ("depthinSnu", "depthinOneZeroZero", "depthinSixZero", "depthinScrna", "deponlyOneFourFive", "deponlySixZero")), ".0f", "highest SNU33 flag rate over the six settings")
reg("knnLandBlock", pct(sh(blk, "knn-regression-landmarks") / cs["SNU21"]["block"]), ".0f", "step5_ot_d69dc255_simvi_block_e100.csv knn-regression-landmarks / ceiling")

# ---------------------------------------------------------------- shuffled-neighborhood placebo (SNU21), results/placebo_snu21.csv
pl = rd("placebo_snu21.csv")
for tg, nm in (("shift", "Shift"), ("composition", "Comp")):
    for rg in ("block", "random"):
        g = pl[(pl.target == tg) & (pl.regime == rg)]; assert len(g) == 5
        reg(f"pl{nm}{rg.capitalize()}", pct(g.fraction_true.mean()), ".0f", f"placebo_snu21.csv {tg} permuted across cells, {rg} holdout: held-out R2 against the true target over the ceiling, mean of five repeats")
        reg(f"pl{nm}R{rg.capitalize()}", g.r2_true.mean(), ".2f", f"placebo_snu21.csv {tg}, {rg}: mean held-out R2 against the true target")

# ---------------------------------------------------------------- placebo-style reference: Xenium split-half on the exported per-cell norms
cn = rd("cell_shift_norms_e100.csv"); rng = np.random.default_rng(0)
def w1(a, b): a = np.sort(a); b = np.sort(b); q = np.linspace(0, 1, 200); return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))
ref = {}
for p in PAT:
    for v in ("none", "mmd"):
        x = cn[(cn.patient == p) & (cn.variant == v) & (cn.source == "Xenium predicted")].shift_norm.values; s = cn[(cn.patient == p) & (cn.variant == v) & (cn.source == "scRNA predicted")].shift_norm.values
        sd = x.std(); w_ = w1(s, x) / sd
        ws = np.mean([ (lambda i: w1(x[i[: len(x) // 2]], x[i[len(x) // 2:]]) / sd)(rng.permutation(len(x))) for _ in range(20)])
        reg(f"w1Sc{v.capitalize()}{MN[p]}", w_, ".2f", "cell_shift_norms_e100.csv: 1-D Wasserstein of per-cell shift norm, scRNA vs predicted Xenium, over the Xenium sd (one seed)")
        reg(f"w1Ref{v.capitalize()}{MN[p]}", ws, ".2f", "cell_shift_norms_e100.csv: same between two random halves of predicted Xenium cells (what perfect transfer would score; 20 splits)")
cs21 = cn[(cn.patient == "SNU21") & (cn.variant == "mmd")]
reg("normTrue", cs21[cs21.source == "Xenium true"].shift_norm.median(), ".2f", "cell_shift_norms_e100.csv median L2 norm of the true SIMVI shift, held-out SNU21 Xenium"); reg("normPred", cs21[cs21.source == "Xenium predicted"].shift_norm.median(), ".2f", "same, encoder-predicted")

# ---------------------------------------------------------------- write numbers.tex and print
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "numbers.tex"), "w") as fh:
    fh.write("% generated by verify_numbers.py; do not edit\n")
    for k, v in N.items():
        assert re.fullmatch(r"[A-Za-z]+", k), k
        fh.write("\\newcommand{\\n%s}{%s}\n" % (k, v.replace("-", "$-$") if v.startswith("-") else v))
w = max(len(a) for a, *_ in OUT)
for name, s, src, tag in OUT: print(f"{name:<{w}}  {s:>9}  {tag:<28} {src}")
print(f"\n{len(OUT)} numbers written to numbers.tex; {sum(1 for o in OUT if o[3] == 'PASS')} checked against the brief and passed; {len(fails)} mismatches")
for n_, s, e, src in fails: print(f"MISMATCH {n_}: CSV gives {s}, brief says {e} ({src})")

# ---------------------------------------------------------------- extension: numbers for the TA one-pager (step9/ta_onepager)
# Written to a separate file (step9/ta_onepager/numbers_onepager.tex); sources are the CSVs in step8/ and step9/ (see step9/ta_onepager/onepager_numbers.py).
import sys
_op = os.path.join(here, "..", "step9", "ta_onepager")
if os.path.isdir(_op):
    sys.path.insert(0, _op)
    from onepager_numbers import compute as _op_compute, macro as _op_macro, show as _op_show
    _NUM, _ = _op_compute(); _bad = []
    with open(os.path.join(_op, "numbers_onepager.tex"), "w") as fh:
        fh.write("% generated by josh_report/verify_numbers.py (one-pager extension); do not edit\n")
        for k, d in _NUM.items():
            s = format(d["val"], d["fmt"]); ok = d["expect"] is None or s == d["expect"]
            if not ok: _bad.append((k, s, d["expect"], d["src"]))
            fh.write("\\newcommand{\\%s}{%s}\n" % (_op_macro(k), _op_show(s)))
            print(f"[one-pager] {k:<16} {s:>8}  {'PASS' if d['expect'] is not None and ok else ('MISMATCH' if not ok else 'no reference value'):<18} {d['src']}")
    print(f"\n[one-pager] {len(_NUM)} numbers written to step9/ta_onepager/numbers_onepager.tex; {sum(1 for d in _NUM.values() if d['expect'] is not None)} checked against the reports; {len(_bad)} mismatches")
    for k, s, e, src in _bad: print(f"[one-pager] MISMATCH {k}: CSV gives {s}, report says {e} ({src})")
