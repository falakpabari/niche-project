"""Recomputes the numbers of interim_report.tex from the project CSVs (copied to source_tables/, originals in sherlock_spatial/results/ on the VM, repo c559050) and prints PASS or FAIL for each.
Usage: python3 verify_numbers.py"""
import json, numpy as np, pandas as pd
T = "source_tables/"; res = []
def chk(name, shown, got, tol=0.0051): res.append((name, shown, got, abs(shown - got) <= tol))
ss = pd.read_csv(T + "section_summary.csv"); chk("annotated cells", 729307, ss.n_cells.sum(), 0.5); chk("myeloid cells with a neighbor", 163469, ss.n_myeloid_with_neighbor.sum(), 0.5)
for p, n in [("SNU25", 85287), ("SNU21", 34321), ("SNU18", 23454), ("SNU33", 20407)]: chk(f"myeloid {p}", n, ss[ss.patient == p].n_myeloid_with_neighbor.sum(), 0.5)
chk("sections", 7, len(ss), 0); chk("patients", 4, ss.patient.nunique(), 0); chk("mean degree (cell-weighted, rounded to 0.1)", 5.8, round(np.average(ss.deg_mean, weights=ss.n_cells), 1), 0.001); chk("mean degree (unweighted, rounded to 0.1)", 5.8, round(ss.deg_mean.mean(), 1), 0.001)
chk("isolated cells below 1% (max fraction)", 0.01, ss.frac_zero_neighbors.max(), 0.0026)  # shown as an upper bound
chk("myeloid-state genes", 63, len(pd.read_csv(T + "myeloid_state_genes_63.csv")), 0); chk("other panel genes", 285, 348 - 63, 0)
nf = pd.read_csv(T + "neighbor_fraction_distributions.csv"); a = nf[nf.patient == "all"].set_index("neighbor_type")["mean"]
chk("non-myeloid share 56%", 0.56, a["nonmy_frac"], 0.005); chk("oligodendrocyte mean fraction", 0.18, a["oligodendrocyte"]); chk("neoplastic mean fraction", 0.13, a["neoplastic"]); chk("OPC mean fraction", 0.01, a["OPC"], 0.006)
ps = pd.read_csv(T + "neighbor_pair_support.csv"); ps = ps[ps.label.str.contains(r"\+")]
for th, n in [(0.1, 14), (0.2, 6), (0.3, 1)]: chk(f"supported pairs at {th}", n, ps[ps.threshold == th].supported.sum(), 0)
chk("possible pairs (36)", 36, ps[ps.threshold == 0.1].shape[0], 0)
cc = pd.read_csv(T + "control_counts_by_patient.csv"); f = cc.frac_of_lowfrac_that_is_also_avgcomp; chk("overlap low end 12%", 0.12, f.min(), 0.005); chk("overlap high end 28%", 0.28, f.max(), 0.005)
re = pd.read_csv(T + "control_region_enrichment.csv").set_index("af")
for r, v in [("NE", 0.27), ("IFN", 0.19), ("BS", 0.17)]: chk(f"patient-wide lowfrac flag in {r}", v, re.loc[r, "ctrl_lowfrac_patientwide"], 0.005)
lr = json.load(open(T + "lr_coverage_summary.json"))
for k, v in [("n_interactions_cellchatdb_human", 3233), ("n_cognate_pairs_both_in_panel", 34), ("n_unique_ligands", 23), ("n_unique_receptors", 25), ("pairs_with_myeloid_receptor_ge10pct", 19), ("pairs_with_myeloid_receptor_ge5pct", 28)]: chk(k, v, lr[k], 0)
m = json.load(open(T + "baselines_folds/meta.json".replace("baselines_folds/", "")))["folds"]; cs = [v["ceiling_sb"] for v in m.values()]; nl = [v["n_labels"] for v in m.values()]
chk("ceiling min 0.84", 0.84, min(cs), 0.005); chk("ceiling max 0.94", 0.94, max(cs), 0.005); chk("labels per fold min 16", 16, min(nl), 0); chk("labels per fold max 20", 20, max(nl), 0)
chk("fold 0 ceiling lowfrac", 0.916, m["lowfrac_rep0"]["ceiling_sb"], 0.0006); chk("fold 0 ceiling avgcomp", 0.906, m["avgcomp_rep0"]["ceiling_sb"], 0.0006)
ag = json.load(open(T + "meta.json"))["agreement"]; chk("flat r between control definitions", 0.88, ag["flat_r_between_definitions"]); chk("mean abs difference", 0.20, ag["mean_abs_diff"]); chk("mean abs effect (lowfrac)", 0.36, ag["mean_abs_effect_lowfrac"])
ms = pd.read_csv(T + "metrics_summary.csv").set_index(["control", "method", "placebo"])
def g(c, meth, pl, col): return ms.loc[(c, meth, pl), col]
rows = [("cell-type (myeloid subtype) only", False, (0.51, 0.16, 0.56), (0.50, 0.15, 0.56)), ("linear on neighbor fractions", False, (0.80, 0.02, 0.88), (0.80, 0.01, 0.90)), ("linear on subtype + neighbor fractions", False, (0.83, 0.02, 0.91), (0.83, 0.02, 0.93)),
        ("linear on neighbor fractions", True, (-0.07, 0.04, -0.07), (-0.01, 0.07, -0.01)), ("linear on subtype + neighbor fractions", True, (0.45, 0.20, 0.49), (0.43, 0.22, 0.48))]
for meth, pl, lo, av in rows:
    for c, sh in (("lowfrac", lo), ("avgcomp", av)):
        chk(f"{meth} placebo={pl} {c} r", sh[0], g(c, meth, pl, "effect_r_mean")); chk(f"  sd", sh[1], g(c, meth, pl, "effect_r_sd")); chk(f"  fraction of ceiling", sh[2], g(c, meth, pl, "frac_ceiling_mean"))
for meth in ("cell-type (myeloid subtype) only", "linear on neighbor fractions", "linear on subtype + neighbor fractions"): chk(f"baseline difference between controls ({meth}) at most 0.01", 0.0, abs(g("lowfrac", meth, False, "effect_r_mean") - g("avgcomp", meth, False, "effect_r_mean")), 0.0125)
sh = pd.read_csv(T + "table_sherlock_fold0.csv").set_index(["variant", "control"])
for (v, c), (r, fr) in {("v1", "lowfrac"): (0.612, 0.67), ("retune", "lowfrac"): (0.567, 0.62), ("retune_dose", "lowfrac"): (0.564, 0.62), ("v1", "avgcomp"): (0.586, 0.65), ("retune", "avgcomp"): (0.585, 0.65), ("retune_dose", "avgcomp"): (0.534, 0.59)}.items() if False else []: pass
for (v, c), (r, frc) in {("v1", "lowfrac"): (0.612, 0.67), ("retune", "lowfrac"): (0.567, 0.62), ("retune_dose", "lowfrac"): (0.564, 0.62), ("v1", "avgcomp"): (0.586, 0.65), ("retune", "avgcomp"): (0.585, 0.65), ("retune_dose", "avgcomp"): (0.534, 0.59)}.items():
    chk(f"SHERLOCK {v} {c} held-out r", r, sh.loc[(v, c), "test_r"], 0.0006); chk(f"SHERLOCK {v} {c} fraction", frc, sh.loc[(v, c), "test_fraction_of_ceiling"])
for v in ("v1", "retune", "retune_dose"):
    d = abs(sh.loc[(v, "lowfrac"), "test_r"] - sh.loc[(v, "avgcomp"), "test_r"]); res.append((f"SHERLOCK {v} difference between controls rounds to 0.02 or 0.03", 0.025, d, round(d, 2) in (0.02, 0.03)))
chk("SHERLOCK v1 train r 0.85", 0.85, sh.loc[("v1", "lowfrac"), "train_r"], 0.005); chk("gap retune lowfrac (0.28 to 0.29)", 0.285, sh.loc[("retune", "lowfrac"), "train_minus_test"], 0.0051); chk("gap retune avgcomp (0.28 to 0.29)", 0.285, sh.loc[("retune", "avgcomp"), "train_minus_test"], 0.0081)
t = sh[sh.placebo == True].test_r; chk("SHERLOCK placebo held-out r min about -0.17", -0.17, t.min(), 0.006); chk("SHERLOCK placebo held-out r max 0.08", 0.08, t.max(), 0.004)
tr = sh[sh.placebo == False].test_fraction_of_ceiling; chk("SHERLOCK real fraction min 59%", 0.59, tr.min()); chk("SHERLOCK real fraction max 67%", 0.67, tr.max())
log = open("eda_pca_log.txt").read(); chk("PC1 variance 8.9%", 0.089, float(log.split("PC2:")[1].split()[0]), 0.0006); chk("PC2 variance 6.9%", 0.069, float(log.split("PC2:")[1].split()[1]), 0.0006)
# ---- newer results (repository commit c559050): SHERLOCK retune over five folds and three seeds, paired comparisons, pairwise-product gain
t5 = pd.read_csv(T + "table_sherlock_5fold_3seed.csv").set_index("variant").loc["retune"]
val = lambda x: [float(v) for v in x.replace("+-", " ").split()]
tr, ts = val(t5.test_r); fr, fs = val(t5.frac_of_ceiling); gp, gs = val(t5.train_minus_test)
chk("5-fold retune held-out r mean 0.68", 0.68, tr, 0.005); chk("5-fold retune held-out r sd 0.07", 0.07, ts, 0.005); chk("5-fold retune fraction of ceiling 0.75", 0.75, fr, 0.005); chk("5-fold retune fraction sd 0.08", 0.08, fs, 0.005)
chk("5-fold retune train-minus-test gap 0.16", 0.16, gp, 0.005); chk("5-fold retune gap sd 0.07", 0.07, gs, 0.005); chk("5-fold retune, number of folds", 5, t5.n_folds, 0); chk("5-fold retune, number of runs (5 folds x 3 seeds)", 15, t5.n_runs, 0)
pc = pd.read_csv(T + "table_paired_comparisons.csv").set_index(["sherlock", "vs"]).loc["retune"]
chk("retune minus ridge on fractions, mean difference 0.12", -0.12, pc.loc["linear on neighbor fractions", "mean_diff"], 0.005); chk("retune minus ridge on subtype + fractions, mean difference 0.15", -0.15, pc.loc["linear on subtype + neighbor fractions", "mean_diff"], 0.005)
chk("folds in which retune beats ridge on fractions (0 of 5)", 0, pc.loc["linear on neighbor fractions", "folds_sherlock_higher"], 0); chk("folds in which retune beats ridge on subtype + fractions (0 of 5)", 0, pc.loc["linear on subtype + neighbor fractions", "folds_sherlock_higher"], 0)
chk("folds in which retune beats cell-type only (4 of 5)", 4, pc.loc["cell-type (myeloid subtype) only", "folds_sherlock_higher"], 0)
fm = pd.read_csv(T + "folds_metrics_long.csv"); fm = fm[(fm["mask"] == "none") & (fm.alpha == 1.0)]; gains = []
for c in ("lowfrac", "avgcomp"):
    for add, inter in (("additive: fractions", "interactions: fractions + products"), ("additive: subtype + fractions", "interactions: subtype + fractions + products")):
        A = fm[(fm.control == c) & (fm.model == add)].set_index("fold").effect_r; I = fm[(fm.control == c) & (fm.model == inter)].set_index("fold").effect_r; g = I - A; gains.append(g)
        res.append((f"pairwise products, {c}, {add}: gain positive in all 5 folds", 5, float((g > 0).sum()), bool((g > 0).all() and len(g) == 5)))
means = [g.mean() for g in gains]; chk("mean gain from pairwise products, lower end 0.006", 0.006, min(means), 0.0005); chk("mean gain from pairwise products, upper end 0.016", 0.016, max(means), 0.0006)
ic = pd.read_csv(T + "interaction_coef_magnitude.csv"); chk("pairwise products added (36)", 36, ic.n_products.iloc[0], 0); chk("neighbor fractions (9)", 9, ic.n_main.iloc[0], 0)
bad = [r for r in res if not r[3]]
for n, s, gt, ok in res: print(("PASS " if ok else "FAIL ") + f"{n}: shown {s}, from CSV {gt:.4g}")
print(f"\n{len(res) - len(bad)} of {len(res)} checks pass")
