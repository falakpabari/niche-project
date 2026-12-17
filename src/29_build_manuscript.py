"""Builds final_report/MANUSCRIPT_DRAFT.md from final_report/manuscript_template.md and the result CSVs; no runs.
Template numbers are placeholders ({name} from a CSV, {K.name} constant, {X.name} external fact, {LOG.name} run-log only); any other number is listed as UNTRACED in final_report/untraced_numbers.txt, tagged ones in number_audit.csv.
Usage: 29_build_manuscript.py (from the repository root)"""
import re, importlib.util, numpy as np, pandas as pd
R = "results/"; PAT = ["SNU21", "SNU18", "SNU25", "SNU33"]; SEC = {"SNU21": "SNU21", "SNU18": "S6", "SNU25": "S34", "SNU33": "SNU33"}
spec = importlib.util.spec_from_file_location("figs", "src/28_final_figures.py"); figs = importlib.util.module_from_spec(spec); spec.loader.exec_module(figs)
C, M, O = figs.ceilings(), figs.mlp(), figs.ot()
V, SRC, CLASS = {}, {}, {}
def put(k, val, fmt, src, cls="CSV"): V[k] = fmt.format(val); SRC[k] = src; CLASS[k] = cls
pct = lambda x: f"{100*x:.0f}%"
# ---- ceilings, recoveries (four patients)
for p in PAT:
    for tg in ("shift", "comp"):
        for reg in ("block", "random"):
            put(f"ceil_{p}_{tg}_{reg}", C[p][tg][reg], "{:.2f}", "simvi_ceiling*_e100.csv / noise_ceiling_afea06ee*.csv")
            for nm in ("kNN", "MLP", "MLP+MMD"):
                put(f"fr_{nm.replace('+','')}_{p}_{tg}_{reg}", 100 * M[p][(nm, reg, tg)] / C[p][tg][reg], "{:.0f}%", f"step7_mlp_e100_*all.csv / ceilings")
            if (p, reg, tg) in O: put(f"fr_OT_{p}_{tg}_{reg}", 100 * O[(p, reg, tg)] / C[p][tg][reg], "{:.0f}%", "step5_ot_d69dc255*.csv / ceilings")
_f = [100 * M[p][("MLP", "block", "shift")] / C[p]["shift"]["block"] for p in PAT]
put("mlp_shift_block_lo", min(_f), "{:.0f}%", "step7_mlp_e100_*all.csv / ceilings"); put("mlp_shift_block_hi", max(_f), "{:.0f}%", "step7_mlp_e100_*all.csv / ceilings")
# ---- Fig. 1 pipeline kNN (SNU21)
s4 = pd.read_csv(R + "step4_baselines_afea06ee.csv"); s4 = s4[(s4["mode"] == "exclude") & (s4.method == "knn-regression") & (s4.metric == "r2") & (s4.graph == "delaunay_50")].drop_duplicates("repeat")
rnd = pd.read_csv(R + "step5_ot_d69dc255_random.csv"); kr = rnd[(rnd.method == "knn-regression-full") & (rnd.metric == "r2") & (rnd.graph == "delaunay_50")].drop_duplicates("repeat")
put("pipe_knn_comp_block", 100 * s4.value.mean() / C["SNU21"]["comp"]["block"], "{:.0f}%", "step4_baselines_afea06ee.csv"); put("pipe_knn_comp_random", 100 * kr.value.mean() / C["SNU21"]["comp"]["random"], "{:.0f}%", "step5_ot_d69dc255_random.csv")
for reg in ("block", "random"):
    d = pd.read_csv(R + f"step5_ot_d69dc255_simvi_{reg}_e100.csv"); k_ = d[(d.method == "knn-regression-full") & (d.metric == "r2_simvi_s")].drop_duplicates("repeat")
    put(f"pipe_knn_shift_{reg}", 100 * k_.value.mean() / C["SNU21"]["shift"][reg], "{:.0f}%", f"step5_ot_d69dc255_simvi_{reg}_e100.csv")
# ---- OT structure term and positive control (SNU21)
d = pd.read_csv(R + "step5_ot_d69dc255_random.csv"); hh = d[(d.method == "hier") & (d.epsilon == 0.1)]
for a in (0.02, 0.1, 0.5):
    x = hh[(hh.alpha == a) & (hh.metric == "loc_err_median_um")]; put(f"locerr_{a}", x.groupby("repeat").value.mean().mean(), "{:.0f}", "step5_ot_d69dc255_random.csv (hier, epsilon 0.1, metric loc_err_median_um)")
    y = hh[(hh.alpha == a) & (hh.metric == "r2") & (hh.graph == "delaunay_50")]; put(f"r2_alpha_{a}", y.groupby("repeat").value.mean().mean(), "{:.2f}", "step5_ot_d69dc255_random.csv (hier, epsilon 0.1, R2 on Delaunay-50)")
mc = pd.read_csv(R + "moscot_crosscheck.csv"); mc1 = mc[mc.epsilon == 0.1]; put("moscot_corr_lo", mc1.plan_corr.min(), "{:.2f}", "moscot_crosscheck.csv (epsilon 0.1)"); put("moscot_corr_hi", mc1.plan_corr.max(), "{:.2f}", "moscot_crosscheck.csv (epsilon 0.1)")
b2 = pd.read_csv(R + "step5_ot_d69dc255_block2.csv"); b2 = b2[(b2.method == "hier") & (b2.metric == "r2") & (b2.graph == "delaunay_50")]
for a in (0.1,): put("ot_r2_alpha0.1_block", b2[(b2.alpha == a) & (b2.epsilon == 0.1)].drop_duplicates("repeat").value.mean(), "{:.2f}", "step5_ot_d69dc255_block2.csv")
# ---- gene-set controls, four patients
for p in PAT:
    for gs, tag in (("myeloid63", "g63"), ("excluded", "gx")):
        f = f"{R}step7_mlp_e100_{gs}.csv" if (p == "SNU21" and gs == "myeloid63") else (f"{R}step7_mlp_e100_excluded.csv" if p == "SNU21" else f"{R}step7_mlp_e100_{p.lower()}_{gs}.csv")
        d = pd.read_csv(f)
        for reg in ("block", "random"):
            for met, tg in (("r2_simvi_s", "shift"), ("r2_composition", "comp")):
                for var, vn in (("none", "MLP"), ("knn", "kNN")):
                    x = d[(d.variant == var) & (d.regime == reg) & (d.metric == met)].value.mean(); put(f"{tag}_{vn}_{p}_{tg}_{reg}", 100 * x / C[p][tg][reg], "{:.0f}%", os_ := f.split("/")[-1])
# ---- scRNA agreement (Fig. 3 table)
t3 = pd.read_csv(R + "fig3_scrna_agreement_table.csv")
for _, r in t3.iterrows():
    view = "all" if r["view"].startswith("all") else "sub"; put(f"w1_{r.patient}_{r.variant}_{view}", r["mean"], "{:.2f}", "fig3_scrna_agreement_table.csv (from step10_scrna_shift_e100_*cmmd*.csv)")
# ---- conformal and flags (Fig. 4 table)
t4 = pd.read_csv(R + "fig4_coverage_flags_table.csv")
for _, r in t4.iterrows():
    key = f"{'cov' if r.panel == 'coverage' else 'flag'}_{r.patient}_{r.variant}_{r.measure.split('_')[1] if r.panel=='coverage' else r.measure.split('_')[1]}"
    put(key, r["mean"], "{:.2f}", "fig4_coverage_flags_table.csv (from step8_conformal_outlier_all.csv)")
nat = pd.read_csv(R + "step8_conformal_outlier_all_native.csv"); nat = nat[nat.space == "hidden"]; ratio = (nat.groupby(["test_patient", "variant"]).width_scaled_scrna.mean() / nat.groupby(["test_patient", "variant"]).radius_scaled.mean())
put("width_ratio_lo", ratio.min(), "{:.2f}", "step8_conformal_outlier_all_native.csv"); put("width_ratio_hi", ratio.max(), "{:.2f}", "step8_conformal_outlier_all_native.csv")
s6 = pd.read_csv(R + "step6_scrna_SNU33.csv"); put("snu33_abstain_1", 100 * s6[s6.k == 4]["abstain_scrna_1.0"].iloc[0], "{:.0f}%", "step6_scrna_SNU33.csv (k = 4)")
put("snu33_oneniche", 100 * s6[s6.k == 4]["niche0_pred_scrna"].iloc[0], "{:.0f}%", "step6_scrna_SNU33.csv (k = 4)")
# ---- depth control
dep = {}
for tag, lab in [("native", "native"), ("thin_snu33", "snu33"), ("thin_scrna", "scrna"), ("testonly_145", "test145"), ("testonly_60", "test60"), ("thin_100", "m100"), ("thin_60", "m60")]:
    d = pd.read_csv(R + f"step8_conformal_outlier_all_{tag}.csv"); d = d[(d.space == "hidden") & (d.variant == "none") & (d.repeat < 3)]
    for p in PAT: put(f"dep_{lab}_{p}", d[d.test_patient == p].flagged_xenium_test.mean(), "{:.2f}", f"step8_conformal_outlier_all_{tag}.csv")
# ---- SNU33 diagnosis
dg = pd.read_csv(R + "scrna_diagnosis.csv").set_index("patient")
put("snu33_shared_scrna", 100 * dg.loc["SNU33", "share_of_scrna_in_shared_subtypes"], "{:.0f}%", "scrna_diagnosis.csv"); put("snu33_corr", dg.loc["SNU33", "mean_profile_corr_shared"], "{:.2f}", "scrna_diagnosis.csv")
_sf = {"SNU21": "step10_scrna_shift_e100_all_cmmd.csv", "SNU18": "step10_scrna_shift_e100_snu18_all_cmmd_snu18.csv", "SNU25": "step10_scrna_shift_e100_snu25_all_cmmd_snu25.csv", "SNU33": "step10_scrna_shift_e100_snu33_all_cmmd_snu33.csv"}
for p in PAT:
    _d = pd.read_csv(R + _sf[p]); put(f"scope_{p}", 100 * _d[_d.target == "shift"].sub_share.dropna().mean(), "{:.0f}%", _sf[p] + " (sub_share: scRNA cells in subtypes with >= 20 held-out Xenium and >= 10 scRNA cells)")
cm = pd.read_csv(R + "scrna_subtype_composition.csv").pivot(index="subtype", columns="patient", values="xenium_share").fillna(0)
for p in PAT: put(f"xen_tv_{p}", 0.5 * (cm[p] - cm.drop(columns=p).mean(axis=1)).abs().sum(), "{:.2f}", "scrna_subtype_composition.csv (TV to the mean of the other three)")
xs = pd.read_csv(R + "xenium_patient_shift.csv"); xa = xs[xs.subtype == "all_myeloid"].set_index("patient")
for p in PAT: put(f"depth_med_{p}", xa.loc[p, "median_counts"], "{:.0f}", "xenium_patient_shift.csv (all myeloid)")
# ---- held-out sections
h9 = pd.read_csv(R + "step9_heldout_sections_S34_all.csv"); g9 = h9.groupby(["test", "method"]).fraction.mean()
for t in ("S1", "S2", "S5"):
    for m, nm in (("MLP encoder", "MLP"), ("kNN regression (Harmony space)", "kNN"), ("OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)", "OT")): put(f"sec_{t}_{nm}", 100 * g9[(t, m)], "{:.0f}%", "step9_heldout_sections_S34_all.csv")
# ---- LYNX supplement
def lstat(run, a, sub): s = pd.read_csv(f"{R}{run}_stats.csv"); return float(s[(s.analysis.str.startswith(a)) & (s["subset"].str.startswith(sub))].value.iloc[0])
runs = {"he": ["lynx_he_on"], "null": ["lynx_null_on", "lynx_null_on_s43", "lynx_null_on_s44"]}
eta = {k: [lstat(r, "association of pseudotime with anatomical", "all cells") for r in v] for k, v in runs.items()}
put("lynx_eta_he", eta["he"][0], "{:.2f}", "lynx_he_on_stats.csv"); put("lynx_eta_null_lo", min(eta["null"]), "{:.2f}", "lynx_null_on*_stats.csv"); put("lynx_eta_null_hi", max(eta["null"]), "{:.2f}", "lynx_null_on*_stats.csv"); put("lynx_eta_null_mean", np.mean(eta["null"]), "{:.2f}", "lynx_null_on*_stats.csv")
# ---- constants (config / code) and external facts
K = {"n_genes_shared": ("347", "shared genes between the Xenium panel and the scRNA (log of 21_mlp_encoder.py runs)"), "n_simvi_genes": ("63", "data/simvi/genes.txt (10a_export_simvi_input.py)"), "n_excluded_genes": ("284", "347 minus 63 (logs of 21_mlp_encoder.py --genes excluded)"),
     "knn_k": ("15", "mlplib / 21_mlp_encoder.py"), "pca_dims": ("30", "21_mlp_encoder.py"), "latent_dims": ("20", "10b_run_simvi.py (n_spatial = n_intrinsic = 20)"), "grid": ("5", "config.yaml holdout.grid"), "repeats": ("5", "config.yaml holdout.repeats"),
     "alpha_conf": ("0.90", "18_conformal_outlier.py --alpha 0.1"), "edge_cap": ("50", "config.yaml graph (Delaunay edge cap, um)"), "calib_level": ("0.10", "18_conformal_outlier.py"), "simvi_epochs": ("100", "10b_run_simvi.py --epochs 100"),
     "lambda_mmd": ("1", "21_mlp_encoder.py --lam-mmd"), "a_lo": ("0.02", "structure weight grid of the positive control (07_ot_mapping.py --grid; STEP5B)"), "a_mid": ("0.1", "selected structure weight (config.yaml step5)"), "a_hi": ("0.5", "structure weight grid of the positive control"), "eps": ("0.1", "entropic epsilon (config.yaml step5)"), "landmarks": ("6,000", "config.yaml step5 landmarks"), "h1": ("256", "mlplib.Net"), "h2": ("128", "mlplib.Net"), "nats": ("1.0", "12_scrna_to_xenium.py abstention threshold"), "cmmd_repeats": ("3", "26_scrna_shift_eval.py --repeats 0 1 2"), "knn_flag": ("15", "18_conformal_outlier.py knn_score k"), "test_cells": ("8,000", "18_conformal_outlier.py (test sample)"),
     "cal_cells": ("15,000", "18_conformal_outlier.py"), "train_cells": ("40,000", "18_conformal_outlier.py")}
X = {"n_cells_atlas": ("729,307", "Sonpatki et al.; docs/notes/01_data.md (rows of xenium_4samples_meta.data.csv)"), "panel": ("348", "Xenium panel, Sonpatki et al."), "n_patients": ("4", "Sonpatki et al."), "gbmap_patients": ("240", "GBmap (Ruiz-Moreno et al.), approximate; proposal text"),
     "n_snu21": ("95,210", "docs/notes/02_graphs.md (annotated cells per section; derived from the authors' table, not in a results CSV)"), "n_s6": ("71,779", "docs/notes/02_graphs.md"), "n_s34": ("105,182", "docs/notes/02_graphs.md"), "n_snu33": ("265,316", "docs/notes/02_graphs.md"),
     "n_scrna_snu33": ("10,795", "scrna_diagnosis.csv n_scrna"), "tskga_marker": ("285", "docs/notes/01_data.md and the 10a_export_simvi_input.py console output (VM); not in results/")}
LOG = {"simvi_version": ("0.1.2", "simvi_env on the VM (pip freeze of that env is not in results/)"), "simvi_snu21_s": ("19,116", "VM log simvi_run_e100.log only; the local logs/simvi_run.log is the 50-epoch run (8,603 s); the figure appears only in docs/notes/07_encoder.md"), "simvi_snu33_h": ("32.5", "results/simvi_snu33_train.log (116,982 s)"), "simvi_snu18_h": ("2.6", "VM log simvi_snu18_train.log (not copied to results/)"), "simvi_snu25_h": ("5.8", "VM log simvi_snu25_train.log (not copied to results/)")}
for k, (v, s) in K.items(): V["K." + k] = v; SRC["K." + k] = s; CLASS["K." + k] = "CONFIG/CODE"
for k, (v, s) in X.items(): V["X." + k] = v; SRC["X." + k] = s; CLASS["X." + k] = "EXTERNAL/REPORT"
for k, (v, s) in LOG.items(): V["LOG." + k] = v; SRC["LOG." + k] = s; CLASS["LOG." + k] = "LOG-ONLY (flagged)"
# ---- render
tpl = open("final_report/manuscript_template.md").read(); used = {}
def sub(m):
    k = m.group(1)
    if k not in V: raise KeyError(f"template placeholder not computed: {k}")
    used[k] = V[k]; return "⟦" + V[k] + "⟧"
out = re.sub(r"\{([A-Za-z0-9_.+%-]+)\}", sub, tpl)
rows = [dict(key=k, value=V[k], cls=CLASS[k], source=SRC[k]) for k in used]; pd.DataFrame(rows).to_csv("final_report/number_audit.csv", index=False)
# scan for untagged numbers
body = re.sub(r"⟦[^⟧]*⟧", "", out)
ok = [r"Fig\. ?\d", r"Figure \d", r"Figures? \d(?:[–-]\d)?", r"\bS\d+\b", r"\bSNU\d+\b", r"\bBMCS ?4480\b", r"\bCOMS ?4762\b", r"\b20\d\d\b", r"\[\d+(?:[,–-]\d+)*\]", r"^#+ .*$", r"\bSection \d+(\.\d+)?", r"\bsections? \d(\.\d)?", r"\b\d\.\d(?= [A-Z][a-z]+ )", r"\bone\b", r"\bk = \d+\b", r"\bP\d+\b", r"10\.\d{4,}/[\w.]+", r"\b\d+ cells\b(?=.{0,0}$)", r"\bR²\b", r"\bR\$\^2\$"]
cl = body
for p in ok: cl = re.sub(p, " ", cl, flags=re.M)
un = []
for i, line in enumerate(cl.split("\n"), 1):
    for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?", line):
        un.append((i, m.group(0), line.strip()[:140]))
open("final_report/untraced_numbers.txt", "w").write("\n".join(f"line {i}: {n}   | {l}" for i, n, l in un))
out = out.replace("⟦", "").replace("⟧", "")
open("final_report/MANUSCRIPT_DRAFT.md", "w").write(out)
print(f"{len(used)} tagged numbers ({pd.Series([CLASS[k] for k in used]).value_counts().to_dict()}); untagged numeric tokens: {len(un)}")
