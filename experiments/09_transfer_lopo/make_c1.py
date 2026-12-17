from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 9 C1: cross-patient diagnosis of the LOPO loss

LOPO DM head exactly as R1 (pooled scaling; seeds as in R1, so the fractions reproduce R1). For every unseen patient and repeat the predictions for **all** cells of the unseen patient are saved (`cache_lopo_<patient>_<rep>.npy`, reused by C3). Per composition type: slope and intercept of the **true on the predicted** composition (ordinary least squares on the held-out block cells), the correlation r, and the variance of the true composition. Per patient: the same next to D4's domain AUC, flag rate and loss, plus the fraction of the ceiling that an **oracle per-type affine map** (fit on the held-out cells themselves, an upper bound, not deployable) would reach. If the loss is affine miscalibration, the oracle affine fraction recovers it; if it is low target variance, per-type variance explains the per-type R2; label inconsistency is checked in the second notebook (`step9_c1b_label_definitions.ipynb`)."""),
("code", lib + "\nTYPES11 = [\"OPC\", \"astrocyte\", \"endothelial\", \"fibroblast\", \"lymphoid\", \"microglia\", \"myeloid\", \"neoplastic\", \"neurons\", \"oligodendrocyte\", \"pericytes\"]\n"),
("code", """import os
rows, preds = [], {}
for unseen in PATS:
    others = [q for q in PATS if q != unseen]
    Xo = np.vstack([P[q]["X"] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); U = P[unseen]
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]
        rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
        mu, sd = stats(Xo[fit]); Zo = torch.tensor(zs(Xo, mu, sd)); net = train_dm(Zo, torch.tensor(Cnt), torch.tensor(No), fit, val, rep)
        pall = predict_dm(net, zs(U["X"], mu, sd)).astype(np.float32); np.save("cache_lopo_%s_%d.npy" % (unseen, rep), pall); p = pall[test]
        for j, t in enumerate(TYPES11):
            a, b = np.polyfit(p[:, j], y[:, j], 1) if p[:, j].std() > 1e-9 else (np.nan, y[:, j].mean())
            rows.append(dict(unseen=unseen, repeat=rep, type=t, slope=a, intercept=b, r=np.corrcoef(p[:, j], y[:, j])[0, 1] if p[:, j].std() > 1e-9 and y[:, j].std() > 1e-9 else np.nan, var_true=y[:, j].var(), var_pred=p[:, j].var(), mean_true=y[:, j].mean(), mean_pred=p[:, j].mean()))
        # oracle affine per type (fit on the same held-out cells): upper bound of what an affine recalibration could give
        pa = np.column_stack([np.polyval(np.polyfit(p[:, j], y[:, j], 1), p[:, j]) for j in range(11)])
        rows.append(dict(unseen=unseen, repeat=rep, type="_patient", fraction=r2(y, p) / U["ceil"], oracle_affine_fraction=r2(y, pa) / U["ceil"], within_cell_var_total=y.var(0).sum()))
        print(unseen, rep, "fraction %.3f | oracle affine %.3f | %.0fs" % (r2(y, p) / U["ceil"], r2(y, pa) / U["ceil"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_c1_calibration_raw.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
r1 = pd.read_csv("results_r1_lopo.csv"); lo = r1[r1.model == "DM, leave-one-patient-out (pooled scaling)"].groupby("unseen")[["fraction", "spearman", "false_alarm"]].mean(); wi = r1[r1.model == "DM, within patient"].groupby("unseen").fraction.mean()
chk = res[res.type == "_patient"].groupby("unseen").fraction.mean(); print("reproduces R1 (max abs diff of the mean fraction):", float((chk - lo.fraction).abs().max()))
dom = pd.read_csv("results_r4_labelshift.csv"); dom = dom[dom.model == "_domain"].groupby("unseen").domain_auc.mean()
tp = res[res.type != "_patient"].groupby(["unseen", "type"])[["slope", "intercept", "r", "var_true", "var_pred", "mean_true", "mean_pred"]].mean()
tp.to_csv("results_c1_per_type.csv"); print(tp.round(3).to_string())"""),
("code", """pat = res[res.type == "_patient"].groupby("unseen")[["fraction", "oracle_affine_fraction", "within_cell_var_total"]].mean()
sl = res[res.type != "_patient"].groupby("unseen").apply(lambda g: pd.Series(dict(mean_slope=g.slope.mean(), median_slope=g.slope.median(), mean_abs_intercept=g.intercept.abs().mean(), mean_r=g.r.mean())), include_groups=False)
T = pd.DataFrame(dict(domain_auc=dom, flag_rate=lo.false_alarm, within_fraction=wi, lopo_fraction=lo.fraction, loss=wi - lo.fraction, oracle_affine_fraction=pat.oracle_affine_fraction, spearman_lopo=lo.spearman)).join(sl).join(pat.within_cell_var_total.rename("sum_type_variance"))
T.to_csv("results_c1_patient_table.csv"); print(T.round(3).to_string())
tv = tp.var_true.unstack("type"); print("\\nvariance of the true composition per patient and type (held-out block cells):"); print(tv.round(4).to_string())
# does low per-type target variance go with low per-type r and slope?
tp2 = tp.reset_index(); print("\\nSpearman across the 44 patient-type cells: r vs var_true %.2f, slope vs var_true %.2f" % (tp2[["r", "var_true"]].corr(method="spearman").iloc[0, 1], tp2[["slope", "var_true"]].corr(method="spearman").iloc[0, 1]))"""),
]
build("step9_c1_lopo_diagnosis.ipynb", cells)
