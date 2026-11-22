from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 9 C3: per-patient calibration of the LOPO DM predictions

The LOPO DM predictions of C1 (pooled scaling, same models as R1) are recalibrated with a per-type affine map, true = a + b x predicted, fitted by least squares on **200 random paired cells of the unseen patient** (cells with measured composition, drawn from the patient's non-test blocks of that fold, so the 200 never overlap the held-out cells that are scored). The map is applied to the held-out block cells' predictions, clipped to [0, 1] (no renormalization). Five random draws of the 200 for each of the five LOPO folds, 25 values per patient. A shift-only variant (a + predicted, with a the mean residual of the 200 cells) is shown too, since a slope fitted on 200 cells is noisy for rare types. Reference columns: R1 LOPO and within-patient, and the oracle affine fit on the held-out cells (C1; upper bound)."""),
("code", lib),
("code", """rows = []
for unseen in PATS:
    U = P[unseen]
    for rep in range(5):
        pall = np.load("cache_lopo_%s_%d.npy" % (unseen, rep)); test = np.where(U["hold"][:, rep])[0]; pool = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]; p = pall[test]
        for d in range(5):
            draw = np.random.default_rng(10000 * rep + d + 31).choice(pool, 200, replace=False); pd_, yd = pall[draw], U["comp"][draw]
            pa = np.empty_like(p); ps = np.empty_like(p)
            for j in range(11):
                if pd_[:, j].std() > 1e-9: a, b = np.polyfit(pd_[:, j], yd[:, j], 1)[::-1]
                else: a, b = yd[:, j].mean() - pd_[:, j].mean(), 1.0
                pa[:, j] = np.clip(a + b * p[:, j], 0, 1); ps[:, j] = np.clip(p[:, j] + (yd[:, j] - pd_[:, j]).mean(), 0, 1)
            rows.append(dict(unseen=unseen, repeat=rep, draw=d, uncorrected=r2(y, p) / U["ceil"], affine200=r2(y, pa) / U["ceil"], shift200=r2(y, ps) / U["ceil"], sp_uncorrected=spearman_mean(p, y), sp_affine=spearman_mean(pa, y), sp_shift=spearman_mean(ps, y)))
    print(unseen, "done", flush=True)
res = pd.DataFrame(rows); res.to_csv("results_c3_calibration.csv", index=False)"""),
("code", """pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
r1 = pd.read_csv("results_r1_lopo.csv"); g1 = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); c1 = pd.read_csv("results_c1_patient_table.csv").set_index("unseen")
m = res.groupby("unseen").mean(numeric_only=True); sd = res.groupby("unseen")[["affine200", "shift200"]].std()
T = pd.DataFrame({"within-patient DM (R1)": g1.xs("DM, within patient", level=1).fraction, "LOPO DM (R1)": g1.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "LOPO + shift from 200 cells": m.shift200, "LOPO + affine from 200 cells": m.affine200, "oracle affine on test cells (C1)": c1.oracle_affine_fraction,
                  "Spearman LOPO": m.sp_uncorrected, "Spearman after affine": m.sp_affine, "Spearman within (R1)": g1.xs("DM, within patient", level=1).spearman})
T.to_csv("results_c3_table.csv"); print(T.round(3).T.to_string()); print("\\nsd over the 25 draws:"); print(sd.round(3).to_string())
print("\\ncheck: uncorrected equals R1 (max abs diff):", float((m.uncorrected - g1.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction).abs().max()))"""),
]
build("step9_c3_calibration.ipynb", cells)
