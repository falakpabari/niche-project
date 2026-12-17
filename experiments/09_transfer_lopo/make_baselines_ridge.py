from nbtools import build
lib = open("lopo_lib.py").read().replace("torch.set_num_threads(6)", "torch.set_num_threads(6)")
cells = [
("md", """# STEP 9: ridge regression baseline (SNU21, composition target)

Ridge regression from the 347 standardized genes (training-cell mean and s.d., clipped at 10, as for the MLP and DM head) to the Delaunay-50 composition of the 34,321 SNU21 myeloid cells, trained on all training cells of each fold, `sklearn.linear_model.RidgeCV` (alpha from 10^-1 to 10^4, 11 values, one alpha for all 11 outputs chosen by inner 5-fold cross-validation on the squared error). Same folds as every SNU21 result (`block_holdout_rep0..4`, `random_holdout_rep0..4` of `xenium_meta.csv`), five repeats each, scored as R2 over the regime's split-half ceiling from `ceiling.json` (block 0.411, random 0.432) and Spearman (mean over types). The kNN regression (PCA-30, k = 15) is recomputed here on the same folds; the MLP and DM numbers (all training cells) are read from `results_r2b_vs_mlp_flow.csv`, which uses the same folds and ceilings."""),
("code", lib),
("code", """from sklearn.linear_model import RidgeCV
SN = "../../notebook_data/snu21/"; Xs = np.load(SN + "xenium_expr.npy"); Ys = np.load(SN + "xenium_composition.npy"); Ms = pd.read_csv(SN + "xenium_meta.csv"); CE = json.load(open(SN + "ceiling.json"))["composition"]
print("cells", Xs.shape, "ceilings", {k: round(v["mean"], 3) for k, v in CE.items()})
rows = []
for regime in ["block", "random"]:
    ceil = CE[regime]["mean"]
    for rep in range(5):
        t0 = time.time(); hold = Ms["%s_holdout_rep%d" % (regime, rep)].values == 1; te, tr = np.where(hold)[0], np.where(~hold)[0]; mu, sd = stats(Xs[tr]); Ztr, Zte = zs(Xs[tr], mu, sd), zs(Xs[te], mu, sd); y = Ys[te]
        rg = RidgeCV(alphas=np.logspace(-1, 4, 11), cv=5, scoring="neg_mean_squared_error").fit(Ztr, Ys[tr]); pr = np.clip(rg.predict(Zte), 0, 1); t_r = time.time() - t0
        pk = knn_predict(Ztr, Ys[tr], Zte)
        rows.append(dict(regime=regime, repeat=rep, ridge_alpha=float(rg.alpha_), ridge_seconds=t_r, ridge_r2=r2(y, pr), ridge_fraction=r2(y, pr) / ceil, ridge_spearman=spearman_mean(pr, y), ridge_r2_unclipped=r2(y, rg.predict(Zte)), knn_r2=r2(y, pk), knn_fraction=r2(y, pk) / ceil, knn_spearman=spearman_mean(pk, y)))
        print(regime, rep, "alpha %g | ridge fraction %.3f Spearman %.3f | kNN fraction %.3f | %.0fs" % (rg.alpha_, rows[-1]["ridge_fraction"], rows[-1]["ridge_spearman"], rows[-1]["knn_fraction"], t_r), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_baseline_ridge.csv", index=False)"""),
("code", """pd.set_option("display.width", 220)
vm = pd.read_csv("results_r2b_vs_mlp_flow.csv"); vm = vm[vm.n.astype(str) == "all"].groupby("regime")[["mlp_fraction", "mlp_spearman", "dm_fraction", "dm_spearman"]].mean()
g = res.groupby("regime")[["ridge_fraction", "ridge_spearman", "knn_fraction", "knn_spearman", "ridge_alpha", "ridge_seconds"]].mean(); sd_ = res.groupby("regime")[["ridge_fraction", "knn_fraction"]].std().add_suffix("_sd")
T = g.join(sd_).join(vm); T.to_csv("results_baseline_ridge_table.csv"); print(T.round(3).T.to_string())"""),
]
build("baseline_ridge.ipynb", cells)
