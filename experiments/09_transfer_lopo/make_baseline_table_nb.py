from nbtools import build
cells = [
("md", """# STEP 9: ridge and ENVI baselines, SNU21 composition target

Collects `results_baseline_ridge.csv` (ridge, five repeats, block and random; `baseline_ridge.ipynb`) and `results_baseline_envi.csv` (ENVI, five block folds; `make_baseline_envi.py`, run with the isolated environment because ENVI needs older jax and numpy than the main environment; it trained in two processes, folds 0 to 2 and folds 3 and 4, because the first process died on fold 3 without an error message, probably from memory), next to the kNN, MLP and DM results of the same folds and ceilings. ENVI was run with default settings (10,000 steps, batch 128, latent 512, k = 8 nearest spatial neighbors for its niche, 64 COVET genes, 347 shared genes in place of the 2,048 highly variable genes it could use). Inputs differ from a default run in two ways: the Xenium side is the raw counts of all 95,210 cells of the SNU21 section outside the held-out tiles (all cell types, `src/43_export_envi_input.py`), and the matched scRNA (1,287 cells) exists in this repository only as log1p of counts per 10,000, so ENVI received expm1 of it, rounded, as pseudo-counts."""),
("code", """import json, pandas as pd, numpy as np
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
rt = pd.read_csv("results_baseline_ridge_table.csv").set_index("regime"); rr = pd.read_csv("results_baseline_ridge.csv"); en = pd.read_csv("results_baseline_envi.csv"); dmt = json.load(open("results_baseline_dm_time.json"))["dm_train_seconds_fold0"]
T = pd.DataFrame([
 dict(method="ridge on 347 genes", block_fraction=rt.loc["block", "ridge_fraction"], block_sd=rt.loc["block", "ridge_fraction_sd"], block_spearman=rt.loc["block", "ridge_spearman"], random_fraction=rt.loc["random", "ridge_fraction"], random_spearman=rt.loc["random", "ridge_spearman"], train_seconds=rt.loc["block", "ridge_seconds"]),
 dict(method="kNN regression", block_fraction=rt.loc["block", "knn_fraction"], block_sd=rt.loc["block", "knn_fraction_sd"], block_spearman=rt.loc["block", "knn_spearman"], random_fraction=rt.loc["random", "knn_fraction"], random_spearman=rt.loc["random", "knn_spearman"], train_seconds=np.nan),
 dict(method="MLP", block_fraction=rt.loc["block", "mlp_fraction"], block_sd=np.nan, block_spearman=rt.loc["block", "mlp_spearman"], random_fraction=rt.loc["random", "mlp_fraction"], random_spearman=rt.loc["random", "mlp_spearman"], train_seconds=np.nan),
 dict(method="DM head", block_fraction=rt.loc["block", "dm_fraction"], block_sd=np.nan, block_spearman=rt.loc["block", "dm_spearman"], random_fraction=rt.loc["random", "dm_fraction"], random_spearman=rt.loc["random", "dm_spearman"], train_seconds=dmt),
 dict(method="ENVI, own niche reconstruction (cell-type niche)", block_fraction=en.niche_fraction.mean(), block_sd=en.niche_fraction.std(), block_spearman=en.niche_spearman.mean(), random_fraction=np.nan, random_spearman=np.nan, train_seconds=en.seconds_total.mean()),
 dict(method="ENVI latent + ridge head on paired cells", block_fraction=en.head_fraction.mean(), block_sd=en.head_fraction.std(), block_spearman=en.head_spearman.mean(), random_fraction=np.nan, random_spearman=np.nan, train_seconds=en.seconds_total.mean())])
T.to_csv("results_baselines_table.csv", index=False); print(T.round(3).to_string(index=False))
print("\\nENVI per fold:"); print(en[["fold", "seconds_train", "seconds_total", "niche_fraction", "niche_spearman", "niche_r2_vs_knn8", "head_fraction", "head_spearman", "ridge_alpha"]].round(3).to_string(index=False))
print("\\nENVI niche target (8 nearest cells) against Delaunay-50 composition, R2: %.3f; ENVI niche reconstruction against its own target, R2: %.3f" % (en.knn8_r2_vs_delaunay.mean(), en.niche_r2_vs_knn8.mean()))"""),
]
build("baselines_table.ipynb", cells)
