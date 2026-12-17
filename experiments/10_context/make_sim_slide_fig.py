"""Larger-font version of patient_similarity.png for the final slides (same PCA, UMAP and numbers; reads results_patient_similarity.csv)."""
exec(open("lopo_lib.py").read())
import sklearn.utils.validation as _V, sklearn.utils as _U
_orig = _V.check_array
def _ca(*a, **k):
    if "force_all_finite" in k: k["ensure_all_finite"] = k.pop("force_all_finite")
    return _orig(*a, **k)
_V.check_array = _ca; _U.check_array = _ca
import umap, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
rng = np.random.default_rng(0); Xall = np.vstack([P[p]["X"] for p in PATS]); mu, sd = stats(Xall); pca = PCA(30, random_state = 0).fit(zs(Xall, mu, sd)); PC = {p: pca.transform(zs(P[p]["X"], mu, sd)) for p in PATS}
sub = {p: rng.choice(len(PC[p]), 15000, replace = False) for p in PATS}; Z = np.vstack([PC[p][sub[p]] for p in PATS]); lab = np.concatenate([[p] * 15000 for p in PATS]); emb = umap.UMAP(n_neighbors = 30, min_dist = 0.3, random_state = 0).fit_transform(Z)
T = pd.read_csv("results_patient_similarity.csv", index_col = 0); cols = {"SNU18": "#c0392b", "SNU21": "#2980b9", "SNU25": "#27ae60", "SNU33": "#8e44ad"}
plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans"}); fig, axes = plt.subplots(1, 2, figsize = (10.2, 4.3), gridspec_kw = {"width_ratios": [1.15, 1]}); o = rng.permutation(len(emb))
for p in PATS: m = lab[o] == p; axes[0].scatter(emb[o][m, 0], emb[o][m, 1], s = 1.4, color = cols[p], alpha = 0.5, label = p, rasterized = True)
axes[0].legend(markerscale = 8, frameon = False, fontsize = 12, loc = "lower left"); axes[0].set_title("Myeloid cells, colored by patient", fontsize = 14); axes[0].set_xticks([]); axes[0].set_yticks([])
for p in PATS: axes[1].scatter(T.loc[p, "centroid_distance_to_pooled_training"], T.loc[p, "LOPO_loss"], s = 160, color = cols[p]); axes[1].annotate(p, (T.loc[p, "centroid_distance_to_pooled_training"], T.loc[p, "LOPO_loss"]), xytext = (8, 5), textcoords = "offset points", fontsize = 13)
axes[1].set_xlabel("expression distance to the training patients"); axes[1].set_ylabel("loss on a new patient"); axes[1].spines[["top", "right"]].set_visible(False); axes[1].set_title("Farther patient, bigger loss", fontsize = 14)
plt.tight_layout(); plt.savefig("../../final_report/slides/patient_similarity_slide.png", dpi = 200); print("saved")
