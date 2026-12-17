from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# Patient similarity (SNU21 pipeline, myeloid cells of all four patients)

PCA (30 components) on the pooled-standardized 347 genes, fit on all four patients. Reported: UMAP colored by patient (15,000 cells per patient); per-patient **silhouette** by patient label in the PC space (2,500 cells per patient); for each leave-one-patient-out fold the **domain AUC** of a logistic classifier (training patients vs the held-out patient, 5-fold cross-validated, 4,000 cells per class) on the 30 PCs and on the 128-d hidden layer of the DM head trained on that fold's three training patients (repeat 0); and a table of **expression distance** from each held-out patient to the pooled training patients: distance between the held-out centroid and the mean of the three training-patient centroids in PC space, the mean of the three centroid-to-centroid distances, and the MMD (multi-scale RBF, 3,000 cells each side) in PC space. The LOPO loss is the within-patient DM fraction minus the LOPO DM fraction (R1)."""),
("code", lib),
("code", """from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import sklearn.utils.validation as _V, sklearn.utils as _U
_orig = _V.check_array
def _ca(*a, **k):
    if "force_all_finite" in k: k["ensure_all_finite"] = k.pop("force_all_finite")
    return _orig(*a, **k)
_V.check_array = _ca; _U.check_array = _ca                       # umap-learn 0.5.7 passes an argument that this scikit-learn renamed
import umap
rng = np.random.default_rng(0); Xall = np.vstack([P[p]["X"] for p in PATS]); pat = np.concatenate([[p] * len(P[p]["X"]) for p in PATS]); mu, sd = stats(Xall); pca = PCA(30, random_state = 0).fit(zs(Xall, mu, sd)); PC = {p: pca.transform(zs(P[p]["X"], mu, sd)) for p in PATS}; print("variance explained by 30 PCs: %.2f" % pca.explained_variance_ratio_.sum())
# ---- UMAP
sub = {p: rng.choice(len(PC[p]), 15000, replace = False) for p in PATS}; Z = np.vstack([PC[p][sub[p]] for p in PATS]); lab = np.concatenate([[p] * 15000 for p in PATS]); emb = umap.UMAP(n_neighbors = 30, min_dist = 0.3, random_state = 0).fit_transform(Z)
# ---- silhouette
ss = {p: rng.choice(len(PC[p]), 2500, replace = False) for p in PATS}; Zs = np.vstack([PC[p][ss[p]] for p in PATS]); ls = np.concatenate([[p] * 2500 for p in PATS]); sil = silhouette_samples(Zs, ls); SIL = {p: float(sil[ls == p].mean()) for p in PATS}; print("silhouette by patient label:", {p: round(v, 3) for p, v in SIL.items()}, "overall %.3f" % sil.mean())
# ---- distances and MMD
def mmd2(a, b, scales = (0.5, 1.0, 2.0, 4.0)):
    d = a.shape[1]; a = torch.tensor(a / d ** 0.5, dtype = torch.float32); b = torch.tensor(b / d ** 0.5, dtype = torch.float32); x = torch.cat([a, b]); D2 = torch.cdist(x, x) ** 2; K = sum(torch.exp(-D2 / (2 * s * s)) for s in scales); n = len(a)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())
cent = {p: PC[p].mean(0) for p in PATS}; rows = []
for u in PATS:
    others = [q for q in PATS if q != u]; pooled_c = np.mean([cent[q] for q in others], 0); a = PC[u][rng.choice(len(PC[u]), 3000, replace = False)]; b = np.vstack([PC[q][rng.choice(len(PC[q]), 1000, replace = False)] for q in others])
    rows.append(dict(held_out = u, centroid_distance_to_pooled_training = float(np.linalg.norm(cent[u] - pooled_c)), mean_distance_to_each_training_centroid = float(np.mean([np.linalg.norm(cent[u] - cent[q]) for q in others])), MMD = mmd2(a, b), silhouette_by_patient = SIL[u]))
T = pd.DataFrame(rows).set_index("held_out")
# ---- domain AUC on PCs and on the DM hidden layer, per LOPO fold
def domain_auc(Fu, Fo, seed = 0):
    r = np.random.default_rng(seed); Fu = Fu[r.choice(len(Fu), 4000, replace = False)]; Fo = Fo[r.choice(len(Fo), 4000, replace = False)]; X_ = np.vstack([Fu, Fo]); y_ = np.r_[np.ones(len(Fu)), np.zeros(len(Fo))]; X_ = (X_ - X_.mean(0)) / (X_.std(0) + 1e-6)
    pr = cross_val_predict(LogisticRegression(max_iter = 500, C = 0.1), X_, y_, cv = StratifiedKFold(5, shuffle = True, random_state = seed), method = "decision_function"); return float(roc_auc_score(y_, pr))
auc_pc, auc_h = {}, {}
for u in PATS:
    others = [q for q in PATS if q != u]; Xo = np.vstack([P[q]["X"] for q in others]); Co = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); order = np.random.default_rng(7).permutation(len(Xo)); val, fit = order[:1000], order[1000:]; m_, s_ = stats(Xo[fit])
    net = train_dm(torch.tensor(zs(Xo, m_, s_)), torch.tensor(Co), torch.tensor(No), fit, val, 0)
    with torch.no_grad(): Hu = net[:5](torch.tensor(zs(P[u]["X"], m_, s_))).numpy(); Ho = net[:5](torch.tensor(zs(Xo, m_, s_))).numpy()
    auc_pc[u] = domain_auc(PC[u], np.vstack([PC[q] for q in others])); auc_h[u] = domain_auc(Hu, Ho); print(u, "domain AUC: PCs %.3f, DM hidden layer %.3f" % (auc_pc[u], auc_h[u]), flush = True)
T["domain_AUC_PCs"] = pd.Series(auc_pc); T["domain_AUC_DM_hidden"] = pd.Series(auc_h)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv").groupby(["unseen", "model"]).fraction.mean(); T["within_patient_DM"] = [r1[(p, "DM, within patient")] for p in T.index]; T["LOPO_DM"] = [r1[(p, "DM, leave-one-patient-out (pooled scaling)")] for p in T.index]; T["LOPO_loss"] = T.within_patient_DM - T.LOPO_DM
g0b = pd.read_csv("results_g0b_table.csv"); g0b = g0b[g0b.variant == "annulus 100 + ring 100-200"].set_index("unseen").lopo; T["LOPO_DM_with_true_label_context"] = [g0b[p] for p in T.index]
T.to_csv("results_patient_similarity.csv"); pd.set_option("display.width", 250); print(T.round(3).T.to_string())
rho = pd.Series(T.centroid_distance_to_pooled_training).corr(T.LOPO_loss, method = "spearman"); print("Spearman, centroid distance vs LOPO loss (4 points): %.2f" % rho)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cols = {"SNU18": "#c0392b", "SNU21": "#2980b9", "SNU25": "#27ae60", "SNU33": "#8e44ad"}
fig, axes = plt.subplots(1, 2, figsize = (11, 4.4), gridspec_kw = {"width_ratios": [1.25, 1]})
o = rng.permutation(len(emb))
for p in PATS: m = lab[o] == p; axes[0].scatter(emb[o][m, 0], emb[o][m, 1], s = 1.2, color = cols[p], alpha = 0.5, label = p, rasterized = True)
axes[0].legend(markerscale = 8, frameon = False, fontsize = 8); axes[0].set_title("UMAP of myeloid cells (30 PCs, 15,000 per patient)", fontsize = 9); axes[0].set_xticks([]); axes[0].set_yticks([])
for p in PATS: axes[1].scatter(T.loc[p, "centroid_distance_to_pooled_training"], T.loc[p, "LOPO_loss"], s = 90, color = cols[p]); axes[1].annotate(p, (T.loc[p, "centroid_distance_to_pooled_training"], T.loc[p, "LOPO_loss"]), xytext = (6, 4), textcoords = "offset points", fontsize = 9)
axes[1].set_xlabel("expression distance: held-out centroid to pooled training (30 PCs)"); axes[1].set_ylabel("LOPO loss (within-patient DM minus LOPO DM)"); axes[1].spines[["top", "right"]].set_visible(False); axes[1].set_title("Loss against expression distance (4 patients)", fontsize = 9)
plt.tight_layout(); plt.savefig("patient_similarity.png", dpi = 170)"""),
]
build("patient_similarity.ipynb", cells)
