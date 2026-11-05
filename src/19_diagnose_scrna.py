"""Diagnose why the scRNA -> Xenium niche mapping fails for SNU33 (and how the other patients differ): composition difference or platform shift?
(a) subtype composition of the myeloid populations (Xenium vs scRNA): total variation and Jensen-Shannon divergence;
(b) expression: correlation across genes of the matched-subtype mean profiles between platforms; cross-validated AUC of a classifier separating the platforms (overall and within subtype);
(c) decomposition of the niche-share mismatch from the by-subtype mapping results: TV(predicted, true) = effect of composition vs of the within-subtype mapping.
Usage: 19_diagnose_scrna.py"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); R0 = cfg["paths"]["root"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); S5 = cfg["step5"]
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet"))
SD = os.path.join(R0, "data", "scrna"); M = sp.load_npz(os.path.join(SD, "scrna_subset.npz")).tocsr(); genes_s = open(os.path.join(SD, "genes.txt")).read().split("\n"); meta = pd.read_csv(os.path.join(SD, "meta.csv"), index_col=0)
myel = {"microglia", "macrophage", "monocyte", "DC", "granulocyte"}; PAT = {"SNU21": ("SNU21", ["SNU21", "SNU21accutase"]), "SNU18": ("S6", ["SNU18"]), "SNU25": ("S34", ["SNU25"]), "SNU33": ("SNU33", ["SNU33"])}
norm = lambda t: str(t).strip().lower().replace("granulocytes", "granulocyte")
rows, comp_rows, expr_rows = [], [], []
for pat, (sec, ids) in PAT.items():
    sub = tab[tab.section == sec].reset_index(drop=True); ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{HD}.h5ad")); ad = ad[sub.cell.values].copy(); ad.X = ad.layers["counts"].copy(); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    Xx = np.asarray(ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32); genes_x = list(ad.var_names)
    keep = np.where(meta.ID1.isin(ids).values & meta["Major.celltype"].isin(myel).values)[0]; m = meta.iloc[keep]; shared = [g for g in genes_x if g in set(genes_s)]
    Ms = M[keep][:, [genes_s.index(g) for g in shared]].toarray(); cpm = np.where(Ms > 0, np.power(2.0, Ms), 0.0); cpm = cpm / np.maximum(cpm.sum(1, keepdims=True), 1e-9) * 1e4; Xs = np.log1p(cpm).astype(np.float32); Xx = Xx[:, [genes_x.index(g) for g in shared]]
    tx = sub.subtype.map(norm).values; ts = m["celltype"].map(norm).values
    # (a) subtype composition
    allt = sorted(set(tx) | set(ts)); px = np.array([(tx == t).mean() for t in allt]); ps = np.array([(ts == t).mean() for t in allt])
    for t, a, b in zip(allt, px, ps): comp_rows.append(dict(patient=pat, subtype=t, xenium_share=a, scrna_share=b))
    sharedt = [t for t in allt if (tx == t).sum() >= 20 and (ts == t).sum() >= 10]
    # (b) matched-subtype mean profile correlation; platform classifier AUC
    cors = {t: np.corrcoef(Xx[tx == t].mean(0), Xs[ts == t].mean(0))[0, 1] for t in sharedt}
    allx = np.vstack([Xx, Xs]); lab = np.r_[np.zeros(len(Xx)), np.ones(len(Xs))]; rng = np.random.default_rng(0); sx = rng.choice(len(Xx), min(len(Xx), 6000), replace=False); sel = np.r_[sx, len(Xx) + np.arange(len(Xs))]
    Z = PCA(30, random_state=0).fit_transform((allx[sel] - allx[sel].mean(0)) / (allx[sel].std(0) + 1e-6)); y = lab[sel]
    cv = StratifiedKFold(5, shuffle=True, random_state=0); auc = roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=300, class_weight="balanced"), Z, y, cv=cv, method="predict_proba")[:, 1])
    auc_t = {}
    tt = np.r_[tx[sx], ts]
    for t in sharedt:
        mk = tt == t; yt = y[mk]
        if yt.sum() >= 15 and (1 - yt).sum() >= 15: auc_t[t] = roc_auc_score(yt, cross_val_predict(LogisticRegression(max_iter=300, class_weight="balanced"), Z[mk], yt, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
    for t in sharedt: expr_rows.append(dict(patient=pat, subtype=t, n_xenium=int((tx == t).sum()), n_scrna=int((ts == t).sum()), mean_profile_corr=cors[t], platform_auc_within_subtype=auc_t.get(t, np.nan)))
    # (c) decomposition from the by-subtype mapping tables
    bs = pd.read_csv(P(cfg, "results", f"step6_scrna_{pat}_by_subtype.csv")); bs["subtype"] = bs.subtype.map(norm); pc = [c for c in bs.columns if c.startswith("pred_scrna_niche")]; tc = [c for c in bs.columns if c.startswith("true_xenium_niche")]
    wx = bs.n_xenium / bs.n_xenium.sum(); ws = bs.n_scrna / bs.n_scrna.sum(); Pm = bs[pc].to_numpy(); Tm = bs[tc].to_numpy(); tv = lambda a, b: 0.5 * np.abs(a - b).sum()
    P_s = (ws.values[:, None] * Pm).sum(0); T_x = (wx.values[:, None] * Tm).sum(0); M_ = (wx.values[:, None] * Pm).sum(0); E_ = (ws.values[:, None] * Tm).sum(0)
    rows.append(dict(patient=pat, n_xenium=len(Xx), n_scrna=len(Xs), subtype_tv=0.5 * np.abs(px - ps).sum(), subtype_js=float(jensenshannon(px, ps) ** 2), mean_profile_corr_shared=float(np.mean(list(cors.values()))), platform_auc_all=auc, platform_auc_within_subtype_mean=float(np.mean(list(auc_t.values()))) if auc_t else np.nan,
                     n_shared_subtypes=len(sharedt), share_of_scrna_in_shared_subtypes=float(ws.sum() * 0 + np.mean([ts == t for t in sharedt]).sum() if False else sum((ts == t).mean() for t in sharedt)), tv_pred_vs_true=tv(P_s, T_x),
                     tv_pred_vs_composition_matched_pred=tv(P_s, M_), tv_composition_matched_pred_vs_true=tv(M_, T_x), tv_pred_vs_expected_under_true_mapping=tv(P_s, E_), tv_expected_vs_true=tv(E_, T_x)))
    print(pat, "done", flush=True)
D = pd.DataFrame(rows); D.to_csv(P(cfg, "results", "scrna_diagnosis.csv"), index=False); pd.DataFrame(comp_rows).to_csv(P(cfg, "results", "scrna_subtype_composition.csv"), index=False); pd.DataFrame(expr_rows).to_csv(P(cfg, "results", "scrna_subtype_expression.csv"), index=False)
print(D.round(3).T.to_string())
