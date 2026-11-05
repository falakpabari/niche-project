"""Is SNU33's high outlier-flag rate on its own held-out Xenium cells biological or technical?
Xenium vs Xenium, same platform, within matched subtype: per-patient counts per cell and genes detected per cell (technical depth),
and cross-validated AUC of a classifier separating each patient from the other three (shift in expression, depth-matched via log-normalization).
Usage: 25_xenium_patient_shift.py"""
import sys, os, numpy as np, pandas as pd, scanpy as sc
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4")
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet"))
SEC = {"SNU21": "SNU21", "SNU18": "S6", "SNU25": "S34", "SNU33": "SNU33"}; norm = lambda t: str(t).strip().lower()
rng = np.random.default_rng(0); blocks = {}; rows = []
for pat, sec in SEC.items():
    sub = tab[tab.section == sec].reset_index(drop=True); ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{HD}.h5ad")); ad = ad[sub.cell.values].copy()
    C = ad.layers["counts"]; C = C.toarray() if hasattr(C, "toarray") else np.asarray(C); tot = C.sum(1); det = (C > 0).sum(1)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad); X = np.asarray(ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32)
    st = sub.subtype.map(norm).values
    for t in ["mac_5_1_2", "mg_1_1", "all_myeloid"]:
        mk = np.ones(len(st), bool) if t == "all_myeloid" else (st == t)
        if mk.sum() < 200: continue
        ix = rng.choice(np.where(mk)[0], min(4000, mk.sum()), replace=False); blocks[(pat, t)] = X[ix]
        rows.append(dict(patient=pat, subtype=t, n=int(mk.sum()), median_counts=float(np.median(tot[mk])), median_genes_detected=float(np.median(det[mk]))))
    print(pat, "loaded", flush=True)
out = pd.DataFrame(rows)
for t in ["mac_5_1_2", "mg_1_1", "all_myeloid"]:
    for pat in SEC:
        if (pat, t) not in blocks: continue
        pos = blocks[(pat, t)]; neg = np.vstack([blocks[(q, t)][:len(pos) // 3 + 1] for q in SEC if q != pat and (q, t) in blocks])
        Xa = np.vstack([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; Z = PCA(30, random_state=0).fit_transform((Xa - Xa.mean(0)) / (Xa.std(0) + 1e-6))
        auc = roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=300, class_weight="balanced"), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
        out.loc[(out.patient == pat) & (out.subtype == t), "auc_patient_vs_other3"] = auc
out.to_csv(P(cfg, "results", "xenium_patient_shift.csv"), index=False); print(out.round(3).to_string())
