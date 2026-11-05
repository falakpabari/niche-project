"""Step 9: within-patient held-out-section test. Train on one SNU25 section (S34) and predict the neighborhood composition of the cells of the other SNU25 sections (S1, S2, S5),
with cell-type-only, kNN regression (Harmony space), the MLP encoder and the fused-GW OT mapping (same best config as before); R2 as a fraction of each test section's noise ceiling.
5 repeats = different random test-cell samples (7,000 cells), landmark draws and MLP seeds. Usage: 20_heldout_sections.py [--train S34] [--test S1 S2 S5]"""
import sys, os, time, argparse, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, harmonypy as hm
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
import otlib
ap = argparse.ArgumentParser(); ap.add_argument("--train", default="S34"); ap.add_argument("--test", nargs="*", default=["S1", "S2", "S5"]); ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--n-test", type=int, default=7000); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--genes", default="all", choices=["all", "myeloid63"]); a = ap.parse_args()
cfg = load_config(); ctx = setup(cfg); otlib.configure(cfg); S5 = cfg["step5"]; HG = chash(cfg, "data", "graph"); LV = cfg["niches"]["label_level"]
tr_d = load_xenium(cfg, ctx, a.train); tests = {s: load_xenium(cfg, ctx, s) for s in a.test}; genes = tr_d["genes"]; types = ctx["types"][:-1]
if a.genes == "myeloid63":
    keepg = set(open(os.path.join(cfg["paths"]["root"], "data", "simvi", "genes.txt")).read().split("\n")); cols = [j for j, g in enumerate(genes) if g in keepg]; tr_d["X"] = tr_d["X"][:, cols]
    for t_ in tests.values(): t_["X"] = t_["X"][:, cols]
    print("input genes:", len(cols), flush=True)
def ceiling_sb(section, cell_ids, nperm=10):
    """Spearman-Brown reliability of the Delaunay-50 composition for the given cells (labeled neighbors split at random into halves)."""
    full = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad"), backed="r"); obs = full.obs; pos = obs.index.get_indexer(cell_ids); tix = {t: i for i, t in enumerate(types)}
    lab = obs[LV].astype(str).map(lambda t: tix.get(t, -1)).values; A = sp.load_npz(P(cfg, "intermediate", "graphs", f"{section}_delaunay_50_{HG}.npz")).tocsr(); rng = np.random.default_rng(0); r2s, rs = [], []
    lists = [lab[A.indices[A.indptr[i]:A.indptr[i + 1]]] for i in pos]; lists = [t[t >= 0] for t in lists]
    for _ in range(nperm):
        HA = np.zeros((len(lists), len(types))); HB = np.zeros_like(HA); ok = np.zeros(len(lists), bool)
        for i, t in enumerate(lists):
            m = len(t)
            if m < 2: continue
            p = rng.permutation(m); h = m // 2; np.add.at(HA[i], t[p[:h]], 1.0 / h); np.add.at(HB[i], t[p[h:2 * h]], 1.0 / h); ok[i] = True
        Aa, Bb = HA[ok], HB[ok]; rs.append(float(np.corrcoef((Aa - Aa.mean(0)).ravel(), (Bb - Bb.mean(0)).ravel())[0, 1]))
    r = float(np.mean(rs)); return 2 * r / (1 + r)
res = []; res_path = P(cfg, "results", f"step9_heldout_sections_{a.train}_{a.genes}.csv")
for rep in range(a.repeats):
    rng = np.random.default_rng(rep); Xtr = tr_d["X"]; mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; z = lambda A: np.clip((A - mu) / sd, -10, 10).astype(np.float32)
    pca = PCA(ctx["S4"]["n_pcs"], random_state=0).fit(z(Xtr)); Ptr = pca.transform(z(Xtr)); comp_tr = tr_d["comp"]; Ym, Ys = comp_tr.mean(0), comp_tr.std(0) + 1e-6
    t0 = time.time(); net, _ = train_mlp(z(Xtr), ((comp_tr - Ym) / Ys).astype(np.float32), None, "none", 0, 40, seed=rep, threads=a.threads); t_mlp = time.time() - t0
    lm = np.sort(rng.choice(len(Xtr), min(S5["landmarks"], len(Xtr)), replace=False))
    for tsec, td in tests.items():
        te = np.sort(rng.choice(len(td["X"]), min(a.n_test, len(td["X"])), replace=False)); Xte = td["X"][te]; Y = td["comp"][te]; ceil = ceiling_sb(tsec, td["sub"].cell.values[te])
        Pte = pca.transform(z(Xte)); allP = np.vstack([Ptr, Pte]); ho = hm.run_harmony(allP, pd.DataFrame({"batch": ["train"] * len(Ptr) + ["test"] * len(Pte)}), "batch", max_iter_harmony=10, verbose=False)
        E = np.asarray(ho.Z_corr); E = E.T if E.shape[0] == allP.shape[1] else E; Etr, Ete = E[:len(Ptr)], E[len(Ptr):]
        out = {}; t0 = time.time(); nb = NearestNeighbors(n_neighbors=15).fit(Etr).kneighbors(Ete)[1]; out["kNN regression (Harmony space)"] = (comp_tr[nb].mean(1), time.time() - t0)
        mean_by = pd.DataFrame(comp_tr).groupby(tr_d["sub"].subtype.astype(str).str.strip().values).mean(); sub_te = td["sub"].subtype.astype(str).str.strip().values[te]; out["cell-type-only"] = (mean_by.reindex(sub_te).fillna(pd.DataFrame(comp_tr).mean()).values, 0.0)
        t0 = time.time(); Pm, _ = predict(net, z(Xte)); out["MLP encoder"] = (Pm * Ys + Ym, t_mlp + time.time() - t0)
        t0 = time.time(); T = otlib.map_cells(Ete, Etr[lm], tr_d["xy"][lm], tr_d["niche4"][lm], 0.1, 0.1, 0.1, "hier"); out["OT hierarchical (alpha 0.1, epsilon 0.1, tau 0.1)"] = (T @ comp_tr[lm], time.time() - t0)
        for m, (Yh, secs) in out.items():
            res.append(dict(train=a.train, test=tsec, repeat=rep, method=m, r2=r2(Y, Yh), ceiling_sb=ceil, fraction=r2(Y, Yh) / ceil, seconds=secs, n_test=len(te)))
        print(f"rep {rep} test {tsec}: ceiling {ceil:.3f} | " + " | ".join(f"{m.split(' (')[0]} {r2(Y, Yh):.3f}" for m, (Yh, _) in out.items()), flush=True)
        pd.DataFrame(res).to_csv(res_path, index=False)
print("STEP9 done")
