"""Cross-check of the OTT-JAX fused-GW code against moscot's own MappingProblem on identical inputs (random-cell holdout, repeat 0, subsampled).
moscot conventions are matched on the OTT side: squared-Euclidean costs on all three terms, standardized coordinates, solver epsilon = moscot epsilon (no division by alpha), balanced.
moscot's MappingProblem maps spatial (source) -> sc (target); its plan is transposed here. Reports plan agreement and coordinate-recovery error for alpha in {0.02, 0.5}."""
import sys, os, time, numpy as np, pandas as pd, scanpy as sc, anndata as ad_, harmonypy as hm, warnings; warnings.filterwarnings("ignore")
import jax.numpy as jnp
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from ott.geometry import geometry
from ott.problems.quadratic import quadratic_problem
from ott.solvers.quadratic import gromov_wasserstein as gw
from ott.solvers.linear import sinkhorn
from moscot.problems.space import MappingProblem
sys.path.insert(0, os.path.dirname(__file__))
from common import *
cfg = load_config(); S4 = cfg["step4"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); SEC = S4["baseline_section"]; H = S4["holdout"]; G = H["grid"]
tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); sub = tab[tab.section == SEC].reset_index(drop=True); n = len(sub); xy = sub[["x", "y"]].to_numpy()
a = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{SEC}_{HD}.h5ad")); a = a[sub.cell.values].copy(); a.X = a.layers["counts"].copy(); sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); X = np.asarray(a.X.todense() if hasattr(a.X, "todense") else a.X, dtype=np.float32)
tile_my = np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1) * G + np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1)
rng = np.random.default_rng(H["seed"]); held = np.zeros(n, bool)
for t in rng.permutation(G ** 2):
    if (tile_my == t).sum() == 0: continue
    held |= tile_my == t
    if held.mean() >= H["fraction"]: break
hr = np.zeros(n, bool); hr[np.random.default_rng(500).choice(n, int(held.sum()), replace=False)] = True; held = hr          # random holdout, repeat 0
tr = np.where(~held)[0]; te = np.where(held)[0]
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xs = np.clip((X - mu) / sd, -10, 10); pcs = PCA(S4["n_pcs"], random_state=0).fit(Xs[tr]).transform(Xs)
ho = hm.run_harmony(pcs, pd.DataFrame({"batch": np.where(held, "heldout", "train")}), "batch", max_iter_harmony=10, verbose=False); E = np.asarray(ho.Z_corr); E = E.T if E.shape[0] == pcs.shape[1] else E
r = np.random.default_rng(3); src = np.sort(r.choice(te, 1200, replace=False)); lm = np.sort(r.choice(tr, 2400, replace=False))
xyz = (xy[lm] - xy[lm].mean(0)) / xy[lm].std(0)                                    # moscot 'spatial-norm' standardizes coordinates
def mine(alpha, eps):
    Cx = cdist(E[src], E[src], "sqeuclidean"); Cy = cdist(xyz, xyz, "sqeuclidean"); Cxy = cdist(E[src], E[lm], "sqeuclidean")
    prob = quadratic_problem.QuadraticProblem(geometry.Geometry(cost_matrix=jnp.asarray(Cx / Cx.mean(), dtype=jnp.float32)), geometry.Geometry(cost_matrix=jnp.asarray(Cy / Cy.mean(), dtype=jnp.float32)),
                                              geom_xy=geometry.Geometry(cost_matrix=jnp.asarray(Cxy / Cxy.mean(), dtype=jnp.float32)), fused_penalty=(1 - alpha) / alpha)
    out = gw.GromovWasserstein(linear_solver=sinkhorn.Sinkhorn(max_iterations=300, threshold=1e-3), epsilon=eps, max_iterations=30, threshold=1e-3)(prob); return np.asarray(out.matrix)
def theirs(alpha, eps):
    a_sc = ad_.AnnData(X=E[src].astype(np.float32)); a_sc.obsm["X_emb"] = E[src].astype(np.float32); a_sp = ad_.AnnData(X=E[lm].astype(np.float32)); a_sp.obsm["spatial"] = xy[lm].astype(np.float32); a_sp.obsm["X_emb"] = E[lm].astype(np.float32)
    mp = MappingProblem(adata_sc=a_sc, adata_sp=a_sp).prepare(sc_attr={"attr": "obsm", "key": "X_emb"}, spatial_key="spatial", normalize_spatial=True)
    mp = mp.solve(alpha=alpha, epsilon=eps, scale_cost="mean", max_iterations=30); key = list(mp.problems.keys())[0]; T = np.asarray(mp[key].solution.transport_matrix)
    return T.T if T.shape == (len(lm), len(src)) else T
rows = []
for alpha in (0.02, 0.5):
    for eps in (0.01, 0.1):
        t0 = time.time(); Tm = mine(alpha, eps); t1 = time.time(); Tt = theirs(alpha, eps); t2 = time.time()
        Nm = Tm / Tm.sum(1, keepdims=True); Nt = Tt / Tt.sum(1, keepdims=True); locm = Nm @ xy[lm]; loct = Nt @ xy[lm]; true = xy[src]
        rows.append(dict(alpha=alpha, epsilon=eps, plan_corr=float(np.corrcoef(Nm.ravel(), Nt.ravel())[0, 1]), mean_row_tv=float(0.5 * np.abs(Nm - Nt).sum(1).mean()), loc_err_ott_um=float(np.median(np.linalg.norm(locm - true, axis=1))),
                         loc_err_moscot_um=float(np.median(np.linalg.norm(loct - true, axis=1))), entropy_ott=float(-(Nm * np.log(np.clip(Nm, 1e-12, None))).sum(1).mean()), entropy_moscot=float(-(Nt * np.log(np.clip(Nt, 1e-12, None))).sum(1).mean()), sec_ott=t1 - t0, sec_moscot=t2 - t1))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(P(cfg, "results", "moscot_crosscheck.csv"), index=False); print(df.round(3).to_string(index=False))
