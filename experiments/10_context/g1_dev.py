import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "."); exec(open("lopo_lib.py").read().replace("D_IN = 347", "D_IN = 347"))
from g1_lib import *
U = P["SNU21"]; ceil = U["ceil"]; hold0 = U["hold"][:, 0]; inner = U["hold"][:, 1] & ~hold0; ref = np.where(~hold0 & ~inner)[0]; tgt = np.where(inner)[0]
print("dev split: reference %d cells, inner target %d cells (fold 0 test cells untouched)" % (len(ref), len(tgt)), flush=True)
mu, sd = stats(U["X"][ref]); Xr, Xt = zs(U["X"][ref], mu, sd), zs(U["X"][tgt], mu, sd); y = U["comp"][tgt]
t0 = time.time(); Zr, Zt = shared_space(Xr, Xt, np.array(["ref"] * len(ref)), np.array(["tgt"] * len(tgt))); print("Harmony space %.0fs" % (time.time() - t0), flush=True)
rows = []
for mode, grid in [("balanced", [(e, None) for e in (0.003, 0.01, 0.03, 0.1)]), ("unbalanced", [(e, m) for e in (0.01, 0.03) for m in (0.1, 1.0, 10.0)])]:
    for eps, rm in grid:
        t0 = time.time(); comp, tot = couple(Zr, Zt, U["comp"][ref], U["total"][ref], mode=mode, eps=eps, reg_m=rm if rm else 1.0)
        rows.append(dict(mode=mode, eps=eps, reg_m=rm, fraction=r2(y, comp) / ceil, spearman=spearman_mean(comp, y), seconds=time.time() - t0)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("g1_dev_coupling.csv", index=False)
best = max(rows, key=lambda r: r["fraction"]); print("best coupling:", best, flush=True)
comp, tot = couple(Zr, Zt, U["comp"][ref], U["total"][ref], mode=best["mode"], eps=best["eps"], reg_m=best["reg_m"] or 1.0)
A = knn_adjacency(Zt, 15); rows2 = []
for epochs in (50, 100, 200, 400):
    for lr in (1e-3, 3e-3):
        t0 = time.time(); pred = train_gcn(Xt, A, comp, tot, epochs=epochs, lr=lr); rows2.append(dict(epochs=epochs, lr=lr, fraction=r2(y, pred) / ceil, spearman=spearman_mean(pred, y), seconds=time.time() - t0)); print(rows2[-1], flush=True)
pd.DataFrame(rows2).to_csv("g1_dev_gcn.csv", index=False)
