"""Shared helpers for the MLP encoder experiments (steps 7 to 9): data loading, holdouts, MLP with optional MMD / domain-adversarial term, metrics."""
import os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, torch, torch.nn as nn, torch.nn.functional as F
from common import *

def setup(cfg):
    S4 = cfg["step4"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); MODE = cfg["reporting"]["default_unlabeled_mode"]
    tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); Z = np.load(P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True)
    return dict(S4=S4, HD=HD, HS=HS, MODE=MODE, tab=tab, Z=Z, types=list(Z["types"]))

def median_depth(cfg, ctx, section):
    """Median total transcript count per cell of a section's cells in the table."""
    sel = np.where(ctx["tab"].section.values == section)[0]; sub = ctx["tab"].iloc[sel]
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad")); ad = ad[sub.cell.values]; return float(np.median(np.asarray(ad.layers["counts"].sum(1)).ravel()))

def thin_counts(C, p, seed):
    """Binomial thinning of a sparse count matrix: every transcript is kept with probability p."""
    C = sp.csr_matrix(C).copy(); rng = np.random.default_rng(seed); C.data = rng.binomial(np.rint(C.data).astype(np.int64), p).astype(C.dtype); C.eliminate_zeros(); return C

def thin_prob_for_detection(C, target, seed=0):
    """Keep probability p so that the median number of detected genes per cell after binomial thinning is about `target` (bisection on a 3,000-cell subsample)."""
    rng = np.random.default_rng(seed); C = sp.csr_matrix(C); sub = C[rng.choice(C.shape[0], min(3000, C.shape[0]), replace=False)]; lo, hi = 0.01, 1.0
    for _ in range(10):
        mid = (lo + hi) / 2; med = np.median(np.asarray((thin_counts(sub, mid, seed) > 0).sum(1)).ravel())
        if med > target: hi = mid
        else: lo = mid
    return (lo + hi) / 2

norm_sub = lambda t: str(t).strip().lower().replace("granulocytes", "granulocyte")
def agree(pred, ref, sub_p=None, sub_r=None):
    """Distribution agreement of predicted values `pred` (cells x dims) with reference values `ref`: per-dimension 1-D Wasserstein distance and mean difference (pred - ref),
    also normalized by the reference standard deviation; if subtype labels are given, the same averaged over subtypes present in both (weights = pred cell counts)."""
    from scipy.stats import wasserstein_distance as wd
    sd = ref.std(0); ok = sd > 1e-6; sd = np.where(ok, sd, 1.0)                                  # constant reference columns have no scale: left out of the normalized means (STEP9 audit)
    w = np.array([wd(pred[:, j], ref[:, j]) for j in range(pred.shape[1])]); md = pred.mean(0) - ref.mean(0)
    out = dict(w1_mean=float(w.mean()), w1norm_sub_mean=float((w / sd)[ok].mean()), absmd_mean=float(np.abs(md).mean()), absmdnorm_sub_mean=float((np.abs(md) / sd)[ok].mean()), w1_dims=";".join(f"{x:.4f}" for x in w), md_dims=";".join(f"{x:.4f}" for x in md))
    if sub_p is not None:
        ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]
        if ts:
            wts = np.array([(sub_p == t).sum() for t in ts], float); wts /= wts.sum()
            ws = np.array([[wd(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) for j in range(pred.shape[1])] for t in ts]); ms = np.array([pred[sub_p == t].mean(0) - ref[sub_r == t].mean(0) for t in ts])
            out.update(w1_subnorm_sub_mean=float((wts[:, None] * ws / sd).sum(0)[ok].mean()), absmd_subnorm_sub_mean=float((wts[:, None] * np.abs(ms) / sd).sum(0)[ok].mean()), sub_share=float(np.mean([(sub_p == t).mean() for t in ts]) * len(ts)))
    return out

def load_xenium(cfg, ctx, section, thin_to=None, seed=0, thin_detect=None):
    """thin_to: if set, counts are binomially thinned so that the section's median depth becomes thin_to (only if it is higher than that).
    thin_detect: if set, thinned so that the median number of detected genes per cell becomes about this value."""
    sel = np.where(ctx["tab"].section.values == section)[0]; sub = ctx["tab"].iloc[sel].reset_index(drop=True)
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad")); ad = ad[sub.cell.values].copy(); ad.X = ad.layers["counts"].copy()
    if thin_detect is not None:
        pk = min(1.0, thin_prob_for_detection(ad.X, thin_detect, seed)); ad.X = thin_counts(ad.X, pk, seed) if pk < 1 else ad.X
        print(f"  {section}: thinned to ~{thin_detect:.0f} detected genes/cell (keep prob {pk:.3f}): median depth {float(np.median(np.asarray(ad.X.sum(1)).ravel())):.0f}, detected {float(np.median(np.asarray((ad.X > 0).sum(1)).ravel())):.0f}", flush=True)
    elif thin_to is not None:
        med = float(np.median(np.asarray(ad.X.sum(1)).ravel())); pk = min(1.0, thin_to / med); ad.X = thin_counts(ad.X, pk, seed) if pk < 1 else ad.X
        print(f"  {section}: median depth {med:.0f} -> {float(np.median(np.asarray(ad.X.sum(1)).ravel())):.0f} (keep prob {pk:.3f})", flush=True)
    sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    X = np.asarray(ad.X.todense() if hasattr(ad.X, "todense") else ad.X, dtype=np.float32)
    comp = ctx["Z"][f"{ctx['MODE']}__delaunay_50"][sel].astype(np.float32); niche4 = sub[f"niche_{ctx['MODE']}_k4"].values
    return dict(sub=sub, X=X, genes=list(ad.var_names), xy=sub[["x", "y"]].to_numpy(), comp=comp, niche4=niche4, patient=sub.patient.iloc[0], section=section)

def load_scrna(cfg, ids, genes_x):
    SD = os.path.join(cfg["paths"]["root"], "data", "scrna"); M = sp.load_npz(os.path.join(SD, "scrna_subset.npz")).tocsr(); genes_s = open(os.path.join(SD, "genes.txt")).read().split("\n"); meta = pd.read_csv(os.path.join(SD, "meta.csv"), index_col=0)
    myel = {"microglia", "macrophage", "monocyte", "DC", "granulocyte"}; keep = np.where(meta.ID1.isin(ids).values & meta["Major.celltype"].isin(myel).values)[0]; meta = meta.iloc[keep]
    shared = [g for g in genes_x if g in set(genes_s)]; Ms = M[keep][:, [genes_s.index(g) for g in shared]].toarray(); cpm = np.where(Ms > 0, np.power(2.0, Ms), 0.0); cpm = cpm / np.maximum(cpm.sum(1, keepdims=True), 1e-9) * 1e4
    return np.log1p(cpm).astype(np.float32), meta, shared

def tile_ids(xy, G):
    return np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1) * G + np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1)
def holdout_block(xy, rep, H):
    G = H["grid"]; t_ = tile_ids(xy, G); rng = np.random.default_rng(H["seed"] + rep); held = np.zeros(len(xy), bool)
    for t in rng.permutation(G ** 2):
        if (t_ == t).sum() == 0: continue
        held |= t_ == t
        if held.mean() >= H["fraction"]: break
    return held
def holdout_random(xy, rep, H):
    k = int(holdout_block(xy, rep, H).sum()); h = np.zeros(len(xy), bool); h[np.random.default_rng(500 + rep).choice(len(xy), k, replace=False)] = True; return h

def r2(Y, Yh): return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

class Net(nn.Module):
    def __init__(self, d_in, d_out, h1=256, h2=128, p=0.1):
        super().__init__(); self.enc = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Dropout(p), nn.Linear(h1, h2), nn.ReLU()); self.head = nn.Linear(h2, d_out)
        self.disc = nn.Sequential(nn.Linear(h2, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x): h = self.enc(x); return self.head(h), h

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None

def mmd(a, b, scales=(0.5, 1.0, 2.0, 4.0)):
    """multi-bandwidth RBF MMD^2 between two batches of hidden features (features scaled by sqrt(d))"""
    d = a.shape[1]; a = a / d ** 0.5; b = b / d ** 0.5; x = torch.cat([a, b]); D = torch.cdist(x, x) ** 2; K = sum(torch.exp(-D / (2 * s * s)) for s in scales); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def train_mlp(Xtr, Ytr, Xdom=None, mode="none", lam=1.0, epochs=40, seed=0, batch=256, lr=1e-3, patience=5, threads=4, Ltr=None, Ldom=None):
    """Xtr: standardized training inputs, Ytr: standardized targets, Xdom: standardized unlabeled target-domain (scRNA) inputs; mode in none | mmd | cmmd | dann.
    cmmd = subtype-conditional MMD: Ltr / Ldom are subtype labels of the Xenium and scRNA cells; each step adds the MMD computed within a few subtypes (drawn by scRNA share among subtypes with >= 20 Xenium and >= 10 scRNA cells)
    between 64 Xenium and 64 scRNA cells of the same subtype, so that only within-subtype differences are penalized."""
    torch.set_num_threads(threads); torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(Xtr); perm = rng.permutation(n); nv = max(200, n // 10); va, tr = perm[:nv], perm[nv:]
    net = Net(Xtr.shape[1], Ytr.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); Xt = torch.tensor(Xtr); Yt = torch.tensor(Ytr); Xd = torch.tensor(Xdom) if Xdom is not None else None
    pools = None
    if mode == "cmmd":
        Ltr = np.asarray(Ltr); Ldom = np.asarray(Ldom); ts = [t for t in set(Ltr[tr]) & set(Ldom) if (Ltr[tr] == t).sum() >= 20 and (Ldom == t).sum() >= 10]
        pools = {t: (tr[Ltr[tr] == t], np.where(Ldom == t)[0]) for t in ts}; pw = np.array([len(pools[t][1]) for t in ts], float); pw /= pw.sum(); tlist = ts
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); idx = rng.permutation(tr)
        for i in range(0, len(idx), batch):
            b = torch.tensor(idx[i:i + batch]); pred, h = net(Xt[b]); loss = F.mse_loss(pred, Yt[b])
            if Xd is not None and mode != "none":
                bd = torch.tensor(rng.integers(0, len(Xd), len(b))); _, hd = net(Xd[bd])
                if mode == "mmd": loss = loss + lam * mmd(h, hd)
                elif mode == "cmmd" and pools:
                    lc = 0.0
                    for t in rng.choice(len(tlist), 4, p=pw):
                        ix, iz = pools[tlist[t]]; _, hx_ = net(Xt[torch.tensor(rng.choice(ix, 64))]); _, hz_ = net(Xd[torch.tensor(rng.choice(iz, 64))]); lc = lc + mmd(hx_, hz_) / 4
                    loss = loss + lam * lc
                else:
                    z = torch.cat([GRL.apply(h, lam), GRL.apply(hd, lam)]); y = torch.cat([torch.zeros(len(h)), torch.ones(len(hd))]); loss = loss + F.binary_cross_entropy_with_logits(net.disc(z).squeeze(1), y)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = F.mse_loss(net(Xt[torch.tensor(va)])[0], Yt[torch.tensor(va)]).item()
        if vl < best - 1e-4: best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(best_state); net.eval(); return net, ep + 1

def predict(net, X):
    with torch.no_grad(): p, h = net(torch.tensor(X)); return p.numpy(), h.numpy()
