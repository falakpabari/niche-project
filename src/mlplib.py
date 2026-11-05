"""Shared helpers for the MLP encoder experiments (steps 7 to 9): data loading, holdouts, MLP with optional MMD / domain-adversarial term, metrics."""
import os, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, torch, torch.nn as nn, torch.nn.functional as F
from common import *

def setup(cfg):
    S4 = cfg["step4"]; HD = chash(cfg, "data"); HS = chash(cfg, "data", "graph", "niches", "step4"); MODE = cfg["reporting"]["default_unlabeled_mode"]
    tab = pd.read_parquet(P(cfg, "intermediate", "niches", f"consensus_niches_{HS}.parquet")); Z = np.load(P(cfg, "intermediate", "niches", f"composition_{HS}.npz"), allow_pickle=True)
    return dict(S4=S4, HD=HD, HS=HS, MODE=MODE, tab=tab, Z=Z, types=list(Z["types"]))

def load_xenium(cfg, ctx, section):
    sel = np.where(ctx["tab"].section.values == section)[0]; sub = ctx["tab"].iloc[sel].reset_index(drop=True)
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{section}_{ctx['HD']}.h5ad")); ad = ad[sub.cell.values].copy(); ad.X = ad.layers["counts"].copy(); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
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

def train_mlp(Xtr, Ytr, Xdom=None, mode="none", lam=1.0, epochs=40, seed=0, batch=256, lr=1e-3, patience=5, threads=4):
    """Xtr: standardized training inputs, Ytr: standardized targets, Xdom: standardized unlabeled target-domain (scRNA) inputs; mode in none | mmd | dann."""
    torch.set_num_threads(threads); torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(Xtr); perm = rng.permutation(n); nv = max(200, n // 10); va, tr = perm[:nv], perm[nv:]
    net = Net(Xtr.shape[1], Ytr.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); Xt = torch.tensor(Xtr); Yt = torch.tensor(Ytr); Xd = torch.tensor(Xdom) if Xdom is not None else None
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); idx = rng.permutation(tr)
        for i in range(0, len(idx), batch):
            b = torch.tensor(idx[i:i + batch]); pred, h = net(Xt[b]); loss = F.mse_loss(pred, Yt[b])
            if Xd is not None and mode != "none":
                bd = torch.tensor(rng.integers(0, len(Xd), len(b))); _, hd = net(Xd[bd])
                if mode == "mmd": loss = loss + lam * mmd(h, hd)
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
