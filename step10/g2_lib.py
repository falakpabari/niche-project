"""STEP10 G2: graph autoencoder for spatial edges. Inductive encoder (MLP on a cell's expression and the mean expression of its expression-kNN neighbors) -> z (32 dims);
decoders: bilinear sigmoid(z_i^T W z_j), MLP on [z_i, z_j, z_i*z_j, |z_i-z_j|], and an inner-product control (separate encoder). Positives: Delaunay-50 edges of the training cells, negatives 1:20, half hard
(expression-kNN neighbors that are not Delaunay neighbors). MMD on z between the training Xenium cells and the target population. Composition of a cell from its top-6 predicted partners."""
import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F, time
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors

def load_cells(root, p):
    """all-cell expression (log1p CPM 10,000 on the 347 genes), labels and edges of patient p from the STEP10 export"""
    import pandas as pd
    d = root + p + "/step10/"; C = sp.load_npz(d + "all_counts.npz").tocsr().astype(np.float32); tot = np.load(d + "all_total.npy").astype(np.float32); obs = pd.read_csv(d + "all_obs.csv")
    X = np.log1p(C.multiply(1e4 / np.maximum(tot, 1)[:, None]).tocsr().toarray()).astype(np.float32); return dict(X=X, obs=obs, edges=np.load(d + "all_edges.npy").astype(np.int64))

def knn_graph(Z, k, seed=0):
    from pynndescent import NNDescent
    idx = NNDescent(Z, n_neighbors=k + 1, random_state=seed, n_jobs=-1).neighbor_graph[0][:, 1:]; return idx.astype(np.int64)

def neighbor_features(Xs, k=15, n_pcs=30, seed=0):
    """[x_i, mean of the standardized expression of the k nearest cells in (PCA) expression space within the same set]; returns features and the kNN-50 list (hard-negative candidates)"""
    pcs = PCA(n_pcs, random_state=seed).fit_transform(Xs); nb = knn_graph(pcs, 50, seed); nbm = Xs[nb[:, :k]].mean(1)
    return np.hstack([Xs, nbm]).astype(np.float32), nb

class Encoder(nn.Module):
    def __init__(self, d_in=694, d_z=32):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, d_z))
    def forward(self, x): return self.net(x)

class Decoders(nn.Module):
    def __init__(self, d_z=32):
        super().__init__(); self.W = nn.Parameter(torch.eye(d_z) * 0.1); self.mlp = nn.Sequential(nn.Linear(4 * d_z, 64), nn.ReLU(), nn.Linear(64, 1))
    def bilinear(self, zi, zj): return ((zi @ self.W) * zj).sum(1)
    def mlp_score(self, zi, zj): return self.mlp(torch.cat([zi, zj, zi * zj, (zi - zj).abs()], 1))[:, 0]
    def inner(self, zi, zj): return (zi * zj).sum(1)

def mmd_z(a, b, scales=(0.5, 1.0, 2.0, 4.0)):
    d = a.shape[1]; a = a / d ** 0.5; b = b / d ** 0.5; x = torch.cat([a, b]); D2 = torch.cdist(x, x) ** 2; K = sum(torch.exp(-D2 / (2 * s * s)) for s in scales); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()

def edge_keys(E, n): lo = np.minimum(E[:, 0], E[:, 1]); hi = np.maximum(E[:, 0], E[:, 1]); return lo * n + hi

def sample_negatives(i, n, hard_nb, ekeys_sorted, rng, ratio=20):
    """for each i: ratio negatives, half uniformly random cells, half from i's expression-kNN-50 list; pairs that are Delaunay edges or i == j are replaced by a random cell"""
    B = len(i); h = ratio // 2; rj = rng.integers(0, n, size=(B, ratio - h)); hj = hard_nb[i][np.arange(B)[:, None], rng.integers(0, hard_nb.shape[1], size=(B, h))]; J = np.hstack([rj, hj]); I = np.repeat(i[:, None], ratio, 1)
    key = np.minimum(I, J) * n + np.maximum(I, J); bad = (I == J) | (np.searchsorted(ekeys_sorted, key.ravel()).clip(0, len(ekeys_sorted) - 1).reshape(key.shape) < len(ekeys_sorted)) & (ekeys_sorted[np.searchsorted(ekeys_sorted, key.ravel()).clip(0, len(ekeys_sorted) - 1)].reshape(key.shape) == key)
    J = np.where(bad, rng.integers(0, n, size=J.shape), J); return I.ravel(), J.ravel(), np.repeat(np.arange(B), ratio)

def train_g2(F_tr, E_tr, hard_tr, F_tgt, steps=1500, batch=512, lam=1.0, seed=0, decoder="both", d_z=32, lr=1e-3, threads=6):
    """F_tr: features of the training cells; E_tr: Delaunay edges among them (rows into F_tr); F_tgt: features of the target population (MMD only; no positions). decoder: 'both' (bilinear + MLP heads, shared encoder) or 'inner'"""
    torch.manual_seed(seed); torch.set_num_threads(threads); rng = np.random.default_rng(seed); n = len(F_tr); enc = Encoder(F_tr.shape[1], d_z); dec = Decoders(d_z); opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    ek = np.sort(edge_keys(E_tr, n)); Ft = torch.tensor(F_tr); Fg = torch.tensor(F_tgt)
    for step in range(steps):
        pb = E_tr[rng.integers(0, len(E_tr), batch)]; flip = rng.random(batch) < 0.5; pi = np.where(flip, pb[:, 1], pb[:, 0]); pj = np.where(flip, pb[:, 0], pb[:, 1])
        ni, nj, _ = sample_negatives(pi, n, hard_tr, ek, rng); ii = np.concatenate([pi, ni]); jj = np.concatenate([pj, nj]); y = torch.cat([torch.ones(batch), torch.zeros(len(ni))])
        nodes, inv = np.unique(np.concatenate([ii, jj]), return_inverse=True); z = enc(Ft[nodes]); zi = z[torch.tensor(inv[:len(ii)])]; zj = z[torch.tensor(inv[len(ii):])]
        w = torch.cat([torch.ones(batch), torch.full((len(ni),), 1.0 / 20)]) * (1 + 0)                                # positives and negatives weighted to balance the 1:20 sampling
        if decoder == "both": loss = (F.binary_cross_entropy_with_logits(dec.bilinear(zi, zj), y, weight=w) + F.binary_cross_entropy_with_logits(dec.mlp_score(zi, zj), y, weight=w)) / 2
        else: loss = F.binary_cross_entropy_with_logits(dec.inner(zi, zj), y, weight=w)
        if lam > 0: tb = torch.tensor(rng.integers(0, len(Fg), 512)); loss = loss + lam * mmd_z(z[: min(512, len(z))], enc(Fg[tb]))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); return enc, dec

@torch.no_grad()
def embed(enc, Fx, chunk=20000): return torch.cat([enc(torch.tensor(Fx[s:s + chunk])) for s in range(0, len(Fx), chunk)]).numpy()

@torch.no_grad()
def edge_scores(Z, dec, E, hard_nb, rng, which):
    """AUC and average precision of the decoder 'which' on the target's Delaunay edges E (rows into Z) against 1:20 negatives (half hard)"""
    n = len(Z); ek = np.sort(edge_keys(E, n)); i = E[:, 0]; ni, nj, _ = sample_negatives(i, n, hard_nb, ek, rng); Zt = torch.tensor(Z)
    f = {"bilinear": dec.bilinear, "mlp": dec.mlp_score, "inner": dec.inner}[which]
    sp_ = f(Zt[i], Zt[E[:, 1]]).numpy(); sn = f(Zt[ni], Zt[nj]).numpy(); y = np.concatenate([np.ones(len(sp_)), np.zeros(len(sn))]); s = np.concatenate([sp_, sn]); return roc_auc_score(y, s), average_precision_score(y, s)

@torch.no_grad()
def partner_composition(Z, dec, which, query, types_code, n_types=11, n_cand=300, top=6):
    """for each query cell: score its n_cand nearest cells in z (cosine) with the decoder, keep the top partners, composition = labeled types of the partners (types_code -1 = unlabeled)"""
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9); nn_ = NearestNeighbors(n_neighbors=n_cand + 1).fit(Zn).kneighbors(Zn[query])[1]; Zt = torch.tensor(Z); out = np.zeros((len(query), n_types))
    f = {"bilinear": dec.bilinear, "mlp": dec.mlp_score, "inner": dec.inner}[which]
    for r, (q, cand) in enumerate(zip(query, nn_)):
        cand = cand[cand != q][:n_cand]; s = f(Zt[q].expand(len(cand), -1), Zt[cand]).numpy(); sel = cand[np.argsort(-s)[:top]]; t = types_code[sel]; t = t[t >= 0]
        if len(t): out[r] = np.bincount(t, minlength=n_types) / len(t)
    return out
