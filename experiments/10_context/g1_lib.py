"""STEP10 G1: coupling (entropic OT in a shared Harmony space) + transductive two-layer GCN on the target population's expression kNN graph.
Everything here uses only expression of the target cells and measured compositions of the TRAINING (reference) Xenium cells; the truth of the target is used only for scoring."""
import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F, time, ot
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import harmonypy as hm

def shared_space(X_ref, X_tgt, batch_ref=None, batch_tgt=None, n_pcs=50, seed=0):
    """Harmony on n_pcs PCs of the standardized expression; batch = patient (LOPO) or reference-vs-target (within patient). Returns (Z_ref, Z_tgt)."""
    Xall = np.vstack([X_ref, X_tgt]); pcs = PCA(n_pcs, random_state=seed).fit_transform(Xall)
    b = np.concatenate([batch_ref, batch_tgt]); import pandas as pd
    ho = hm.run_harmony(pcs, pd.DataFrame({"batch": b}), "batch", max_iter_harmony=20, verbose=False); Z = np.asarray(ho.Z_corr); Z = Z.T if Z.shape[0] == pcs.shape[1] else Z
    return Z[:len(X_ref)].astype(np.float32), Z[len(X_ref):].astype(np.float32)

def couple(Z_ref, Z_tgt, comp_ref, tot_ref, mode="balanced", eps=0.02, reg_m=1.0, chunk=2000, n_ref=8000, seed=0):
    """Entropic OT (alpha = 0, no structure term) between target cells and a random subsample of reference cells in the shared space, in target chunks.
    Cost = squared Euclidean distance divided by its mean. Each target cell inherits sum_j pi_ij c_j / sum_j pi_ij. Returns (inherited composition, inherited total, mean coupled distance)."""
    rng = np.random.default_rng(seed); sub = rng.choice(len(Z_ref), min(n_ref, len(Z_ref)), replace=False); R = Z_ref[sub].astype(np.float64); C = comp_ref[sub].astype(np.float64); T = tot_ref[sub].astype(np.float64)
    out = np.zeros((len(Z_tgt), comp_ref.shape[1])); tout = np.zeros(len(Z_tgt)); perm = rng.permutation(len(Z_tgt)); a_ref = np.ones(len(R)) / len(R)
    for s in range(0, len(Z_tgt), chunk):
        idx = perm[s:s + chunk]; Q = Z_tgt[idx].astype(np.float64); M = ot.dist(Q, R); M = M / M.mean(); a = np.ones(len(idx)) / len(idx)
        if mode == "balanced": pi = ot.sinkhorn(a, a_ref, M, eps, numItermax=2000, stopThr=1e-7)
        else: pi = ot.unbalanced.sinkhorn_unbalanced(a, a_ref, M, eps, reg_m, numItermax=2000, stopThr=1e-7)
        w = pi.sum(1, keepdims=True); w = np.maximum(w, 1e-300); out[idx] = (pi @ C) / w; tout[idx] = (pi @ T[:, None])[:, 0] / w[:, 0]
    return out.astype(np.float32), tout.astype(np.float32)

def knn_adjacency(Z, k=15):
    """symmetric normalized adjacency with self loops of the expression kNN graph of the target population"""
    n = len(Z); nb = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[1][:, 1:]
    A = sp.coo_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), nb.ravel())), shape=(n, n)); A = ((A + A.T) > 0).astype(np.float32) + sp.eye(n, dtype=np.float32)
    d = np.asarray(A.sum(1)).ravel() ** -0.5; A = sp.diags(d) @ A @ sp.diags(d); A = A.tocoo()
    return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), (n, n)).coalesce()

class GCN(nn.Module):
    def __init__(self, d_in, hidden=128, d_out=11, dropout=0.1):
        super().__init__(); self.l1 = nn.Linear(d_in, hidden); self.l2 = nn.Linear(hidden, d_out); self.drop = dropout
    def forward(self, X, A):
        h = F.relu(torch.sparse.mm(A, self.l1(F.dropout(X, self.drop, self.training)))); return torch.sparse.mm(A, self.l2(F.dropout(h, self.drop, self.training)))

def dm_nll_soft(alpha, counts, total):
    """Dirichlet-multinomial negative log likelihood at (real-valued) pseudo-counts"""
    A = alpha.sum(1); n = counts
    return -(torch.lgamma(total + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(total + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1)).mean()

def train_gcn(X, A, comp_pseudo, tot_pseudo, epochs=200, lr=1e-3, wd=1e-4, hidden=128, seed=0, threads=6):
    torch.manual_seed(seed); torch.set_num_threads(threads); Xt = torch.tensor(X, dtype=torch.float32); counts = torch.tensor(comp_pseudo * tot_pseudo[:, None], dtype=torch.float32); total = torch.tensor(tot_pseudo, dtype=torch.float32)
    net = GCN(X.shape[1], hidden); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        net.train(); alpha = F.softplus(net(Xt, A)) + 1e-4; loss = dm_nll_soft(alpha, counts, total); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): alpha = F.softplus(net(Xt, A)) + 1e-4; return (alpha / alpha.sum(1, keepdim=True)).numpy()
