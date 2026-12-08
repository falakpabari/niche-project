"""Shared pipeline for the external datasets (same definitions as the GBM pipeline of STEP9 and STEP10).
Graph (Delaunay with a per-dataset edge cap), targets (neighbor composition), noise ceiling (split-half, Spearman-Brown), tile holdout, models (DM head, kNN, ridge, subtype mean) and oracle ring context.
Each section below documents its own definitions."""
import numpy as np, pandas as pd, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F, time, json
from scipy.spatial import Delaunay, cKDTree
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
torch.set_num_threads(6); H = dict(grid = 5, fraction = 0.2, repeats = 5, seed = 0)
# ------------------------------------------------------------------ graph
def delaunay(xy):
    tri = Delaunay(xy); S = tri.simplices; E = np.sort(np.vstack([S[:, [0, 1]], S[:, [1, 2]], S[:, [0, 2]]]), 1); E = np.unique(E, axis = 0); L = np.linalg.norm(xy[E[:, 0]] - xy[E[:, 1]], axis = 1); return E, L
def choose_cap(xy, grid = (15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200), keep = 0.97):
    E, L = delaunay(xy); rows = [dict(cap_um = c, edges_kept = float((L <= c).mean()), mean_degree = float(2 * (L <= c).sum() / len(xy))) for c in grid]
    cap = next((r["cap_um"] for r in rows if r["edges_kept"] >= keep), grid[-1]); return cap, pd.DataFrame(rows), float(2 * len(E) / len(xy))
def adjacency(xy, cap):
    E, L = delaunay(xy); E = E[L <= cap]; n = len(xy); A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape = (n, n)).tocsr(); return ((A + A.T) > 0).astype(np.float32).tocsr(), len(E)
# ------------------------------------------------------------------ targets
def neighbor_counts(A, code, focal, K):
    O = sp.csr_matrix((np.ones((code >= 0).sum()), (np.where(code >= 0)[0], code[code >= 0])), shape = (A.shape[0], K)); return np.asarray((A[focal] @ O).todense()).astype(np.float32)
def split_half_ceiling(A, code, focal, K, hold, nsplit = 20, seed = 0):
    """per repeat ceiling (list of floats) for the focal cells; hold = (n_focal, repeats) bool"""
    rng = np.random.default_rng(seed); nf = len(focal); HA = np.zeros((nsplit, nf, K), np.float32); HB = np.zeros_like(HA); ok = np.zeros(nf, bool)
    for i, c in enumerate(focal):
        nb = A.indices[A.indptr[c]:A.indptr[c + 1]]; t = code[nb]; t = t[t >= 0]; m = len(t)
        if m < 2: continue
        ok[i] = True; h = m // 2
        for s in range(nsplit): p = rng.permutation(m); np.add.at(HA[s, i], t[p[:h]], 1.0 / h); np.add.at(HB[s, i], t[p[h:2 * h]], 1.0 / h)
    out = []
    for r in range(hold.shape[1]):
        sel = hold[:, r] & ok; rs = []
        for s in range(nsplit): a, b = (HA[s][sel] - HA[s][sel].mean(0)).ravel(), (HB[s][sel] - HB[s][sel].mean(0)).ravel(); rs.append(float(np.corrcoef(a, b)[0, 1]))
        rh = float(np.mean(rs)); out.append(2 * rh / (1 + rh))
    return out
def rings(xy, A, code, focal, K, r_in = 50.0, r_mid = 100.0, r_out = 200.0):
    A1 = A[focal]; A2 = (A1 @ A) > 0; tree = cKDTree(xy); ann = np.zeros((len(focal), K), np.float32); rng_ = np.zeros_like(ann)
    for r, q in enumerate(focal):
        d = np.array(tree.query_ball_point(xy[q], r_out)); dist = np.linalg.norm(xy[d] - xy[q], axis = 1); excl = set(A1[r].indices) | set(A2[r].indices) | {q}
        inner = np.array([c for c, dd in zip(d, dist) if r_in < dd <= r_mid and c not in excl], int); outer = d[dist > r_mid]
        for arr, M in ((inner, ann), (outer, rng_)):
            t = code[arr] if len(arr) else np.zeros(0, int); t = t[t >= 0]
            if len(t): M[r] = np.bincount(t, minlength = K) / len(t)
    return ann, rng_
# ------------------------------------------------------------------ holdout
def tile_ids(xy, G): return np.minimum(((xy[:, 0] - xy[:, 0].min()) / np.ptp(xy[:, 0]) * G).astype(int), G - 1) * G + np.minimum(((xy[:, 1] - xy[:, 1].min()) / np.ptp(xy[:, 1]) * G).astype(int), G - 1)
def holdout_block(xy, rep, Hh = H):
    G = Hh["grid"]; t_ = tile_ids(xy, G); rng = np.random.default_rng(Hh["seed"] + rep); held = np.zeros(len(xy), bool)
    for t in rng.permutation(G ** 2):
        if (t_ == t).sum() == 0: continue
        held |= t_ == t
        if held.mean() >= Hh["fraction"]: break
    return held
# ------------------------------------------------------------------ models
def r2(y, p_): return 1 - ((y - p_) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
def spearman_mean(p_, y): return float(np.nanmean([spearmanr(p_[:, j], y[:, j]).correlation for j in range(y.shape[1]) if p_[:, j].std() > 1e-9 and y[:, j].std() > 1e-9]))
def stats(X): return X.mean(0), X.std(0) + 1e-6
def zs(X, mu, sd): return np.clip((X - mu) / sd, -10, 10).astype(np.float32)
def dm_logpmf(alpha, n, N):
    A = alpha.sum(1); return (torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1))
alpha_of = lambda out: F.softplus(out) + 1e-4
def make_head(d_in, K): return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, K))
def train_dm(Z, C, N, fit, val, seed, max_steps = 4000, lr = 5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(Z.shape[1], C.shape[1]); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
def predict_dm(net, Z):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(Z))); return (a / a.sum(1, keepdim = True)).numpy()
def n_val(n_train): return int(min(1000, max(100, 0.15 * n_train)))
def score(pred, y, ceil): return dict(r2 = r2(y, pred), fraction = r2(y, pred) / ceil, spearman = spearman_mean(pred, y))
def knn_predict(Xtr, Ytr, Xte, k = 15, n_pcs = 30, seed = 0):
    mu, sd = stats(Xtr); p = PCA(n_pcs, random_state = seed).fit(zs(Xtr, mu, sd)); Ptr, Pte = p.transform(zs(Xtr, mu, sd)), p.transform(zs(Xte, mu, sd)); idx = NearestNeighbors(n_neighbors = k).fit(Ptr).kneighbors(Pte)[1]; return Ytr[idx].mean(1)
def ridge_predict(Xtr, Ytr, Xte, fit, val, alphas = (10, 100, 1000, 1e4, 1e5)):
    mu, sd = stats(Xtr[fit]); best = max(alphas, key = lambda a: -((Ridge(alpha = a).fit(zs(Xtr[fit], mu, sd), Ytr[fit]).predict(zs(Xtr[val], mu, sd)) - Ytr[val]) ** 2).sum()); m = Ridge(alpha = best).fit(zs(Xtr, mu, sd), Ytr); return m.predict(zs(Xte, mu, sd)), best
def floor_predict(sub_tr, Ytr, sub_te):
    means = {s: Ytr[sub_tr == s].mean(0) for s in set(sub_tr)}; g = Ytr.mean(0); return np.array([means.get(s, g) for s in sub_te])
# ------------------------------------------------------------------ experiments
def run_within(S, rep_list = range(5)):
    """S: dict of arrays for one section: X (focal, normalized genes), Y (composition), C (counts), N, sub, hold (n, 5), ceil (list of 5), name"""
    rows = []
    for rep in rep_list:
        t0 = time.time(); te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]; tr = np.where(~S["hold"][:, rep] & (S["N"] >= 1))[0]; o = np.random.default_rng(1000 + rep).permutation(tr); nv = n_val(len(tr)); val, fit = o[:nv], o[nv:]; ce = S["ceil"][rep]
        mu, sd = stats(S["X"][tr]); Z = torch.tensor(zs(S["X"], mu, sd)); net = train_dm(Z, torch.tensor(S["C"]), torch.tensor(S["N"]), fit, val, rep); res = {"DM head": predict_dm(net, zs(S["X"][te], mu, sd))}
        res["kNN regression"] = knn_predict(S["X"][tr], S["Y"][tr], S["X"][te], seed = rep); perm = np.random.default_rng(1000 + rep).permutation(len(tr)); res["ridge"], _ = ridge_predict(S["X"][tr], S["Y"][tr], S["X"][te], perm[nv:], perm[:nv]); res["subtype-mean floor"] = floor_predict(S["sub"][tr], S["Y"][tr], S["sub"][te])
        for m, p in res.items(): rows.append(dict(setting = "within sample", model = m, sample = S["name"], repeat = rep, n_test = len(te), n_train = len(tr), **score(p, S["Y"][te], ce)))
        print(S["name"], rep, {m: round(r["fraction"], 3) for m, r in zip(res, rows[-4:])}, "%.0fs" % (time.time() - t0), flush = True)
    return rows
def run_loso(groups, label, use_ctx, rep_list = range(5)):
    """groups: dict group name -> list of section dicts S (X, Y, C, N, hold, ceil, name, ctx (n, 2K)). Train on all other groups' sections (all focal cells with N >= 1), test on each held-out section's held tiles."""
    rows = []
    for g, secs in groups.items():
        others = [s for h, ss in groups.items() if h != g for s in ss]
        def feat(S): return np.hstack([S["X"], S["ctx"]]).astype(np.float32) if use_ctx else S["X"]
        Xo = np.vstack([feat(s)[s["N"] >= 1] for s in others]); Co = np.vstack([s["C"][s["N"] >= 1] for s in others]); No = np.concatenate([s["N"][s["N"] >= 1] for s in others])
        for rep in rep_list:
            t0 = time.time(); o = np.random.default_rng(1000 * rep + 7).permutation(len(Xo)); nv = n_val(len(Xo)); val, fit = o[:nv], o[nv:]; mu, sd = stats(Xo[fit]); net = train_dm(torch.tensor(zs(Xo, mu, sd)), torch.tensor(Co), torch.tensor(No), fit, val, rep)
            for S in secs:
                te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]; p = predict_dm(net, zs(feat(S)[te], mu, sd)); rows.append(dict(setting = label, model = "DM head", sample = S["name"], group = g, repeat = rep, n_test = len(te), n_train = len(Xo), **score(p, S["Y"][te], S["ceil"][rep])))
            print(label, g, rep, {r["sample"]: round(r["fraction"], 3) for r in rows[-len(secs):]}, "%.0fs" % (time.time() - t0), flush = True)
    return rows
def build_section(name, xy, X, code, fine, focal_mask, K, cap, hold_seed_xy = None, with_rings = True):
    """xy (um), X normalized expression of all cells of the section (n, genes), code coarse label code (-1 unlabelled), fine = fine label strings, focal_mask bool. Returns the section dict used by run_within and run_loso."""
    focal = np.where(focal_mask)[0]; A, ne = adjacency(xy, cap); C = neighbor_counts(A, code, focal, K); N = C.sum(1); Y = C / np.maximum(N[:, None], 1)
    hold = np.stack([holdout_block(xy[focal], r) for r in range(H["repeats"])], 1); ceil = split_half_ceiling(A, code, focal, K, hold & (N[:, None] >= 0)); ann, rg = rings(xy, A, code, focal, K) if with_rings else (np.zeros((len(focal), K), np.float32), np.zeros((len(focal), K), np.float32))
    return dict(name = name, X = (X[focal].toarray() if sp.issparse(X) else X[focal]).astype(np.float32), Y = Y.astype(np.float32), C = C, N = N.astype(np.float32), sub = fine[focal], hold = hold, ceil = ceil, ctx = np.hstack([ann, rg]).astype(np.float32), n_cells = len(xy), n_focal = len(focal), mean_degree = float(2 * ne / len(xy)),
                focal_degree = float(np.asarray(A[focal].sum(1)).mean()), mean_labelled_neighbors = float(N.mean()), share_N0 = float((N < 1).mean()), cap_um = cap, ann_cells = float(np.mean([(r > 0).sum() for r in ann])))
