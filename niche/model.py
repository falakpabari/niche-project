"""Models: Dirichlet-multinomial MLP head and losses, MSE/multinomial heads, affinity (G4) and GCN variants, MLP with MMD/DANN terms."""

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(6)


def stats(X: np.ndarray) -> tuple:
    return X.mean(0), X.std(0) + 1e-6


def zs(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((X - mu) / sd, -10, 10).astype(np.float32)


def n_val(n_train: int) -> int:
    return int(min(1000, max(100, 0.15 * n_train)))


alpha_of = lambda out: F.softplus(out) + 1e-4


def dm_logpmf(alpha, n, N):
    A = alpha.sum(1)
    return (
        torch.lgamma(N + 1)
        - torch.lgamma(n + 1).sum(1)
        + torch.lgamma(A)
        - torch.lgamma(N + A)
        + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1)
    )


# d_in/K default to the 347-gene, 11-type head of the GBM runs; train_dm infers them from the data (replaces the global D_IN of the old lopo_lib copies).


def make_head(d_in, K):
    return nn.Sequential(
        nn.Linear(d_in, 256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, K),
    )


def train_dm(Z, C, N, fit, val, seed, max_steps=4000, lr=5e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_head(Z.shape[1], C.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    vi = torch.tensor(val)
    for step in range(max_steps):
        net.train()
        b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128))
        loss = -dm_logpmf(alpha_of(net(Z[b])), C[b], N[b]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad():
                v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4:
                best, state, bad = (
                    v,
                    {k: x.clone() for k, x in net.state_dict().items()},
                    0,
                )
            else:
                bad += 1
                if bad >= 6:
                    break
    net.load_state_dict(state)
    net.eval()
    return net


def predict_dm(net: nn.Module, Z: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        a = alpha_of(net(torch.tensor(Z)))
        return (a / a.sum(1, keepdim=True)).numpy()


def train_mlp_mse(Z, Y, fit, val, seed, max_steps=4000, lr=5e-4):
    """Same 347-256-128-11 head as the DM head, MSE on a (standardized) target Y (torch tensor), early stopping on val."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_head()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    vi = torch.tensor(val)
    for step in range(max_steps):
        net.train()
        b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128))
        loss = ((net(Z[b]) - Y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad():
                v = ((net(Z[vi]) - Y[vi]) ** 2).mean().item()
            if v < best - 1e-5:
                best, state, bad = (
                    v,
                    {k: x.clone() for k, x in net.state_dict().items()},
                    0,
                )
            else:
                bad += 1
                if bad >= 6:
                    break
    net.load_state_dict(state)
    net.eval()
    return net


def train_head(Z, C, N, Y, fit, val, seed, kind, max_steps=4000, lr=5e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_head(Z.shape[1], C.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    vi = torch.tensor(val)

    def loss_fn(out, idx):
        if kind == "mse":
            return ((F.softmax(out, 1) - Y[idx]) ** 2).sum(1).mean()
        return (
            -(C[idx] * F.log_softmax(out, 1)).sum(1).mean()
        )  # multinomial negative log-likelihood (the constant coefficient is dropped)

    for step in range(max_steps):
        net.train()
        b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128))
        loss = loss_fn(net(Z[b]), b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(Z[vi]), vi).item()
            if v < best - 1e-5:
                best, state, bad = (
                    v,
                    {k: x.clone() for k, x in net.state_dict().items()},
                    0,
                )
            else:
                bad += 1
                if bad >= 6:
                    break
    net.load_state_dict(state)
    net.eval()
    return net


def predict_softmax(net, Z):
    with torch.no_grad():
        return F.softmax(net(torch.tensor(Z)), 1).numpy()


class G4Net(nn.Module):
    def __init__(self, d_in=347):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.out = nn.Linear(128, 12)

    def hidden(self, x):
        return self.body(x)

    def forward(self, x, log_pi):
        o = self.out(self.body(x))
        log_a = o[:, :11]
        s = F.softplus(o[:, 11]) + 0.1
        p = F.softmax(log_a + log_pi, dim=1)
        return s[:, None] * p, log_a, p


def dm_nll(alpha, n, N):
    A = alpha.sum(1)
    return -(
        torch.lgamma(N + 1)
        - torch.lgamma(n + 1).sum(1)
        + torch.lgamma(A)
        - torch.lgamma(N + A)
        + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1)
    ).mean()


def train_g4(
    Z,
    logpi,
    C,
    N,
    fit,
    val,
    seed,
    max_steps=4000,
    lr=5e-4,
    mmd_target=None,
    mmd_fn=None,
    lam=0.0,
    d_in=347,
):
    """Z, logpi, C, N are torch tensors of the pooled training cells (inputs, per-cell log pi, neighbor counts, totals); early stopping on the DM loss of the validation cells. mmd_target: standardized scRNA inputs for the STEP6 MMD term on hidden features"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = G4Net(d_in)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    vi = torch.tensor(val)
    for step in range(max_steps):
        net.train()
        b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128))
        alpha, _, _ = net(Z[b], logpi[b])
        loss = dm_nll(alpha, C[b], N[b])
        if lam > 0:
            bs = torch.tensor(rng.integers(0, len(mmd_target), 128))
            loss = loss + lam * mmd_fn(net.hidden(Z[b]), net.hidden(mmd_target[bs]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad():
                a, _, _ = net(Z[vi], logpi[vi])
                v = dm_nll(a, C[vi], N[vi]).item()
            if v < best - 1e-4:
                best, state, bad = (
                    v,
                    {k: x.clone() for k, x in net.state_dict().items()},
                    0,
                )
            else:
                bad += 1
                if bad >= 6:
                    break
    net.load_state_dict(state)
    net.eval()
    return net


class GCN(nn.Module):
    def __init__(self, d_in, hidden=128, d_out=11, dropout=0.1):
        super().__init__()
        self.l1 = nn.Linear(d_in, hidden)
        self.l2 = nn.Linear(hidden, d_out)
        self.drop = dropout

    def forward(self, X, A):
        h = F.relu(torch.sparse.mm(A, self.l1(F.dropout(X, self.drop, self.training))))
        return torch.sparse.mm(A, self.l2(F.dropout(h, self.drop, self.training)))


def train_gcn(
    X,
    A,
    comp_pseudo,
    tot_pseudo,
    epochs=200,
    lr=1e-3,
    wd=1e-4,
    hidden=128,
    seed=0,
    threads=6,
):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    Xt = torch.tensor(X, dtype=torch.float32)
    counts = torch.tensor(comp_pseudo * tot_pseudo[:, None], dtype=torch.float32)
    total = torch.tensor(tot_pseudo, dtype=torch.float32)
    net = GCN(X.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        net.train()
        alpha = F.softplus(net(Xt, A)) + 1e-4
        loss = dm_nll(alpha, counts, total)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        alpha = F.softplus(net(Xt, A)) + 1e-4
        return (alpha / alpha.sum(1, keepdim=True)).numpy()


class Net(nn.Module):
    def __init__(self, d_in, d_out, h1=256, h2=128, p=0.1):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, h1), nn.ReLU(), nn.Dropout(p), nn.Linear(h1, h2), nn.ReLU()
        )
        self.head = nn.Linear(h2, d_out)
        self.disc = nn.Sequential(nn.Linear(h2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.enc(x)
        return self.head(h), h


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def mmd(a, b, scales=(0.5, 1.0, 2.0, 4.0)):
    """multi-bandwidth RBF MMD^2 between two batches of hidden features (features scaled by sqrt(d))"""
    d = a.shape[1]
    a = a / d**0.5
    b = b / d**0.5
    x = torch.cat([a, b])
    D = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-D / (2 * s * s)) for s in scales)
    n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()


def train_mlp(
    Xtr,
    Ytr,
    Xdom=None,
    mode="none",
    lam=1.0,
    epochs=40,
    seed=0,
    batch=256,
    lr=1e-3,
    patience=5,
    threads=4,
    Ltr=None,
    Ldom=None,
):
    """Train the MLP with an optional MMD, subtype-conditional MMD or domain-adversarial term (mode none|mmd|cmmd|dann)."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    perm = rng.permutation(n)
    nv = max(200, n // 10)
    va, tr = perm[:nv], perm[nv:]
    net = Net(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    Xt = torch.tensor(Xtr)
    Yt = torch.tensor(Ytr)
    Xd = torch.tensor(Xdom) if Xdom is not None else None
    pools = None
    if mode == "cmmd":
        Ltr = np.asarray(Ltr)
        Ldom = np.asarray(Ldom)
        ts = [
            t
            for t in set(Ltr[tr]) & set(Ldom)
            if (Ltr[tr] == t).sum() >= 20 and (Ldom == t).sum() >= 10
        ]
        pools = {t: (tr[Ltr[tr] == t], np.where(Ldom == t)[0]) for t in ts}
        pw = np.array([len(pools[t][1]) for t in ts], float)
        pw /= pw.sum()
        tlist = ts
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        idx = rng.permutation(tr)
        for i in range(0, len(idx), batch):
            b = torch.tensor(idx[i : i + batch])
            pred, h = net(Xt[b])
            loss = F.mse_loss(pred, Yt[b])
            if Xd is not None and mode != "none":
                bd = torch.tensor(rng.integers(0, len(Xd), len(b)))
                _, hd = net(Xd[bd])
                if mode == "mmd":
                    loss = loss + lam * mmd(h, hd)
                elif mode == "cmmd" and pools:
                    lc = 0.0
                    for t in rng.choice(len(tlist), 4, p=pw):
                        ix, iz = pools[tlist[t]]
                        _, hx_ = net(Xt[torch.tensor(rng.choice(ix, 64))])
                        _, hz_ = net(Xd[torch.tensor(rng.choice(iz, 64))])
                        lc = lc + mmd(hx_, hz_) / 4
                    loss = loss + lam * lc
                else:
                    z = torch.cat([GRL.apply(h, lam), GRL.apply(hd, lam)])
                    y = torch.cat([torch.zeros(len(h)), torch.ones(len(hd))])
                    loss = loss + F.binary_cross_entropy_with_logits(
                        net.disc(z).squeeze(1), y
                    )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.mse_loss(net(Xt[torch.tensor(va)])[0], Yt[torch.tensor(va)]).item()
        if vl < best - 1e-4:
            best, best_state, bad = (
                vl,
                {k: v.clone() for k, v in net.state_dict().items()},
                0,
            )
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep + 1


def predict(net, X):
    with torch.no_grad():
        p, h = net(torch.tensor(X))
        return p.numpy(), h.numpy()
