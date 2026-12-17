"""STEP10 G4: affinity-availability DM. DM mean = softmax(log a(x) + log pi), pi = the patient's type frequencies (fixed, not learned), concentration s(x) from the network."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

class G4Net(nn.Module):
    def __init__(self, d_in=347):
        super().__init__(); self.body = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU()); self.out = nn.Linear(128, 12)
    def hidden(self, x): return self.body(x)
    def forward(self, x, log_pi):
        o = self.out(self.body(x)); log_a = o[:, :11]; s = F.softplus(o[:, 11]) + 0.1
        p = F.softmax(log_a + log_pi, dim=1); return s[:, None] * p, log_a, p

def dm_nll(alpha, n, N):
    A = alpha.sum(1); return -(torch.lgamma(N + 1) - torch.lgamma(n + 1).sum(1) + torch.lgamma(A) - torch.lgamma(N + A) + (torch.lgamma(n + alpha) - torch.lgamma(alpha)).sum(1)).mean()

def train_g4(Z, logpi, C, N, fit, val, seed, max_steps=4000, lr=5e-4, mmd_target=None, mmd_fn=None, lam=0.0, d_in=347):
    """Z, logpi, C, N are torch tensors of the pooled training cells (inputs, per-cell log pi, neighbor counts, totals); early stopping on the DM loss of the validation cells. mmd_target: standardized scRNA inputs for the STEP6 MMD term on hidden features"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = G4Net(d_in); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace=len(fit) < 128)); alpha, _, _ = net(Z[b], logpi[b]); loss = dm_nll(alpha, C[b], N[b])
        if lam > 0: bs = torch.tensor(rng.integers(0, len(mmd_target), 128)); loss = loss + lam * mmd_fn(net.hidden(Z[b]), net.hidden(mmd_target[bs]))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): a, _, _ = net(Z[vi], logpi[vi]); v = dm_nll(a, C[vi], N[vi]).item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net

def log_affinity(net, Z):
    with torch.no_grad(): return net.out(net.body(torch.as_tensor(Z)))[:, :11].numpy()

def predict_p(log_a, log_pi):
    z = log_a + log_pi; z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)

def estimate_pi(log_a, pi0, iters=2000, tol=1e-10, damping=1.0):
    """transductive estimate of pi, labels unused: iterate pi <- mean over the target cells of softmax(log a + log pi) (the implied contact frequencies) until the mean predicted composition equals pi"""
    pi = pi0.copy(); hist = []
    for it in range(iters):
        new = predict_p(log_a, np.log(np.maximum(pi, 1e-12))).mean(0); new = damping * new + (1 - damping) * pi; d = np.abs(new - pi).max(); pi = new; hist.append(d)
        if d < tol: break
    return pi, it + 1, hist[-1]
