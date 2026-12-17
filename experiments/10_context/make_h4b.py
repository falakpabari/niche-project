from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# STEP 10, H4b: hierarchical DM with a patient effect on the mean

**Model.** Same MLP body (347-256-128) with 12 outputs: 11 logits f(x) and 1 log concentration. The mean composition of cell i of training patient p is **m_i = softmax(f(x_i) + b_p)**, a **per-type additive shift b_p in logit space** (11 free numbers per training patient, prior b_p ~ N(0, sigma^2 I), sigma learned, prior penalty added to the loss), and the DM concentration A0(x_i) comes from the network with no patient effect: alpha_i = A0(x_i) m_i. For the **unseen patient the population prior is used**: b is drawn from N(0, sigma^2 I) (64 draws, no label of the unseen patient used); the point prediction is the mean of m over the draws and the predictive distribution is the mixture. With three training patients sigma is weakly identified; it and the size of the fitted shifts are reported. The baseline is the plain DM head of R1 (retrained here, same folds, seeds, pooled-training scaling, 1,000 pooled validation cells for early stopping; the hierarchical model validates with the validation cells' own patient shifts). As in H4, the shift is absent from the label-free score for the unseen patient, so the flag rate asks whether averaging over the prior changes which cells look unusual.

**Reported, LOPO, five repeats, held-out blocks of the unseen patient.** (1) Accuracy: fraction of the unseen patient's ceiling, Spearman. (2) **Predictive intervals**: for each held-out cell, the 10th to 90th percentile (80% interval) of the posterior-predictive neighbor fraction of each type, from DM counts at the cell's own N (mixture over z for the hierarchical model); mean interval width (in fraction units, mean over cells and the 11 types) and the **coverage** of the observed fraction (nominal 80%). (3) Held-out **predictive NLL** of the observed counts (marginal over z for the hierarchical model). (4) **Flag rate**: label-free score = log pmf of the model at its own expected counts for N0 = 6 (marginal over z for the hierarchical model); the threshold flags 10% of the 1,000 pooled validation cells of the training patients; the share of the unseen patient's held-out cells flagged. The question for SNU18 is whether the hierarchical model's intervals are wider and its flag rate higher than the plain DM's, that is, whether it now signals that it does not know."""),
("code", lib),
("code", """import json
from scipy.special import logsumexp
S_MC = 64
class HNet(nn.Module):
    def __init__(self, n_pat = 3):
        super().__init__(); self.body = nn.Sequential(nn.Linear(347, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU()); self.out = nn.Linear(128, 12); self.z = nn.Parameter(torch.zeros(n_pat, 11)); self.log_sig = nn.Parameter(torch.tensor(-0.5))
    def forward(self, x, pat = None, zdraw = None):
        o = self.out(self.body(x)); z = self.z[pat] if pat is not None else zdraw
        m = F.softmax(o[:, :11] + z, 1); A = torch.exp(o[:, 11] + 2.0).clamp(0.05, 1e4); return A[:, None] * m, m
def train_h(Z, pat, C, N, fit, val, seed, max_steps = 4000, lr = 5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = HNet(); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val); n_all = len(fit)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); a, _ = net(Z[b], pat[b]); sig = net.log_sig.exp()
        loss = -dm_logpmf(a, C[b], N[b]).mean() + ((net.z ** 2).sum() / (2 * sig ** 2) + net.z.shape[0] * 11 * net.log_sig) / n_all
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): a, _ = net(Z[vi], pat[vi]); v = -dm_logpmf(a, C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
def sample_counts(alpha, Nn, rng):
    g = rng.gamma(alpha); p = g / g.sum(1, keepdims = True); out = np.zeros_like(p); rem = Nn.astype(np.int64).copy(); mass = np.ones(len(p))
    for j in range(p.shape[1] - 1):
        pj = np.clip(p[:, j] / np.maximum(mass, 1e-12), 0, 1); nj = rng.binomial(rem, pj); out[:, j] = nj; rem = rem - nj; mass = mass - p[:, j]
    out[:, -1] = rem; return out
def mixture_stats(alpha_fn, Z, C, N, test, rng, S = S_MC):
    # alpha_fn(zdraw[S]) -> alpha (n,11) for each draw; returns marginal NLL, interval width, coverage, and own-prediction scores
    n = len(test); Ct = C[test]; Nt = N[test]; lp = np.zeros((S, n)); fr = np.zeros((S, n, 11), np.float32); own = np.zeros((S, n))
    for s in range(S):
        a = alpha_fn(s)[test]; lp[s] = dm_logpmf(torch.tensor(a), torch.tensor(Ct), torch.tensor(Nt)).numpy(); cnt = sample_counts(a, Nt, rng); fr[s] = cnt / np.maximum(Nt[:, None], 1)
        ph = a / a.sum(1, keepdims = True); own[s] = dm_logpmf(torch.tensor(a), torch.tensor(6.0 * ph), torch.full((n,), 6.0)).numpy()
    q10, q90 = np.percentile(fr, 10, axis = 0), np.percentile(fr, 90, axis = 0); yo = Ct / np.maximum(Nt[:, None], 1); ok = Nt > 0
    return dict(nll = float(-(logsumexp(lp, 0) - np.log(S)).mean()), width = float((q90 - q10)[ok].mean()), coverage = float(((yo >= q10 - 1e-9) & (yo <= q90 + 1e-9))[ok].mean()), own = logsumexp(own, 0) - np.log(S))
rows, taus = [], []
Call = torch.tensor(np.vstack([P[q]["counts"] for q in PATS])); 
for unseen in PATS:
    others = [q for q in PATS if q != unseen]; U = P[unseen]; Xo = np.vstack([P[q]["X"] for q in others]); Co = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); patid = np.concatenate([[i] * len(P[q]["X"]) for i, q in enumerate(others)])
    for rep in range(5):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]; rng_ = np.random.default_rng(1000 * rep + 7); order = rng_.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
        mu, sd = stats(Xo[fit]); Zo = torch.tensor(zs(Xo, mu, sd)); Zu = torch.tensor(zs(U["X"], mu, sd)); rng = np.random.default_rng(rep)
        # plain DM (R1 head)
        net0 = train_dm(Zo, torch.tensor(Co), torch.tensor(No), fit, val, rep)
        with torch.no_grad(): a0_u = alpha_of(net0(Zu)).numpy(); a0_v = alpha_of(net0(Zo[torch.tensor(val)])).numpy()
        pred0 = a0_u[test] / a0_u[test].sum(1, keepdims = True); st0 = mixture_stats(lambda s: a0_u, Zu, U["counts"], U["total"], test, rng); own_v0 = dm_logpmf(torch.tensor(a0_v), torch.tensor(6.0 * a0_v / a0_v.sum(1, keepdims = True)), torch.full((len(a0_v),), 6.0)).numpy()
        thr0 = np.percentile(own_v0, 10); rows.append(dict(model = "plain DM (R1)", unseen = unseen, repeat = rep, fraction = r2(y, pred0) / U["ceil"], spearman = spearman_mean(pred0, y), nll = st0["nll"], width = st0["width"], coverage = st0["coverage"], flag = float((st0["own"] < thr0).mean())))
        # hierarchical DM
        netH = train_h(Zo, torch.tensor(patid), torch.tensor(Co), torch.tensor(No), fit, val, rep); tau = float(netH.log_sig.detach().exp()); zs_ = netH.z.detach().numpy(); taus.append(dict(unseen = unseen, repeat = rep, sigma = tau, **{"znorm_" + q: float(np.linalg.norm(zs_[i])) for i, q in enumerate(others)}))
        zdraw = torch.tensor(rng.normal(0, tau, (S_MC, 11)).astype(np.float32))
        with torch.no_grad():
            def alpha_u(s):
                with torch.no_grad(): return netH(Zu, zdraw = zdraw[s][None, :].expand(len(Zu), 11))[0].numpy()
            m_u = np.mean([netH(Zu, zdraw = zdraw[s][None, :].expand(len(Zu), 11))[1].numpy() for s in range(S_MC)], 0)
            valZ = Zo[torch.tensor(val)]; own_v = []
            for s in range(S_MC):
                a = netH(valZ, zdraw = zdraw[s][None, :].expand(len(valZ), 11))[0].numpy(); own_v.append(dm_logpmf(torch.tensor(a), torch.tensor(6.0 * a / a.sum(1, keepdims = True)), torch.full((len(a),), 6.0)).numpy())
            own_v = logsumexp(np.array(own_v), 0) - np.log(S_MC)
        predH = m_u[test]; stH = mixture_stats(alpha_u, Zu, U["counts"], U["total"], test, rng); thrH = np.percentile(own_v, 10)
        rows.append(dict(model = "hierarchical DM, patient shift on the mean", unseen = unseen, repeat = rep, fraction = r2(y, predH) / U["ceil"], spearman = spearman_mean(predH, y), nll = stH["nll"], width = stH["width"], coverage = stH["coverage"], flag = float((stH["own"] < thrH).mean())))
        print(unseen, rep, "plain %.3f cov %.2f width %.3f flag %.2f | hierarchical %.3f cov %.2f width %.3f flag %.2f (tau %.2f) | %.0fs" % (rows[-2]["fraction"], rows[-2]["coverage"], rows[-2]["width"], rows[-2]["flag"], rows[-1]["fraction"], rows[-1]["coverage"], rows[-1]["width"], rows[-1]["flag"], tau, time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_h4b.csv", index = False); pd.DataFrame(taus).to_csv("results_h4b_tau.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); R1 = b.xs("DM, leave-one-patient-out (pooled scaling)", level=1)
g = res.groupby(["unseen", "model"])[["fraction", "spearman", "nll", "width", "coverage", "flag"]].mean().unstack("model"); g.to_csv("results_h4b_table.csv"); print("stored R1 LOPO fraction:", R1.fraction.round(3).to_dict()); print()
for k in ["fraction", "spearman", "nll", "width", "coverage", "flag"]: print(k); print(g[k].round(3).to_string()); print()
print("sd over repeats of the fraction:"); print(res.groupby(["unseen", "model"]).fraction.std().unstack("model").round(3).to_string()); print()
print("learned tau and the training patients' effects (mean over repeats):"); print(pd.read_csv("results_h4b_tau.csv").groupby("unseen").mean(numeric_only = True).drop(columns = "repeat").round(2).to_string())"""),
]
build("h4b_hierarchical_mean.ipynb", cells)
