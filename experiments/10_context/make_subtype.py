from nbtools import build
lib = open("lopo_lib.py").read()
cells = [
("md", """# DM head with the fine subtype as a learned input (SNU21 pipeline)

Same DM head as R1 with the authors' fine subtype (9 labels, shared by all four patients) turned into a **learned 16-dimensional embedding** concatenated to the 347 standardized genes (input 363); during training the subtype of 10% of the cells in a batch is replaced by a shared 'unknown' token so that the token is learned. Same folds, seeds, validation cells, scaling and scoring as R1: within patient (block holdout, own-patient scaling) and leave one patient out (pooled-training scaling), five repeats. Fraction of the patient's ceiling, next to the plain DM head (R1, same folds)."""),
("code", lib),
("code", """SUBS = sorted(set(np.concatenate([P[p]["sub"] for p in PATS]))); sid = {s: i for i, s in enumerate(SUBS)}; UNK = len(SUBS); print(len(SUBS), "subtypes:", SUBS)
class SubNet(nn.Module):
    def __init__(self, d = 347, k = 16):
        super().__init__(); self.emb = nn.Embedding(len(SUBS) + 1, k); self.body = nn.Sequential(nn.Linear(d + k, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 11))
    def forward(self, x): return self.body(torch.cat([x[:, :-1], self.emb(x[:, -1].long())], 1))
def with_sub(Z, p, idx = None): s = np.array([sid[t] for t in P[p]["sub"]], np.float32); s = s if idx is None else s[idx]; return np.hstack([Z, s[:, None]]).astype(np.float32)
def train_sub(Z, C, N, fit, val, seed, max_steps = 4000, lr = 5e-4, p_drop = 0.1):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = SubNet(); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); x = Z[b].clone(); drop = torch.tensor(rng.random(128) < p_drop); x[drop, -1] = UNK; loss = -dm_logpmf(alpha_of(net(x)), C[b], N[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = -dm_logpmf(alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
def score(net, Zte, y, ceil):
    with torch.no_grad(): a = alpha_of(net(torch.tensor(Zte))); p = (a / a.sum(1, keepdim = True)).numpy()
    return r2(y, p) / ceil, spearman_mean(p, y)
rows = []
for p in PATS:                                                    # within patient, block holdout
    U = P[p]
    for rep in range(5):
        te = np.where(U["hold"][:, rep])[0]; tr = np.where(~U["hold"][:, rep])[0]; o = np.random.default_rng(1000 + rep).permutation(tr); val, fit = o[:1000], o[1000:]; mu, sd = stats(U["X"][tr]); Z = torch.tensor(with_sub(zs(U["X"], mu, sd), p))
        net = train_sub(Z, torch.tensor(U["counts"]), torch.tensor(U["total"]), fit, val, rep); f, s_ = score(net, Z[te].numpy(), U["comp"][te], U["ceil"]); rows.append(dict(setting = "within patient", patient = p, repeat = rep, fraction = f, spearman = s_)); print("within", p, rep, round(f, 3), flush = True)
for unseen in PATS:                                               # leave one patient out
    others = [q for q in PATS if q != unseen]; Xo = np.vstack([P[q]["X"] for q in others]); So = np.concatenate([np.array([sid[t] for t in P[q]["sub"]], np.float32) for q in others]); Co = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); U = P[unseen]
    for rep in range(5):
        te = np.where(U["hold"][:, rep])[0]; o = np.random.default_rng(1000 * rep + 7).permutation(len(Xo)); val, fit = o[:1000], o[1000:]; mu, sd = stats(Xo[fit]); Z = torch.tensor(np.hstack([zs(Xo, mu, sd), So[:, None]]).astype(np.float32)); Zu = with_sub(zs(U["X"][te], mu, sd), unseen, te)
        net = train_sub(Z, torch.tensor(Co), torch.tensor(No), fit, val, rep); f, s_ = score(net, Zu, U["comp"][te], U["ceil"]); rows.append(dict(setting = "leave one patient out", patient = unseen, repeat = rep, fraction = f, spearman = s_)); print("LOPO", unseen, rep, round(f, 3), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_subtype_embedding.csv", index = False)"""),
("code", """pd.set_option("display.width", 220)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv").groupby(["unseen", "model"])[["fraction", "spearman"]].mean(); base = pd.concat([r1.xs("DM, within patient", level = 1).assign(setting = "within patient"), r1.xs("DM, leave-one-patient-out (pooled scaling)", level = 1).assign(setting = "leave one patient out")]).reset_index().rename(columns = {"unseen": "patient"})
g = res.groupby(["setting", "patient"])[["fraction", "spearman"]].mean().reset_index(); T = g.merge(base, on = ["setting", "patient"], suffixes = (" with subtype embedding", " plain DM head (R1)")); T.to_csv("results_subtype_embedding_table.csv", index = False); print(T.round(3).to_string(index = False))
print("sd over repeats of the subtype-embedding fraction:", res.groupby(["setting", "patient"]).fraction.std().round(3).to_dict())
print("mean over patients:", T.groupby("setting")[["fraction with subtype embedding", "fraction plain DM head (R1)"]].mean().round(3).to_dict())"""),
]
build("subtype_embedding.ipynb", cells)
