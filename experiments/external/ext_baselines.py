"""Extra baselines on the external datasets, same folds, ceilings and focal cells as ext_lib: MLP with MSE (softmax output), multinomial head, Tangram-style mapping, and (LOSO only) kNN, ridge and the subtype-mean floor.
Within-sample: train on the section's non-held tiles, test on the held tiles. LOSO: train on the other group (patient or animal), test on each section of the held-out group (its held tiles)."""
from ext_lib import *
def train_head(Z, C, N, Y, fit, val, seed, kind, max_steps = 4000, lr = 5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make_head(Z.shape[1], C.shape[1]); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    def loss_fn(out, idx):
        if kind == "mse": return ((F.softmax(out, 1) - Y[idx]) ** 2).sum(1).mean()
        return -(C[idx] * F.log_softmax(out, 1)).sum(1).mean()                                    # multinomial negative log-likelihood (the constant coefficient is dropped)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); loss = loss_fn(net(Z[b]), b); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = loss_fn(net(Z[vi]), vi).item()
            if v < best - 1e-5: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
def predict_softmax(net, Z):
    with torch.no_grad(): return F.softmax(net(torch.tensor(Z)), 1).numpy()
def tangram_map(Sq, G, seed, steps = 200, lr = 0.1, lam_d = 1.0):
    """Tangram objective (Biancalani et al. 2021, cells mode): gene-wise and cell-wise cosine similarity plus a uniform-density KL term; M is a softmax over the reference cells"""
    torch.manual_seed(seed); S = torch.tensor(Sq); Gt = torch.tensor(G); W = torch.randn(len(S), len(Gt), requires_grad = True); opt = torch.optim.Adam([W], lr = lr); d = torch.full((len(Gt),), 1.0 / len(Gt))
    for it in range(steps):
        M = torch.softmax(W, dim = 1); Gp = M.T @ S; g1 = F.cosine_similarity(Gp, Gt, dim = 0).mean(); g2 = F.cosine_similarity(Gp, Gt, dim = 1).mean(); m = M.mean(0); kl = (m * (torch.log(m + 1e-12) - torch.log(d))).sum()
        loss = -g1 - g2 + lam_d * kl; opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return torch.softmax(W, dim = 1).numpy()
def tangram_predict(Xq, Xref, Yref, seed, chunk = 2000, n_ref = 5000):
    rng = np.random.default_rng(seed); ref = rng.choice(len(Xref), min(n_ref, len(Xref)), replace = False); out = np.zeros((len(Xq), Yref.shape[1]), np.float32)
    for s in range(0, len(Xq), chunk): M = tangram_map(Xq[s:s + chunk], Xref[ref], seed); out[s:s + chunk] = M @ Yref[ref]
    return out
def run_within_extra(S, models = ("MLP (MSE)", "multinomial head", "Tangram-style mapping"), rep_list = range(5), tangram_reps = range(5)):
    rows = []
    for rep in rep_list:
        t0 = time.time(); te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]; tr = np.where(~S["hold"][:, rep] & (S["N"] >= 1))[0]; o = np.random.default_rng(1000 + rep).permutation(tr); nv = n_val(len(tr)); val, fit = o[:nv], o[nv:]; ce = S["ceil"][rep]
        mu, sd = stats(S["X"][tr]); Z = torch.tensor(zs(S["X"], mu, sd)); C, N, Y = torch.tensor(S["C"]), torch.tensor(S["N"]), torch.tensor(S["Y"]); res = {}; secs = {}
        for name, kind in (("MLP (MSE)", "mse"), ("multinomial head", "mult")):
            if name in models: t1 = time.time(); net = train_head(Z, C, N, Y, fit, val, rep, kind); res[name] = predict_softmax(net, zs(S["X"][te], mu, sd)); secs[name] = time.time() - t1
        if "Tangram-style mapping" in models and rep in tangram_reps: t1 = time.time(); res["Tangram-style mapping"] = tangram_predict(zs(S["X"][te], mu, sd), zs(S["X"][tr], mu, sd), S["Y"][tr], rep); secs["Tangram-style mapping"] = time.time() - t1
        for m, p in res.items(): rows.append(dict(setting = "within sample", model = m, sample = S["name"], repeat = rep, n_test = len(te), n_train = len(tr), seconds = secs[m], **score(p, S["Y"][te], ce)))
        print(S["name"], rep, {m: round(r["fraction"], 3) for m, r in zip(res, rows[-len(res):])}, "%.0fs" % (time.time() - t0), flush = True)
    return rows
def run_loso_extra(groups, models = ("MLP (MSE)", "multinomial head", "kNN regression", "ridge", "subtype-mean floor", "Tangram-style mapping"), rep_list = range(5), tangram_reps = range(5)):
    rows = []
    for g, secs_ in groups.items():
        others = [s for h, ss in groups.items() if h != g for s in ss]; keep = lambda s: s["N"] >= 1
        Xo = np.vstack([s["X"][keep(s)] for s in others]); Co = np.vstack([s["C"][keep(s)] for s in others]); No = np.concatenate([s["N"][keep(s)] for s in others]); Yo = np.vstack([s["Y"][keep(s)] for s in others]); So = np.concatenate([s["sub"][keep(s)] for s in others])
        for rep in rep_list:
            t0 = time.time(); o = np.random.default_rng(1000 * rep + 7).permutation(len(Xo)); nv = n_val(len(Xo)); val, fit = o[:nv], o[nv:]; mu, sd = stats(Xo[fit]); Z = torch.tensor(zs(Xo, mu, sd)); C, N, Y = torch.tensor(Co), torch.tensor(No), torch.tensor(Yo); nets = {}; secs = {}
            for name, kind in (("MLP (MSE)", "mse"), ("multinomial head", "mult")):
                if name in models: t1 = time.time(); nets[name] = train_head(Z, C, N, Y, fit, val, rep, kind); secs[name] = time.time() - t1
            for S in secs_:
                te = np.where(S["hold"][:, rep] & (S["N"] >= 1))[0]; Xte = S["X"][te]; yte = S["Y"][te]; ce = S["ceil"][rep]; res = {}
                for name in nets: res[name] = predict_softmax(nets[name], zs(Xte, mu, sd))
                if "kNN regression" in models: t1 = time.time(); res["kNN regression"] = knn_predict(Xo, Yo, Xte, seed = rep); secs["kNN regression"] = time.time() - t1
                if "ridge" in models: t1 = time.time(); perm = np.random.default_rng(1000 * rep + 7).permutation(len(Xo)); res["ridge"], _ = ridge_predict(Xo[perm], Yo[perm], Xte, np.arange(len(Xo))[nv:], np.arange(len(Xo))[:nv]); secs["ridge"] = time.time() - t1
                if "subtype-mean floor" in models: res["subtype-mean floor"] = floor_predict(So, Yo, S["sub"][te]); secs["subtype-mean floor"] = 0.0
                if "Tangram-style mapping" in models and rep in tangram_reps: t1 = time.time(); res["Tangram-style mapping"] = tangram_predict(zs(Xte, mu, sd), zs(Xo, mu, sd), Yo, rep); secs["Tangram-style mapping"] = time.time() - t1
                for m, p in res.items(): rows.append(dict(setting = "LOSO", model = m, sample = S["name"], group = g, repeat = rep, n_test = len(te), n_train = len(Xo), seconds = secs.get(m, 0.0), **score(p, yte, ce)))
            print("LOSO", g, rep, {(r["sample"][-6:], r["model"][:6]): round(r["fraction"], 2) for r in rows[-len(secs_) * len(models):][:6]}, "%.0fs" % (time.time() - t0), flush = True)
    return rows
