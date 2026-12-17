import sys; sys.path.insert(0, "../10_context"); from nbtools import build
cells = [
("md", """# 3. Context from the dissociated population with a graph, as model input

Each variant gives the DM head what the cell's **expression neighbors** express. The graph is the k-nearest-neighbor graph in expression space (50 principal components of the standardized genes), built inside a population: inside the training cells for training (inside each training patient for leave-one-patient-out), and inside the target population at test time (the held-out tiles within patient; the unseen patient for leave-one-patient-out; the patient's scRNA cells). No spatial position and no label of the target is used.

* **a15, a50**: mean expression of the k = 15 or 50 neighbors concatenated to the cell's own expression.
* **b**: one GraphSAGE layer, ReLU(W_self x + W_nb mean(x_nb)), in front of the MLP, trained end to end (k = 15). With a fixed graph and one layer, this is a function of the cell and its neighbor mean, so it differs from a15 by one learned layer.
* **c**: b with the graph built in the Harmony-corrected space (batch = patient across the four Xenium patients; batch = platform for the scRNA graph). This uses the unseen patient's expression, no labels.

Plain DM is rerun with the same code, folds and validation draws. Earlier routes G0c(ii) (rings smoothed over Harmony neighbors), H2 (multicellular programs) and the oracle context G0b (true surrounding labels) are read from `experiments/10_context/`. scRNA distance: Wasserstein distance in sd units between predicted scRNA compositions and true held-out Xenium compositions, within matched subtypes (the definition of the transfer step), no alignment term."""),
("code", open("common11.py").read()),
("code", """import torch.nn as nn, harmonypy as hm
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.stats import wasserstein_distance
D = {p: load(p) for p in PATS}
for p in PATS:
    sm = pd.read_csv(ROOT + p + "/scrna_meta.csv"); D[p]["Xs"] = np.load(ROOT + p + "/scrna_expr.npy"); D[p]["sub_s"] = sm.subtype.astype(str).str.strip().str.lower().str.replace("granulocytes", "granulocyte").values; D[p]["sub"] = np.array([s.replace("granulocytes", "granulocyte") for s in D[p]["sub"]])
def harmony(M, batch):
    mu, sd = E.stats(M); pcs = PCA(50, random_state = 0).fit_transform(E.zs(M, mu, sd)); ho = hm.run_harmony(pcs, pd.DataFrame({"b": batch}), "b", max_iter_harmony = 20, verbose = False); Z = np.asarray(ho.Z_corr); return (Z.T if Z.shape[0] == pcs.shape[1] else Z).astype(np.float32)
Hx = harmony(np.vstack([D[p]["X"] for p in PATS]), np.concatenate([[p] * len(D[p]["X"]) for p in PATS])); off = 0
for p in PATS:
    n = len(D[p]["X"]); D[p]["H"] = Hx[off:off + n]; off += n
    both = harmony(np.vstack([D[p]["X"], D[p]["Xs"]]), ["xenium"] * n + ["scrna"] * len(D[p]["Xs"])); D[p]["Hs"] = both[n:]
print("Harmony done")
def nbr_mean(Zin, space, k):
    "mean of the standardized expression of the k nearest cells (self excluded) of the same population"
    k = min(k, len(Zin) - 1); idx = NearestNeighbors(n_neighbors = k + 1).fit(space).kneighbors(space)[1][:, 1:]; return Zin[idx].mean(1).astype(np.float32)
def pcs_of(Zin, pca): return pca.transform(Zin).astype(np.float32)"""),
("code", """class Sage(nn.Module):
    def __init__(s): super().__init__(); s.self_ = nn.Linear(347, 347); s.nb = nn.Linear(347, 347, bias = False); s.mlp = E.make_head(347, 11)
    def forward(s, x): return s.mlp(torch.relu(s.self_(x[:, :347]) + s.nb(x[:, 347:])))
def train(Z, C, N, fit, val, seed, kind, max_steps = 4000, lr = 5e-4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Sage() if kind in ("b", "c") else E.make_head(Z.shape[1], 11); opt = torch.optim.Adam(net.parameters(), lr = lr, weight_decay = 1e-4); best, state, bad = 1e9, None, 0; vi = torch.tensor(val)
    for step in range(max_steps):
        net.train(); b = torch.tensor(rng.choice(fit, 128, replace = len(fit) < 128)); loss = -E.dm_logpmf(E.alpha_of(net(Z[b])), C[b], N[b]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            net.eval()
            with torch.no_grad(): v = -E.dm_logpmf(E.alpha_of(net(Z[vi])), C[vi], N[vi]).mean().item()
            if v < best - 1e-4: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
    net.load_state_dict(state); net.eval(); return net
VAR = ["plain", "a15", "a50", "b", "c"]; K_OF = {"a15": 15, "a50": 50, "b": 15, "c": 15}
def features(kind, X, H, mu, sd, pca):
    Z = E.zs(X, mu, sd)
    if kind == "plain": return Z
    return np.hstack([Z, nbr_mean(Z, H if kind == "c" else pcs_of(Z, pca), K_OF[kind])])
def agree(pred, ref, sub_p, sub_r):
    sd = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd[j] > 1e-6]; ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]
    allc = float(np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in dims])); w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in dims] for t in ts]); return allc, float((w[:, None] * per).sum(0).mean())"""),
("code", """rows, dist = [], []
for p in PATS:                                                      # within patient
    U = D[p]
    for rep in range(5):
        te = np.where(U["hold"][:, rep])[0]; tr = np.where(~U["hold"][:, rep])[0]; o = np.random.default_rng(1000 + rep).permutation(tr); nv = E.n_val(len(tr)); mu, sd = E.stats(U["X"][tr]); pca = PCA(50, random_state = rep).fit(E.zs(U["X"][tr], mu, sd))
        pos = np.full(len(U["X"]), -1); pos[tr] = np.arange(len(tr)); fit, val = pos[o[nv:]], pos[o[:nv]]; C, N = torch.tensor(U["C"][tr]), torch.tensor(U["N"][tr]); Y = U["C"][te] / U["N"][te][:, None]
        for kind in VAR:
            t0 = time.time(); Ztr = torch.tensor(features(kind, U["X"][tr], U["H"][tr], mu, sd, pca)); net = train(Ztr, C, N, fit, val, rep, kind)
            pred = E.predict_dm(net, features(kind, U["X"][te], U["H"][te], mu, sd, pca)); r = E.r2(Y, pred); ps = E.predict_dm(net, features(kind, U["Xs"], U["Hs"], mu, sd, pca)); a_all, a_sub = agree(ps, Y, U["sub_s"], U["sub"][te])
            rows.append(dict(setting = "within patient", patient = p, variant = kind, repeat = rep, R2 = r, fraction = r / U["ceil"]["mean"], spearman = E.spearman_mean(pred, Y))); dist.append(dict(patient = p, variant = kind, repeat = rep, w1_all_cells = a_all, w1_within_subtypes = a_sub))
        print(p, rep, {x["variant"]: round(x["fraction"], 2) for x in rows[-5:]}, flush = True)
pd.DataFrame(rows).to_csv("results_3_within.csv", index = False); pd.DataFrame(dist).to_csv("results_3_scrna_distance.csv", index = False)"""),
("code", """lopo = []
for unseen in PATS:                                                 # leave one patient out
    others = [p for p in PATS if p != unseen]; U = D[unseen]; Xo = np.vstack([D[p]["X"] for p in others]); Co = np.vstack([D[p]["C"] for p in others]); No = np.concatenate([D[p]["N"] for p in others])
    for rep in range(5):
        o = np.random.default_rng(1000 * rep + 7).permutation(len(Xo)); nv = E.n_val(len(Xo)); val, fit = o[:nv], o[nv:]; mu, sd = E.stats(Xo[fit]); pca = PCA(50, random_state = rep).fit(E.zs(Xo[fit], mu, sd)); te = np.where(U["hold"][:, rep])[0]; Y = U["C"][te] / U["N"][te][:, None]
        for kind in VAR:
            Ztr = torch.tensor(np.vstack([features(kind, D[p]["X"], D[p]["H"], mu, sd, pca) for p in others])); net = train(Ztr, torch.tensor(Co), torch.tensor(No), fit, val, rep, kind)
            pred = E.predict_dm(net, features(kind, U["X"], U["H"], mu, sd, pca)[te]); r = E.r2(Y, pred); lopo.append(dict(setting = "leave one patient out", patient = unseen, variant = kind, repeat = rep, R2 = r, fraction = r / U["ceil"]["mean"], spearman = E.spearman_mean(pred, Y)))
        print("LOPO", unseen, rep, {x["variant"]: round(x["fraction"], 2) for x in lopo[-5:]}, flush = True)
pd.DataFrame(lopo).to_csv("results_3_lopo.csv", index = False)"""),
("code", """res = pd.concat([pd.read_csv("results_3_within.csv"), pd.read_csv("results_3_lopo.csv")]); T = res.groupby(["setting", "variant", "patient"]).fraction.mean().unstack("patient").loc[:, PATS]
names = {"plain": "plain DM", "a15": "a: neighbor mean, k = 15", "a50": "a: neighbor mean, k = 50", "b": "b: GraphSAGE", "c": "c: GraphSAGE, Harmony graph"}
t = T.loc["leave one patient out"].loc[VAR].rename(index = names)
for lab, f_, col_ in [("G0c(ii): rings smoothed over Harmony neighbors", "../10_context/results_g0c_table.csv", "(ii) smoothed, k=30 and 100"), ("H2: multicellular programs", "../10_context/results_h2_table.csv", "own factorization of the unseen patient (as specified)"), ("oracle context (true surrounding labels)", "../10_context/results_g0b_table.csv", None)]:
    q = pd.read_csv(f_)
    if col_ is None: q = q[q.variant == "annulus 100 + ring 100-200"] if "variant" in q else q; v = q.set_index("unseen")["lopo"]
    else: v = q.set_index("unseen")[col_]
    t.loc[lab] = v.reindex(PATS).values
t.to_csv("results_3_table_lopo.csv"); w = T.loc["within patient"].loc[VAR].rename(index = names); w.to_csv("results_3_table_within.csv")
dd = pd.read_csv("results_3_scrna_distance.csv").groupby(["variant", "patient"]).w1_within_subtypes.mean().unstack("patient").loc[VAR, PATS].rename(index = names); dd.to_csv("results_3_table_scrna.csv")
print("leave one patient out, fraction of ceiling"); print(t.round(3).to_string()); print(); print("within patient"); print(w.round(3).to_string()); print(); print("scRNA within-subtype distance (lower is closer)"); print(dd.round(3).to_string())"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize = (13, 4.4), gridspec_kw = {"width_ratios": [1.7, 1]}); cols = ["#6b6b6b", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]; x = np.arange(4); w_ = 0.16; ax = axes[0]
for i, v in enumerate(VAR): ax.bar(x + (i - 2) * w_, t.loc[names[v], PATS], w_, color = cols[i], label = names[v])
for j, p in enumerate(PATS):
    ax.hlines(t.loc["oracle context (true surrounding labels)", p], j - 2.5 * w_, j + 2.5 * w_, color = "#2a9d5c", lw = 2, label = "true surrounding labels" if j == 0 else None); ax.hlines(w.loc["plain DM", p], j - 2.5 * w_, j + 2.5 * w_, color = "k", ls = "--", lw = 1.2, label = "within patient, plain DM" if j == 0 else None)
ax.set_xticks(x); ax.set_xticklabels(PATS); ax.set_ylabel("fraction of the ceiling"); ax.set_title("new patient"); ax.set_ylim(0, 1.25); ax.legend(frameon = False, fontsize = 8, ncol = 3, loc = "upper center"); ax.spines[["top", "right"]].set_visible(False); ax = axes[1]
for i, v in enumerate(VAR): ax.bar(x + (i - 2) * w_, dd.loc[names[v], PATS], w_, color = cols[i])
ax.set_xticks(x); ax.set_xticklabels(PATS); ax.set_ylabel("distance to Xenium within subtype (sd units)"); ax.set_title("scRNA (lower is closer)"); ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig("fig_3_population_context.png", dpi = 180); plt.show()"""),
]
build("step11_3_population_context.ipynb", cells)
