from nbtools import build
lib = open("lopo_lib.py").read(); g4 = open("g4_lib.py").read()
cells = [
("md", """# STEP 10, G4: interpretable affinities a(x) for SNU21

The G4 network is trained on SNU21 alone (training blocks of repeat 0, SNU21's own type frequencies as pi, same early stopping as the LOPO runs), and its affinity output log a(x) is read for every SNU21 myeloid cell. Because the softmax is invariant to adding a constant to log a, each cell's 11 log-affinities are **centered over the 11 neighbor types** (mean zero per cell); a positive value means the cell contacts that type more than its availability pi predicts (attraction), a negative value less (avoidance). The table averages the centered log-affinity over the cells of each myeloid state (the author subtype labels), together with the cell count. Exports: `g4_snu21_affinity_by_subtype.csv` (state x neighbor type), `g4_snu21_affinity_cells.npz` (cell-level, all 23-34k myeloid cells, with held-out flag). This is one seed and one patient: read it as a description of what the model learned in SNU21, not as a validated biological result (G4's cross-patient numbers are negative)."""),
("code", lib), ("code", g4),
("code", """import json
TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
U = P["SNU21"]; fr = np.array([TF["xenium"]["SNU21"][t] for t in TYPES], float); fr = np.maximum(fr / fr.sum(), 1e-4); pi = fr / fr.sum()
train = np.where(~U["hold"][:, 0])[0]; o = np.random.default_rng(1000).permutation(train); val, fit = o[:1000], o[1000:]; mu, sd = stats(U["X"][train]); Z = torch.tensor(zs(U["X"], mu, sd))
net = train_g4(Z, torch.tensor(np.tile(np.log(pi), (len(Z), 1)).astype(np.float32)), torch.tensor(U["counts"]), torch.tensor(U["total"]), fit, val, 0)
la = log_affinity(net, zs(U["X"], mu, sd)); la = la - la.mean(1, keepdims = True)
p = predict_p(la, np.log(pi)); test = np.where(U["hold"][:, 0])[0]; print("within-patient fraction of ceiling on the held-out blocks (repeat 0): %.3f; Spearman %.3f" % (r2(U["comp"][test], p[test]) / U["ceil"], spearman_mean(p[test], U["comp"][test])))
sub = U["sub"]; rows = []
for s_ in sorted(set(sub)):
    m = sub == s_
    if m.sum() >= 50: rows.append(dict(state = s_, n_cells = int(m.sum()), **{t: float(la[m][:, j].mean()) for j, t in enumerate(TYPES)}))
A = pd.DataFrame(rows).set_index("state"); A.to_csv("g4_snu21_affinity_by_subtype.csv"); np.savez("g4_snu21_affinity_cells.npz", log_a_centered = la.astype(np.float32), subtype = sub, held_out = U["hold"][:, 0], types = np.array(TYPES))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); print(A.round(2).to_string()); print("pi:", dict(zip(TYPES, pi.round(3))))
print("largest attractions / avoidances (state, neighbor type, centered log a):")
L = A.drop(columns = "n_cells").stack().sort_values(); print(L.head(6).round(2).to_string()); print(L.tail(6).round(2).to_string())"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = A.drop(columns = "n_cells"); fig, ax = plt.subplots(figsize = (9, 0.45 * len(M) + 2)); v = np.abs(M.values).max(); im = ax.imshow(M.values, cmap = "RdBu_r", vmin = -v, vmax = v, aspect = "auto")
ax.set_xticks(range(len(M.columns))); ax.set_xticklabels(M.columns, rotation = 45, ha = "right"); ax.set_yticks(range(len(M))); ax.set_yticklabels(["%s (n=%d)" % (s_, n) for s_, n in zip(M.index, A.n_cells)]); plt.colorbar(im, label = "centered log affinity (attract > 0, avoid < 0)"); ax.set_title("SNU21 myeloid states: learned affinity to neighbor types"); plt.tight_layout(); plt.savefig("g4_snu21_affinity.png", dpi = 150); plt.show()"""),
]
build("g4_snu21_affinity.ipynb", cells)
