from nbtools import build
import os
lib = open("lopo_lib.py").read(); g4 = open("g4_lib.py").read(); SMOKE = os.environ.get("G4_SMOKE") == "1"
cells = [
("md", """# STEP 10, G4: affinity-availability DM

**Model.** The DM mean is $p_k(x) = \\mathrm{softmax}_k(\\log a_k(x) + \\log\\pi_k)$, where $a(x)$ is the network output (11 positive affinities, the network outputs $\\log a$) and $\\pi$ is the patient's **neighbor-type availability**: the share of each type among all labeled cells of the patient's section (`results/type_frequencies_raw.json`), held fixed and not learned. The concentration of the Dirichlet-multinomial comes from a twelfth network output ($s(x)$ = softplus + 0.1), so $\\alpha = s(x)\\,p(x)$. Everything else is as in R1: same architecture body (347-256-128), loss (DM negative log likelihood on the Delaunay-50 neighbor counts), early stopping on 1,000 pooled validation cells, pooled-training input scaling, five repeats, same folds and seeds, fraction of the patient's own block ceiling.

**LOPO.** Train on three patients, each cell with **its own patient's** $\\pi$; score the held-out blocks of the fourth. Three ways to give the unseen patient its $\\pi$: (i) **labels**: its true type frequencies (an oracle, like G0's); (ii) **transductive**: estimated from expression only, labels unused, by iterating $\\pi \\leftarrow$ mean over the unseen patient's myeloid cells of $\\mathrm{softmax}(\\log a(x)+\\log\\pi)$ from the training patients' mean $\\pi$ until the mean predicted composition equals $\\pi$ (the implied contact frequency of myeloid cells with each type; this is the prior-shift EM of Saerens et al. 2002, and its fixed point is the contact frequency, which is not the same quantity as the global type frequency: it is reported against the true frequencies below); (iii) a **control** with the training patients' mean $\\pi$, which carries no information about the unseen patient."""),
("code", lib),
("code", g4),
("code", f"""import json
TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]; PI = dict()
for p in PATS:
    fr = np.array([TF["xenium"][p][t] for t in TYPES], float); fr = np.maximum(fr / fr.sum(), 1e-4); PI[p] = fr / fr.sum()
print("pi (type frequencies):"); print(pd.DataFrame(PI, index = TYPES).round(3).T.to_string())
STEPS = {100 if SMOKE else 4000}
rows = []; pihat = []
for unseen in PATS[:{1 if SMOKE else 4}]:
    others = [q for q in PATS if q != unseen]; U = P[unseen]
    Xo = np.vstack([P[q]["X"] for q in others]); Co = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); logpi_o = np.vstack([np.tile(np.log(PI[q]), (len(P[q]["X"]), 1)) for q in others]).astype(np.float32)
    pi_train_mean = np.mean([PI[q] for q in others], 0)
    for rep in range({1 if SMOKE else 5}):
        t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; y = U["comp"][test]
        rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Xo)); val, fit = order[:1000], order[1000:]
        mu, sd = stats(Xo[fit]); net = train_g4(torch.tensor(zs(Xo, mu, sd)), torch.tensor(logpi_o), torch.tensor(Co), torch.tensor(No), fit, val, rep, max_steps = STEPS)
        la_all = log_affinity(net, zs(U["X"], mu, sd))                                   # log a(x) for the whole unseen target population
        pi_em, n_it, last = estimate_pi(la_all, pi_train_mean)
        for name, pi_u in [("labels", PI[unseen]), ("transductive", pi_em), ("control (training mean)", pi_train_mean)]:
            p = predict_p(la_all[test], np.log(pi_u)); rows.append(dict(unseen = unseen, repeat = rep, pi = name, fraction = r2(y, p) / U["ceil"], spearman = spearman_mean(p, y)))
        pihat.append(dict(unseen = unseen, repeat = rep, em_iterations = n_it, em_last_change = last, L1_to_true = np.abs(pi_em - PI[unseen]).sum(), L1_control_to_true = np.abs(pi_train_mean - PI[unseen]).sum(), neo_true = PI[unseen][TYPES.index("neoplastic")], neo_em = pi_em[TYPES.index("neoplastic")], myeloid_true = PI[unseen][TYPES.index("myeloid")], myeloid_em = pi_em[TYPES.index("myeloid")], mean_pred_neo = predict_p(la_all, np.log(pi_em))[:, TYPES.index("neoplastic")].mean(), true_mean_comp_neo = U["comp"][:, TYPES.index("neoplastic")].mean()))
        print(unseen, rep, {{r["pi"]: round(r["fraction"], 3) for r in rows[-3:]}}, "| EM iterations %d | %.0fs" % (n_it, time.time() - t0), flush = True)
res = pd.DataFrame(rows); res.to_csv("results_g4_lopo.csv", index = False); pd.DataFrame(pihat).to_csv("results_g4_pi_estimates.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
g0 = pd.read_csv("results_g0_table.csv"); g0 = g0[g0.variant.str.startswith("regional + freq")].set_index("unseen")
T = pd.DataFrame({"R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "G0 oracle context": g0.lopo})
g = res.groupby(["unseen", "pi"])[["fraction", "spearman"]].mean().unstack("pi"); T = T.join(g["fraction"].add_prefix("G4 pi: ")); T.to_csv("results_g4_table.csv"); print("fraction of the unseen patient's ceiling, LOPO:"); print(T.round(3).to_string()); print()
sp_ = pd.concat([b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman.rename("R1 Spearman"), g["spearman"].add_prefix("G4 Spearman, pi: ")], axis = 1); print(sp_.round(3).to_string()); print()
print("sd over repeats of the G4 fractions:"); print(res.groupby(["unseen", "pi"]).fraction.std().unstack("pi").round(3).to_string()); print()
print("transductive pi against the true type frequencies (mean over repeats):"); print(pd.DataFrame(pihat).groupby("unseen").mean(numeric_only = True).drop(columns = "repeat").round(3).to_string())"""),
]
build("g4_affinity_availability.ipynb", cells)
