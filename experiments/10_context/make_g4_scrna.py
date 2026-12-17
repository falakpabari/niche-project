from nbtools import build
import os
lib = open("lopo_lib.py").read(); g4 = open("g4_lib.py").read(); SMOKE = os.environ.get("G4_SMOKE") == "1"
cells = [
("md", """# STEP 10, G4 on scRNA: availability estimated transductively

**What.** The G4 model (DM mean = softmax(log a(x) + log pi)) trained per patient on that patient's Xenium training blocks with the STEP6 MMD alignment term to the patient's own scRNA (lambda = 1, as in R3's aligned arm: five fold models, predictions averaged over the five models), then applied to the patient's scRNA myeloid cells. The question is how to give the scRNA cells their availability pi: (i) **transductive** (the main result): estimated from the scRNA cells' own predictions with labels unused (the iteration of `estimate_pi`, started from the patient's Xenium type frequencies, the reference side); (ii) the patient's **Xenium type frequencies** fixed (the tissue prior, the analogue of R4c); (iii) the patient's **scRNA type frequencies** fixed (dissociation-biased, the analogue of R4b, same label mapping and floor as R4b). Each is scored with the STEP6 distance used in R3, R4b and R4c: within matched subtypes and over all cells, in sd units of the measured Xenium composition of all the patient's myeloid cells (lower is better; the constant-type guard of the audit is used), next to the uncorrected R3 aligned DM and R4b and R4c from `results_r4c_scrna_labelshift.csv`."""),
("code", lib),
("code", g4),
("code", f"""import json
from scipy.stats import wasserstein_distance
def mmd_features(a, b, scales = (0.5, 1.0, 2.0, 4.0)):
    d = a.shape[1]; a = a / d ** 0.5; b = b / d ** 0.5; x = torch.cat([a, b]); D2 = torch.cdist(x, x) ** 2
    K = sum(torch.exp(-D2 / (2 * s * s)) for s in scales); n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()
def agree(pred, ref, sub_p, sub_r):
    sd = ref.std(0); dims = [j for j in range(pred.shape[1]) if sd[j] > 1e-6]; all_cells = np.mean([wasserstein_distance(pred[:, j], ref[:, j]) / sd[j] for j in dims])
    ts = [t for t in set(sub_p) & set(sub_r) if (sub_r == t).sum() >= 20 and (sub_p == t).sum() >= 10]; w = np.array([(sub_p == t).sum() for t in ts], float); w /= w.sum()
    per = np.array([[wasserstein_distance(pred[sub_p == t][:, j], ref[sub_r == t][:, j]) / sd[j] for j in dims] for t in ts]); return float(all_cells), float((w[:, None] * per).sum(0).mean())
TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
MAP = {{"microglia": "microglia", "macrophage": "myeloid", "monocyte": "myeloid", "DC": "myeloid", "granulocyte": "myeloid", "tumor cell": "neoplastic", "oligodendrocyte": "oligodendrocyte", "lymphocyte": "lymphoid", "stromal cell": "fibroblast", "endothelial": "endothelial"}}
def norm_pi(v, floor): v = np.maximum(np.asarray(v, float) / np.sum(v), floor); return v / v.sum()
PI_X = {{p: norm_pi([TF["xenium"][p][t] for t in TYPES], 1e-4) for p in PATS}}
PI_S = dict()
for p in PATS:
    cnt = np.zeros(len(TYPES))
    for lab, k in TF["scrna_labels_seen"][p].items(): cnt[TYPES.index(MAP[lab])] += k
    PI_S[p] = norm_pi(cnt, 1e-3)
STEPS = {100 if SMOKE else 4000}; rows = []; pis = []
for p in PATS[:{1 if SMOKE else 4}]:
    d = P[p]; sm = pd.read_csv(ROOT + p + "/scrna_meta.csv"); Xs = np.load(ROOT + p + "/scrna_expr.npy"); sub_s = np.array([norm(s) for s in sm.subtype]); preds = {{k: [] for k in ["EM", "Xenium", "scRNA"]}}
    for rep in range({1 if SMOKE else 5}):
        t0 = time.time(); train_i = np.where(~d["hold"][:, rep])[0]; o = np.random.default_rng(1000 + rep).permutation(train_i); val, fit = o[:1000], o[1000:]; mu, sd = stats(d["X"][train_i])
        Z = torch.tensor(zs(d["X"], mu, sd)); Zs = torch.tensor(zs(Xs, mu, sd)); logpi = torch.tensor(np.tile(np.log(PI_X[p]), (len(d["X"]), 1)).astype(np.float32))
        net = train_g4(Z, logpi, torch.tensor(d["counts"]), torch.tensor(d["total"]), fit, val, rep, max_steps = STEPS, mmd_target = Zs, mmd_fn = mmd_features, lam = 1.0)
        la = log_affinity(net, zs(Xs, mu, sd)); pi_em, n_it, last = estimate_pi(la, PI_X[p])
        preds["EM"].append(predict_p(la, np.log(pi_em))); preds["Xenium"].append(predict_p(la, np.log(PI_X[p]))); preds["scRNA"].append(predict_p(la, np.log(PI_S[p])))
        pis.append(dict(patient = p, repeat = rep, em_iterations = n_it, **{{"em_" + t: pi_em[j] for j, t in enumerate(TYPES)}}, **{{"xenium_" + t: PI_X[p][j] for j, t in enumerate(TYPES)}}))
        print(p, rep, "EM iterations %d, estimated myeloid / neoplastic share %.3f / %.3f (Xenium %.3f / %.3f) | %.0fs" % (n_it, pi_em[TYPES.index("myeloid")], pi_em[TYPES.index("neoplastic")], PI_X[p][TYPES.index("myeloid")], PI_X[p][TYPES.index("neoplastic")], time.time() - t0), flush = True)
    ref = d["comp"]; sub_x = d["sub"]
    for name, key in [("G4, transductive pi", "EM"), ("G4, pi = Xenium frequencies", "Xenium"), ("G4, pi = scRNA frequencies", "scRNA")]:
        pr = np.mean(preds[key], 0); a_, w_ = agree(pr, ref, sub_s, sub_x); rows.append(dict(patient = p, model = name, w1_all_cells = a_, w1_within_matched_subtypes = w_))
res = pd.DataFrame(rows); res.to_csv("results_g4_scrna.csv", index = False); pd.DataFrame(pis).to_csv("results_g4_scrna_pi.csv", index = False)"""),
("code", """pd.set_option("display.width", 230); pd.set_option("display.max_columns", 20)
base = pd.read_csv("../09_transfer_lopo/results_r4c_scrna_labelshift.csv"); base["model"] = base.model.replace({"uncorrected": "R3 aligned DM, uncorrected", "R4b: scRNA frequencies": "R4b: scRNA frequencies", "R4c: Xenium frequencies (tissue prior)": "R4c: Xenium frequencies"})
allr = pd.concat([base, res]); W = allr.pivot(index = "patient", columns = "model", values = "w1_within_matched_subtypes"); A = allr.pivot(index = "patient", columns = "model", values = "w1_all_cells")
order = ["R3 aligned DM, uncorrected", "R4b: scRNA frequencies", "R4c: Xenium frequencies", "G4, pi = Xenium frequencies", "G4, pi = scRNA frequencies", "G4, transductive pi"]
W = W[[c for c in order if c in W.columns]]; A = A[[c for c in order if c in A.columns]]; W.to_csv("results_g4_scrna_table.csv")
print("within matched subtypes (sd units, lower is better):"); print(W.round(3).to_string()); print(); print("all cells:"); print(A.round(3).to_string()); print()
pi = pd.read_csv("results_g4_scrna_pi.csv").groupby("patient").mean(numeric_only = True); print("estimated pi (transductive) against the Xenium frequencies, neoplastic and myeloid share:"); print(pd.DataFrame({"em_neoplastic": pi.em_neoplastic, "xenium_neoplastic": pi.xenium_neoplastic, "em_myeloid": pi.em_myeloid, "xenium_myeloid": pi.xenium_myeloid}).round(3).to_string())"""),
]
build("g4_scrna.ipynb", cells)
