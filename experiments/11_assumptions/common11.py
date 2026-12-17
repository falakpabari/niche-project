# setup cell shared by the step11 notebooks (run from experiments/11_assumptions/)
import sys, json, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
sys.path.insert(0, "../external"); import ext_lib as E
ROOT = "../../notebook_data/patients/"; PATS = ["SNU18", "SNU21", "SNU25", "SNU33"]
def load(p):
    m = pd.read_csv(ROOT + p + "/xenium_meta.csv"); c = json.load(open(ROOT + p + "/ceiling.json"))["composition"]["block"]
    C = np.load(ROOT + p + "/xenium_neighbor_counts.npy").astype(np.float32)
    return dict(X = np.load(ROOT + p + "/xenium_expr.npy"), C = C, N = C.sum(1), sub = m.subtype.astype(str).str.strip().str.lower().values,
                hold = np.stack([m["block_holdout_rep%d" % r].values == 1 for r in range(5)], 1), ceil = c)
def fit_within(U, X, rep):
    "DM head within patient, one block repeat; same fold, validation draw and early stopping for every input set"
    te = np.where(U["hold"][:, rep])[0]; tr = np.where(~U["hold"][:, rep])[0]; o = np.random.default_rng(1000 + rep).permutation(tr); nv = E.n_val(len(tr))
    mu, sd = E.stats(X[tr]); Z = torch.tensor(E.zs(X, mu, sd)); net = E.train_dm(Z, torch.tensor(U["C"]), torch.tensor(U["N"]), o[nv:], o[:nv], rep)
    pred = E.predict_dm(net, E.zs(X[te], mu, sd)); Y = U["C"][te] / U["N"][te][:, None]; return te, pred, E.r2(Y, pred), E.spearman_mean(pred, Y)
