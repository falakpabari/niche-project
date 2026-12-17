from nbtools import build
lib = open("lopo_lib.py").read().replace("D_IN = 347", "D_IN = 369")
cells = [
("md", """# STEP 10, G0: multi-resolution oracle test

**Question.** Is the cross-patient loss (R1: LOPO 17%, 63%, 30%, 54% of each patient's own ceiling) a missing-context problem, or something else? **Test.** The DM head of R1, unchanged in architecture and training (three patients train, the fourth is scored on its held-out blocks, five repeats, same cells, seeds and folds, pooled-training scaling of the inputs, fraction of the patient's own block ceiling from `ceiling.json`), with two extra input groups next to the 347 genes:

* the **true regional composition**: the fractions of the 11 labeled types among all cells within 100 um of the cell, the cell itself excluded (from the all-cell graph; `src/44_export_step10.py`, run on the VM);
* the **patient's type frequencies**: the share of each of the 11 types among the labeled cells of the patient's section (`results/type_frequencies_raw.json`).

Both are **oracle inputs**: they are computed from the labels of the unseen patient's own tissue, and the 100 um region contains the cell's Delaunay-50 neighbors (edges of up to 50 um) that make up the target, so this is an upper bound on what tissue context can give and not a deployable model. Two ablations show which input matters: regional composition only, and type frequencies only. Within-patient runs use the same inputs (the type frequencies are constant within a patient, so they carry no within-patient information)."""),
("code", lib),
("code", """import json
D10 = lambda p: ROOT + p + "/step10/"; TF = json.load(open("../../results/type_frequencies_raw.json")); TYPES = TF["types"]
for p in PATS:
    reg = np.load(D10(p) + "regional100_counts.npy").astype(np.float32); tot = reg.sum(1, keepdims=True)
    P[p]["reg"] = np.where(tot > 0, reg / np.maximum(tot, 1), 0).astype(np.float32); P[p]["reg_n"] = tot[:, 0]
    fr = np.array([TF["xenium"][p][t] for t in TYPES], float); P[p]["freq"] = (fr / fr.sum()).astype(np.float32)
    print(p, "regional-100 labeled cells per myeloid cell: mean %.1f; cells with none: %d | type frequencies (neoplastic, myeloid): %.3f, %.3f" % (reg.sum(1).mean(), int((tot[:, 0] == 0).sum()), P[p]["freq"][TYPES.index("neoplastic")], P[p]["freq"][TYPES.index("myeloid")]))
def features(p, use_reg, use_freq):
    cols = [P[p]["X"]]
    if use_reg: cols.append(P[p]["reg"])
    if use_freq: cols.append(np.tile(P[p]["freq"], (len(P[p]["X"]), 1)))
    return np.hstack(cols).astype(np.float32)
VARIANTS = [("regional + frequencies (the G0 test)", True, True), ("regional composition only", True, False), ("type frequencies only", False, True)]
rows = []
for vname, ur, uf in VARIANTS:
    D_IN = 347 + 11 * ur + 11 * uf
    Fe = {p: features(p, ur, uf) for p in PATS}
    for unseen in PATS:
        others = [q for q in PATS if q != unseen]; Fo = np.vstack([Fe[q] for q in others]); Cnt = np.vstack([P[q]["counts"] for q in others]); No = np.concatenate([P[q]["total"] for q in others]); U = P[unseen]
        for rep in range(5):
            t0 = time.time(); test = np.where(U["hold"][:, rep])[0]; train_u = np.where(~U["hold"][:, rep])[0]; y = U["comp"][test]
            rng = np.random.default_rng(1000 * rep + 7); order = rng.permutation(len(Fo)); val, fit = order[:1000], order[1000:]
            mu, sd = stats(Fo[fit]); net = train_dm(torch.tensor(zs(Fo, mu, sd)), torch.tensor(Cnt), torch.tensor(No), fit, val, rep); vu = val_unconf(net, zs(Fo[val], mu, sd)); r_l = evaluate(net, zs(Fe[unseen][test], mu, sd), y, U["ceil"], vu)
            o = np.random.default_rng(1000 + rep).permutation(train_u); wval, wfit = o[:1000], o[1000:]; mu_w, sd_w = stats(Fe[unseen][train_u]); Zw = torch.tensor(zs(Fe[unseen], mu_w, sd_w))
            netw = train_dm(Zw, torch.tensor(U["counts"]), torch.tensor(U["total"]), wfit, wval, rep); r_w = evaluate(netw, zs(Fe[unseen][test], mu_w, sd_w), y, U["ceil"], val_unconf(netw, zs(Fe[unseen][wval], mu_w, sd_w)))
            rows.append(dict(variant=vname, unseen=unseen, repeat=rep, within=r_w["fraction"], lopo=r_l["fraction"], sp_within=r_w["spearman"], sp_lopo=r_l["spearman"], false_alarm_lopo=r_l["false_alarm"]))
            print(vname[:22], unseen, rep, "within %.3f | LOPO %.3f | %.0fs" % (r_w["fraction"], r_l["fraction"], time.time() - t0), flush=True)
res = pd.DataFrame(rows); res.to_csv("results_g0.csv", index=False)"""),
("code", """pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
r1 = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv"); b = r1.groupby(["unseen", "model"])[["fraction", "spearman"]].mean()
base = pd.DataFrame({"R1 within": b.xs("DM, within patient", level=1).fraction, "R1 LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).fraction, "R1 Spearman LOPO": b.xs("DM, leave-one-patient-out (pooled scaling)", level=1).spearman})
g = res.groupby(["variant", "unseen"])[["within", "lopo", "sp_lopo"]].mean(); sdv = res.groupby(["variant", "unseen"]).lopo.std().rename("lopo_sd")
T = g.join(sdv); T.to_csv("results_g0_table.csv"); print(base.round(3).to_string()); print()
for v, _, _ in VARIANTS:
    t = T.xs(v, level=0).join(base); t["R1 gap (within - LOPO)"] = t["R1 within"] - t["R1 LOPO"]; t["gap closed (points)"] = t.lopo - t["R1 LOPO"]; t["share of the R1 gap closed"] = t["gap closed (points)"] / t["R1 gap (within - LOPO)"]
    print(v); print(t.round(3).to_string()); print()"""),
]
build("g0_oracle_context.ipynb", cells)
