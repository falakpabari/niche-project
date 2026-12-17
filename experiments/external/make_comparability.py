import sys; sys.path.insert(0, "../10_context")
from nbtools import build
cells = [
("md", """# External datasets: comparability diagnosis

**Rule fixed before running.** Within-slide numbers on the external datasets rest on far fewer training cells than the GBM within-patient runs (GBM: 7,000 to 14,000 held-in myeloid cells per patient per fold; brain: about 1,100 microglia per section). To test whether that explains the gap, the within-sample runs are repeated as **within-patient pooled** (all slides of a patient, or both sections of an animal, trained together; each slide keeps its own block holdout and its own ceiling, the model is trained on the union of the slides' non-held tiles and scored on each slide's held tiles; DM head, kNN, ridge, subtype-mean floor; five repeats). Patients with one slide are identical to the within-slide run. **A rise counts as substantial if the pooled DM head gains at least 15 points of fraction of the ceiling over the within-slide DM head for the multi-slide patients.** If it does not, the second focal class and the authors' full label set as the composition target are tested next (steps c and d).

Also reported: per slide the mean Delaunay degree, ceiling, focal cell count and the collapsed label mapping, for GBM, NSCLC and brain; and the between-sample divergence of the ring compositions, to place the three datasets on one axis against their leave-one-patient-out loss."""),
("code", """import sys; sys.path.insert(0, ".."); import os, json, numpy as np, pandas as pd, scipy.sparse as sp, scipy.spatial.distance as ssd
from sections import load_brain, load_nsclc
from ext_lib import *
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
B = load_brain(); N_ = load_nsclc(); DS = {"brain": B, "nsclc": N_}
# ---------------- 1. per slide diagnostics
rows = []
for ds, d in DS.items():
    for s in d["names"]:
        S = d["S"][s]; rows.append(dict(dataset = ds, slide = s, group = S["group"], cells = S["n_cells"], focal_cells = S["n_focal"], focal_with_labelled_neighbors = int((S["N"] >= 1).sum()), mean_delaunay_degree = S["mean_degree"], edge_cap_um = S["cap_um"], mean_labelled_neighbors_of_focal = S["mean_labelled_neighbors"], ceiling_mean = float(np.mean(S["ceil"])), n_types = d["K"]))
P_ = "../../notebook_data/patients/"; TF = json.load(open("../../results/type_frequencies_raw.json"))
for p in ["SNU18", "SNU21", "SNU25", "SNU33"]:
    E = np.load(P_ + p + "/step10/all_edges.npy"); obs = pd.read_csv(P_ + p + "/step10/all_obs.csv"); m = pd.read_csv(P_ + p + "/xenium_meta.csv"); cnt = np.load(P_ + p + "/xenium_neighbor_counts.npy"); ce = json.load(open(P_ + p + "/ceiling.json"))["composition"]["block"]["mean"]
    rows.append(dict(dataset = "GBM", slide = p, group = p, cells = len(obs), focal_cells = len(m), focal_with_labelled_neighbors = int((cnt.sum(1) >= 1).sum()), mean_delaunay_degree = 2 * len(E) / len(obs), edge_cap_um = 50, mean_labelled_neighbors_of_focal = float(cnt.sum(1).mean()), ceiling_mean = ce, n_types = len(TF["types"])))
diag = pd.DataFrame(rows); diag.to_csv("comparability_per_slide.csv", index = False); print(diag.round(3).to_string(index = False)); print()
print("collapsed label mappings:"); print("GBM (11 types, authors' labels as collapsed in STEP1/2):", TF["types"]); print("NSCLC (9 types; focal = macrophage, monocyte, mDC, pDC -> myeloid):"); print(pd.read_csv("nsclc/nsclc_label_mapping.csv").groupby("coarse").cell_type.apply(lambda s: ", ".join(s)).to_string()); print("brain (10 types; focal = microglia):"); print(pd.read_csv("brain/brain_label_mapping.csv").groupby("coarse").apply(lambda g: "%d class/subclass combinations, e.g. %s" % (len(g), "; ".join((g["class"] + " / " + g.subclass).head(2)))).to_string())"""),
("code", """# ---------------- 2. pooled within-patient
def pooled(groups, rep_list = range(5)):
    rows = []
    for g, secs in groups.items():
        if len(secs) < 2: continue
        for rep in rep_list:
            t0 = time.time(); tr = [np.where(~s["hold"][:, rep] & (s["N"] >= 1))[0] for s in secs]; te = [np.where(s["hold"][:, rep] & (s["N"] >= 1))[0] for s in secs]
            Xtr = np.vstack([s["X"][i] for s, i in zip(secs, tr)]); Ctr = np.vstack([s["C"][i] for s, i in zip(secs, tr)]); Ntr = np.concatenate([s["N"][i] for s, i in zip(secs, tr)]); Ytr = np.vstack([s["Y"][i] for s, i in zip(secs, tr)]); Str = np.concatenate([s["sub"][i] for s, i in zip(secs, tr)])
            perm = np.random.default_rng(1000 + rep).permutation(len(Xtr)); nv = n_val(len(Xtr)); val, fit = perm[:nv], perm[nv:]; mu, sd = stats(Xtr); net = train_dm(torch.tensor(zs(Xtr, mu, sd)), torch.tensor(Ctr), torch.tensor(Ntr), fit, val, rep)
            for s, i in zip(secs, te):
                preds = {"DM head": predict_dm(net, zs(s["X"][i], mu, sd)), "kNN regression": knn_predict(Xtr, Ytr, s["X"][i], seed = rep), "subtype-mean floor": floor_predict(Str, Ytr, s["sub"][i])}; preds["ridge"], _ = ridge_predict(Xtr[perm], Ytr[perm], s["X"][i], np.arange(len(Xtr))[nv:], np.arange(len(Xtr))[:nv])
                for m, p in preds.items(): rows.append(dict(setting = "within patient pooled", model = m, sample = s["name"], group = g, repeat = rep, n_train = len(Xtr), **score(p, s["Y"][i], s["ceil"][rep])))
            print("pooled", g, rep, {r["sample"][-6:]: round(r["fraction"], 3) for r in rows[-4 * len(secs):] if r["model"] == "DM head"}, "n_train", len(Xtr), "%.0fs" % (time.time() - t0), flush = True)
    return rows
pooled_rows = {ds: pd.DataFrame(pooled(d["groups"])) for ds, d in DS.items()}
for ds, df in pooled_rows.items(): df.to_csv("results_%s_pooled_within.csv" % ds, index = False)"""),
("code", """# ---------------- 3. pooled within patient vs LOPO vs LOPO + oracle, per patient (animal)
GB = pd.read_csv("../09_transfer_lopo/results_r1_lopo.csv").groupby(["unseen", "model"]).fraction.mean().unstack(0); G0B = pd.read_csv("../10_context/results_g0d_table.csv").set_index("unseen")
tabs = []
for ds in DS:
    a = pd.read_csv("%s/results_%s_all.csv" % (ds, ds)); grp = {s: DS[ds]["S"][s]["group"] for s in DS[ds]["names"]}; a["group"] = a["sample"].map(grp); pw = pooled_rows[ds]
    base = a[(a.setting == "within sample") & (a.model == "DM head")].groupby("group").fraction.mean().rename("within slide DM (mean of slides)")
    t = pd.concat([base] + [pw[pw.model == m].groupby("group").fraction.mean().rename("pooled within patient, " + m) for m in ("DM head", "kNN regression", "ridge", "subtype-mean floor")] +
                  [a[(a.setting == "within sample") & (a.model == m)].groupby("group").fraction.mean().rename("within slide, " + m) for m in ("kNN regression", "ridge", "subtype-mean floor")] +
                  [a[a.setting == "LOSO DM"].groupby("group").fraction.mean().rename("LOPO DM"), a[a.setting == "LOSO DM + oracle context"].groupby("group").fraction.mean().rename("LOPO DM + oracle context")], axis = 1)
    for c in [c for c in t.columns if c.startswith("pooled")]: t[c] = t[c].fillna(t["within slide, " + c.split(", ")[1]] if "within slide, " + c.split(", ")[1] in t.columns else t["within slide DM (mean of slides)"])     # single-slide patients: pooled = within slide
    t.insert(0, "n_slides", pd.Series({g: sum(1 for s in grp.values() if s == g) for g in t.index})); t.insert(0, "dataset", ds); tabs.append(t); t.to_csv("results_%s_pooled_table.csv" % ds)
    print("=====", ds); print(t.round(3).to_string()); print()
    multi = t[t.n_slides > 1]; gain = (multi["pooled within patient, DM head"] - multi["within slide DM (mean of slides)"]); print("pooled minus within-slide DM for the multi-slide groups (points):", (100 * gain).round(1).to_dict(), "| mean %.1f points | rule: substantial if >= 15" % (100 * gain.mean()), flush = True)
g = pd.DataFrame({"within patient DM": [json.load(open(P_ + p + "/ceiling.json")) and np.nan for p in ["SNU18", "SNU21", "SNU25", "SNU33"]]}, index = ["SNU18", "SNU21", "SNU25", "SNU33"])
gbm = pd.DataFrame({"within slide DM (mean of slides)": GB.loc["DM, within patient"], "LOPO DM": GB.loc["DM, leave-one-patient-out (pooled scaling)"], "LOPO DM + oracle context": G0B["G0d 100% labelled"]}); gbm.insert(0, "dataset", "GBM"); gbm.insert(1, "n_slides", 1); gbm.to_csv("results_gbm_per_patient.csv"); print("===== GBM (one section per patient; oracle context = G0d with all labels, same ring definition)"); print(gbm.round(3).to_string())"""),
("code", """# ---------------- 4. ring-distribution divergence between samples
def js(p, q):
    p = np.asarray(p, float) + 1e-9; q = np.asarray(q, float) + 1e-9; p /= p.sum(); q /= q.sum(); return float(ssd.jensenshannon(p, q, base = 2) ** 2)           # Jensen-Shannon divergence in bits
vecs = {}                                                                                                            # per sample: mean annulus (50-100 um) and ring (100-200 um) composition over focal cells with a non-empty ring
for ds, d in DS.items():
    K = d["K"]
    for s in d["names"]:
        c = d["S"][s]["ctx"]; ann, rg = c[:, :K], c[:, K:]; vecs[(ds, s)] = (ann[ann.sum(1) > 0].mean(0), rg[rg.sum(1) > 0].mean(0), d["S"][s]["group"])
for p in ["SNU18", "SNU21", "SNU25", "SNU33"]:
    mem = np.load("../10_context/g0d_cache/members_%s.npz" % p); Ma = sp.csr_matrix((np.ones(len(mem["ai"])), mem["ai"], mem["ap"]), shape = tuple(mem["shape"])); Mr = sp.csr_matrix((np.ones(len(mem["ri"])), mem["ri"], mem["rp"]), shape = tuple(mem["shape"])); code = mem["code"]; lab = code >= 0
    O = sp.csr_matrix((np.ones(lab.sum()), (np.where(lab)[0], code[lab])), shape = (len(code), len(TF["types"]))); out = []
    for M in (Ma, Mr): c = np.asarray((M @ O).todense()); sm = c.sum(1); out.append((c[sm > 0] / sm[sm > 0, None]).mean(0))
    vecs[("GBM", p)] = (out[0], out[1], p)
rows = []
for ds in ("GBM", "NSCLC".lower(), "brain"):
    keys = [k for k in vecs if k[0] == ds]; pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = vecs[keys[i]], vecs[keys[j]]; v = 0.5 * (js(a[0], b[0]) + js(a[1], b[1])); pairs.append(dict(dataset = ds, a = keys[i][1], b = keys[j][1], same_group = a[2] == b[2], js_bits = v))
    rows += pairs
JS = pd.DataFrame(rows); JS.to_csv("ring_js_pairs.csv", index = False)
per = []
for ds in ("GBM", "nsclc", "brain"):
    t = [x for x in tabs if x.dataset.iloc[0] == ds][0] if ds != "GBM" else gbm; J = JS[(JS.dataset == ds)]
    for grp_ in t.index:
        to_other = J[((J.a.map(lambda s: vecs[(ds, s)][2]) == grp_) ^ (J.b.map(lambda s: vecs[(ds, s)][2]) == grp_)) & ~J.same_group]
        per.append(dict(dataset = ds, held_out = grp_, mean_js_to_training_samples = to_other.js_bits.mean(), within_slide_DM = t.loc[grp_, "within slide DM (mean of slides)"], LOPO_DM = t.loc[grp_, "LOPO DM"], LOPO_loss = t.loc[grp_, "within slide DM (mean of slides)"] - t.loc[grp_, "LOPO DM"], LOPO_oracle = t.loc[grp_, "LOPO DM + oracle context"]))
PER = pd.DataFrame(per); PER.to_csv("ring_js_vs_lopo_loss.csv", index = False); print(PER.round(3).to_string(index = False)); print()
DSUM = JS[~JS.same_group].groupby("dataset").js_bits.mean().rename("mean JS between samples of different patients (bits)").to_frame().join(PER.groupby("dataset")[["within_slide_DM", "LOPO_DM", "LOPO_loss"]].mean()); DSUM.to_csv("ring_js_dataset_summary.csv"); print(DSUM.round(3).to_string())"""),
("code", """import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PER = pd.read_csv("ring_js_vs_lopo_loss.csv"); DSUM = pd.read_csv("ring_js_dataset_summary.csv", index_col = 0)
fig, axes = plt.subplots(1, 2, figsize = (11, 4.4)); col = {"GBM": "#08519c", "nsclc": "#b5651d", "brain": "#2a9d5c"}
for ds in ("GBM", "nsclc", "brain"):
    q = PER[PER.dataset == ds]; axes[0].scatter(q.mean_js_to_training_samples, q.LOPO_loss, s = 55, color = col[ds], label = ds)
    for r in q.itertuples(): axes[0].annotate(r.held_out.replace("animal ", "a"), (r.mean_js_to_training_samples, r.LOPO_loss), fontsize = 7, xytext = (3, 3), textcoords = "offset points")
axes[0].set_xlabel("mean JS of ring composition,\\nheld-out vs training samples (bits)"); axes[0].set_ylabel("LOPO loss\\n(within-slide DM minus LOPO DM)"); axes[0].legend(frameon = False); axes[0].spines[["top", "right"]].set_visible(False)
for ds in ("GBM", "nsclc", "brain"):
    r = DSUM.loc[ds]; axes[1].scatter(r.iloc[0], r.LOPO_loss, s = 140, color = col[ds]); axes[1].annotate(ds, (r.iloc[0], r.LOPO_loss), xytext = (5, 5), textcoords = "offset points")
axes[1].set_xlabel("mean JS between samples of\\ndifferent patients (bits)"); axes[1].set_ylabel("mean LOPO loss"); axes[1].spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig("ring_js_vs_lopo_loss.png", dpi = 160); plt.show()"""),
]
build("comparability_pooled_js.ipynb", cells)
