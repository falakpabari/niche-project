from nbtools import build
cells = [
("md", """# STEP 9 C1b: are the 11 composition types defined identically across the four patients?

The composition types are the `major` label of the authors' per-cell annotation table (`xenium_4samples_meta.data.csv`, Zenodo record 21929980, fetched from the public record; one table for all samples, columns `sample`, `celltype`, `major`, `combine` = `major:celltype`). Patients map to table samples as in `config.yaml`: SNU18 = S6, SNU21 = EGFR-4, SNU25 = S1, S2, S5, S34 (the analysis uses S34), SNU33 = s1-3. Checks: (1) the set of `major` labels per sample; (2) for each `celltype` string, the set of `major` labels it maps to, within and across samples (a definition that differs between patients would show as one `celltype` going to different `major`); (3) the `celltype` (subtype) names present per `major` and sample, and the share of cells per sample whose `combine` equals `major:celltype`; (4) cells with an empty label per sample; (5) the table-level definition of the neighbor-composition types is one common `major` vocabulary, so the check is on this vocabulary and on subtype membership."""),
("code", """import pandas as pd, numpy as np
d = pd.read_csv("data/source_data/source_data_files/xenium_4samples_meta.data.csv", low_memory=False, usecols=["sample", "celltype", "major", "combine"], keep_default_na=False)
SAMPLE = {"SNU18": ["S6"], "SNU21": ["EGFR-4"], "SNU25": ["S1", "S2", "S5", "S34"], "SNU33": ["s1-3"]}
inv = {s: p for p, ss in SAMPLE.items() for s in ss}; d["patient"] = d["sample"].map(inv); print("samples not mapped to a patient:", sorted(d[d.patient.isna()]["sample"].unique()))
d = d[d.patient.notna()]; print("cells per patient:", d.patient.value_counts().to_dict())
ref = ["OPC", "astrocyte", "endothelial", "fibroblast", "lymphoid", "microglia", "myeloid", "neoplastic", "neurons", "oligodendrocyte", "pericytes"]
mj = d[d.major != ""].groupby(["patient", "major"]).size().unstack(0).fillna(0).astype(int); print("\\n(1) cells per major label and patient:"); print(mj.to_string())
print("\\n    labels outside the 11 used types:", sorted(set(d.major) - set(ref) - {""}), "| used types absent in a patient:", {p: [t for t in ref if t not in mj.index or mj.loc[t, p] == 0] for p in SAMPLE})
print("\\n(4) cells with an empty major label (share of the patient's table rows):"); print((d.groupby("patient").apply(lambda g: (g.major == "").mean(), include_groups=False)).round(4).to_string())"""),
("code", """# (2) each celltype string and the major label(s) it maps to
x = d[d.celltype != ""]; m = x.groupby("celltype").major.agg(lambda s: sorted(set(s))); multi = m[m.map(len) > 1]
print("celltype strings:", len(m), "| mapped to more than one major (any sample):", len(multi)); print(multi.to_string() if len(multi) else "none")
xs = x.groupby(["patient", "celltype"]).major.agg(lambda s: sorted(set(s))); print("within a patient, celltype strings with more than one major:", int((xs.map(len) > 1).sum()))
cb = d[(d.celltype != "") & (d.major != "")]; ok = (cb["combine"] == cb.major + ":" + cb.celltype); print("`combine` equals major:celltype for %.4f of the cells with both labels; by patient:" % ok.mean(), ok.groupby(cb.patient).mean().round(4).to_dict())
print("\\ncells with a celltype but an empty major, and the reverse, by patient:"); print(pd.DataFrame({"celltype_no_major": d[(d.celltype != "") & (d.major == "")].groupby("patient").size(), "major_no_celltype": d[(d.celltype == "") & (d.major != "")].groupby("patient").size()}).fillna(0).astype(int).to_string())"""),
("code", """# (3) subtype (celltype) names per major and patient: which exist in some patients and not in others
tab = x.groupby(["major", "celltype", "patient"]).size().unstack("patient").fillna(0).astype(int); tab["n_patients"] = (tab[list(SAMPLE)] > 0).sum(1)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print("celltype strings present in fewer than four patients (major, celltype, cells per patient):"); print(tab[tab.n_patients < 4].to_string())
print("\\nthe myeloid and microglia subtypes (the ones the DM is applied to) by patient:"); print(tab.loc[[i for i in tab.index if i[0] in ("myeloid", "microglia")]].to_string())
print("\\nnumber of distinct celltype strings per major and patient:"); print(x.groupby(["major", "patient"]).celltype.nunique().unstack().fillna(0).astype(int).to_string())
print("\\npericyte / fibroblast / endothelial celltype strings per patient (the types with the largest SNU18 anomaly in C1):"); print(tab.loc[[i for i in tab.index if i[0] in ("pericytes", "fibroblast", "endothelial")]].to_string())"""),
("code", """# saved summary used in docs/notes/09_transfer_lopo.md
rows = []
for p in SAMPLE:
    g = d[d.patient == p]; pe = g[g.major == "pericytes"]; ep = g[g.celltype == "gbmEndoPeri"]
    rows.append(dict(patient=p, table_rows=len(g), empty_major_share=(g.major == "").mean(), pericyte_cells=len(pe), pericyte_subtype_Pericyte_share=(pe.celltype == "Pericyte").mean(), pericyte_subtype_gbmPeri_share=(pe.celltype == "gbmPeri").mean(),
                     gbmEndoPeri_cells=len(ep), gbmEndoPeri_endothelial_share=(ep.major == "endothelial").mean(), myeloid_cells=int((g.major == "myeloid").sum()), DC_share_of_myeloid=(g[g.major == "myeloid"].celltype == "DC").mean()))
S = pd.DataFrame(rows); S.to_csv("results_c1b_label_summary.csv", index=False); print(S.round(3).to_string(index=False))"""),
]
build("step9_c1b_label_definitions.ipynb", cells)
