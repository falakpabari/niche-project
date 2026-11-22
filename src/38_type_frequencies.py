"""Cell-type frequencies per patient for the label-shift correction (STEP9 R4), from cell labels only (no neighbor information).
Xenium: share of each of the 11 composition types among the labeled cells of the patient's section (the authors' 'major' label; unlabeled cells excluded).
scRNA: share of each type among all scRNA cells of the patient (all cell types, from the UCSC Major.celltype labels mapped to the 11 types). Writes results/type_frequencies.json."""
import sys, os, json, pandas as pd, scanpy as sc
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from mlplib import *
cfg = load_config(); ctx = setup(cfg); R = cfg["paths"]["root"]; types = [t for t in ctx["types"] if t != "unlabeled"]
SEC = {"SNU18": "S6", "SNU21": "SNU21", "SNU25": "S34", "SNU33": "SNU33"}; out = {"types": types, "xenium": {}, "scrna": {}, "scrna_labels_seen": {}}
for p, sec in SEC.items():
    ad = sc.read_h5ad(P(cfg, "intermediate", "h5ad", f"{sec}_{ctx['HD']}.h5ad")); maj = ad.obs["major"].astype(str); cnt = maj.value_counts()
    out["xenium"][p] = {t: float(cnt.get(t, 0)) for t in types}; out["xenium"][p + "_n_labeled"] = float(sum(cnt.get(t, 0) for t in types)); print(p, "Xenium labeled", int(out["xenium"][p + "_n_labeled"]), dict(cnt.head(14)))
meta = pd.read_csv(os.path.join(R, "data", "ucsc_scrna", "meta.tsv"), sep="\t", low_memory=False, index_col=0)
print("Major.celltype values:", meta["Major.celltype"].value_counts().to_dict())
ID = {"SNU18": ["SNU18"], "SNU21": ["SNU21", "SNU21accutase"], "SNU25": ["SNU25"], "SNU33": ["SNU33"]}
for p, ids in ID.items():
    m = meta[meta.ID1.isin(ids)]; out["scrna_labels_seen"][p] = m["Major.celltype"].value_counts().to_dict()
json.dump(out, open(P(cfg, "results", "type_frequencies_raw.json"), "w"), indent=1); print("done")
