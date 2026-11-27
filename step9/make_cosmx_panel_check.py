"""Writes results_cosmx_panel_check.csv: for each public CosMx GBM deposit, the number of genes (negative probes removed), the overlap with the 347 shared Xenium genes, and the E2 marker genes that are on CosMx but outside the Xenium panel.
Inputs: cosmx_panel_genes_*.txt (unique `target` names streamed from the first 5 MB of each deposit's Sample_A/molecules.csv by range request, see DATASET_CANDIDATES.md) and notebook_data/patients/SNU18/genes.txt."""
import pandas as pd
ours = set(open("../notebook_data/patients/SNU18/genes.txt").read().split("\n"))
E2 = ["VEGFA", "SLC2A1", "HILPDA", "BNIP3", "NDRG1", "CA9", "LYVE1", "CD163", "MRC1", "F13A1", "P2RY12", "CX3CR1", "TMEM119"]
rows = []
for name, f in [("Harwood 2024 (Zenodo 10521687)", "cosmx_panel_genes_harwood.txt"), ("Acta Neuropathol Commun 2025 (Zenodo 16957940)", "cosmx_panel_genes_acta.txt")]:
    t = set(open(f).read().split("\n")); g = {x for x in t if not x.lower().startswith("negprb")}
    out = sorted(m for m in E2 if m in g and m not in ours)
    rows.append(dict(deposit=name, targets=len(t), genes=len(g), in_347=len(g & ours), outside_347=len(g - ours), e2_markers_on_cosmx_outside_panel=len(out), e2_markers_outside_list=";".join(out), e2_markers_on_both=";".join(sorted(m for m in E2 if m in g and m in ours))))
pd.DataFrame(rows).to_csv("results_cosmx_panel_check.csv", index=False); print(pd.DataFrame(rows).T.to_string())
