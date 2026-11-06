"""Item 4 follow-up: agreement of effects across the two control definitions after removing the gene-level profile shared by all labels (center each gene across labels), so that only
label-specific differences are compared. Observed effects: all SNU21 cells, same perturbed groups for both definitions. Predicted effects: SHERLOCK variants, fold 0."""
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import pearsonr
HERE = Path(__file__).resolve().parent.parent; OUT = HERE / "results/interim"
def flat(a, b): return float(pearsonr(a.values.ravel(), b.values.ravel())[0])
def centered(M): return M - M.mean(0, keepdims=True) if False else M.sub(M.mean(0), axis=1)
def lcpm(M): return np.log2(1e4 * M / np.maximum(M.sum(1, keepdims=True), 1e-9) + 1)
B = ad.read_h5ad(HERE / "work/spatial_input_myeloid.h5ad"); B = B[B.obs["section"] == "SNU21"].copy(); Yb = lcpm(B.X.toarray().astype(float))
lab = B.obs["pair_label"].astype(str).values; sup = B.obs["label_supported"].values.astype(bool); c1 = B.obs["ctrl_lowfrac"].values.astype(bool); c2 = B.obs["ctrl_avgcomp"].values.astype(bool); pert = sup & ~c1 & ~c2
labels = [l for l, n in pd.Series(lab[pert]).value_counts().items() if n >= 100]
e1 = pd.DataFrame({l: Yb[pert & (lab == l)].mean(0) - Yb[c1].mean(0) for l in labels}).T; e2 = pd.DataFrame({l: Yb[pert & (lab == l)].mean(0) - Yb[c2].mean(0) for l in labels}).T
rows = [dict(quantity="observed effects (all SNU21 cells)", n_labels=len(labels), flat_r=flat(e1, e2), centered_r=flat(centered(e1), centered(e2)),
             per_label_centered_r_median=float(np.median([pearsonr(centered(e1).loc[l], centered(e2).loc[l])[0] for l in labels])))]
for v in ("retune", "retune_dose", "v1_placebo", "retune_dose_placebo"):
    a, b = HERE / f"results/sherlock_variants/{v}_lowfrac_rep0/predicted_effects_test.csv", HERE / f"results/sherlock_variants/{v}_avgcomp_rep0/predicted_effects_test.csv"
    pa, pb = pd.read_csv(a, index_col=0), pd.read_csv(b, index_col=0); idx = [l for l in pa.index if l in pb.index]
    rows.append(dict(quantity=f"SHERLOCK predicted effects, {v} (fold 0)", n_labels=len(idx), flat_r=flat(pa.loc[idx], pb.loc[idx]), centered_r=flat(centered(pa.loc[idx]), centered(pb.loc[idx])), per_label_centered_r_median=float("nan")))
d = pd.DataFrame(rows); d.to_csv(OUT / "control_agreement_centered.csv", index=False); pd.set_option("display.width", 220); print(d.round(3).to_string(index=False))
