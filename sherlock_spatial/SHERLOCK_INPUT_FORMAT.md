# SHERLOCK input format (azizilab-sherlock 0.1.0)

Written from the package source (`slk.pp.slk_prepare_data`, `slk.pp.treat_effect`, `slk.tl.run`, `eval`, `predict_counterfactual_effects`) and from running the Norman et al. combinatorial tutorial end to end (`week1/02_norman_example.py`, log in `work/`, tables in `results/norman_example/`).

## What the model needs in the AnnData
| item | what it is | Norman example | our spatial input |
|---|---|---|---|
| `.X` | raw (integer) counts, cells x genes, sparse is fine | 111,255 x 19,018 (3,270 genes after the mean > 0.5 UMI filter) | 163,469 myeloid cells x 348 panel genes |
| `obs[pert_key]` | one label per cell. Control cells carry the control label; a single perturbation is one name; a combination is written `A+B` | `pert`: `NTC`, `AHR`, `AHR+FEV`, ... (105 singles, 131 pairs) | `pert_lowfrac` / `pert_avgcomp`: `NTC` for control cells, `neoplastic+oligodendrocyte`, `fibroblast`, ... (neighbor cell types) |
| `slk.pp.slk_prepare_data(adata, pert_key, ntc_label)` | copies the label column to `obs['pert']` (config key `pert_key`), relabels controls as `NTC` (config `ntc_label`), and adds `obs['treatment']` = the untreated label unless `treatment_key` is given (conditions). It raises if `pert` or `treatment` already exist, unless `force=True` | done by the loader | called on the SNU21 subset (`week1/04_sherlock_snu21.py`) |
| `slk.pp.treat_effect(adata, label_col, control_label, method="perturbseq", key="treat_effect")` | stores `adata.uns["treat_effect"]`, an AnnData with obs = perturbation labels, var = genes, X = mean over cells of log2(CP10K + 1) in that label minus the same in control cells. Training uses it for validation (the "ATE" in the progress bar) | 236 x 3,270 | computed on the training cells only |

Everything else (`z`, `x_pred`, results) is written by SHERLOCK, not supplied. After `slk.tl.eval(model, adata)`: `obsm["z"]` (n x latent_dim), `layers["x_pred"]` (expected counts at each cell's observed library size), `uns["results"]` (latent correlations and model-specific extras).

## Training call (combinatorial mode)
`slk.tl.run(adata, model="vae", combinatorial=True, synergy=True, latent_dim=16, rank=..., l0_lambda=0.1, n_epochs_l0_warmup=..., num_epochs=..., validate_every=..., patience=..., seed=0, device=...)` returns `{"model", "param_store"}`. Defaults: batch size 4096, lr 2e-3, 200 epochs, patience 20 validations. `combinatorial=True` splits each `A+B` label into its two parents; `synergy=True` adds the pairwise interaction term. `rank` is the rank of the covariance over parent perturbations, so it has to be smaller than the number of parents (we use 6 for 7 parents).

## Things that are easy to get wrong
- The perturbation index is built alphabetically from the labels present in the AnnData. `eval` and `predict_counterfactual_effects` must therefore see the same label set as training. For a held-out evaluation, drop cells but keep every label (we drop only held-out control cells when predicting counterfactuals).
- `predict_counterfactual_effects` takes its control backgrounds from the NTC cells of the AnnData it is given.
- The observed effect is the mean of per-cell log2(CP10K + 1), while the predicted effect is the log-normalized difference of expected profiles, so the two are not identical quantities (the same convention is used in the Norman tutorial).
- Raw counts must be in `.X`. The tutorial's Norman loader also keeps a `counts` layer, which is not required.

## Norman combinatorial example, as run here (reduced budget)
CPU VM, torch threads 32 (SHERLOCK resets the thread count), data cached on the data disk (1.6 GB). **60 epochs instead of the tutorial's 500** (about 40 s per epoch, 41 minutes of training; 500 epochs would be about 9 hours on this CPU VM), validation every 10 epochs, L0 warmup 30 epochs. 22 of 88 labelled pairs held out as in the tutorial (seed 42).

| result | value |
|---|---|
| ATE Pearson r, all perturbations | 0.724 |
| singles / seen pairs / held-out pairs | 0.696 / 0.753 / 0.736 |
| interaction classification, all 86 labelled pairs | weighted F1 0.675, ARI 0.415, AMI 0.496 |
| interaction classification, 22 held-out pairs | weighted F1 0.626, ARI 0.329, AMI 0.408 |

The manuscript reports ATE r = 0.852 across all combinations and 0.836 on held-out combinations for the full setting, and our pair figures (0.753 seen, 0.736 held out) are lower, as expected for 12% of the epochs. The example is used to check that the pipeline and the evaluation code run, not to reproduce the paper's numbers.
