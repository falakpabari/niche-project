# Draft traceability flags (for MANUSCRIPT_DRAFT.md)

Method: every number in the draft is a placeholder filled by `src/29_build_manuscript.py`; `number_audit.csv` lists all 206 tagged numbers with their source, and a scan of the rendered text lists any other number (`untraced_numbers.txt`: only bibliographic volume/page numbers, list markers, the Spearman-Brown formula and a script name remain). 165 numbers come from CSVs in `results/`. The rest are below.

## A. Numbers that do not trace to a CSV in `results/`
| number in the draft | where it comes from | status |
|---|---|---|
| SIMVI SNU21 training time, 19,116 s | VM log `simvi_run_e100.log`; the only local copy of the figure is in docs/notes/07_encoder.md; the local `logs/simvi_run.log` is the 50-epoch run (8,603 s) | **not traceable locally** |
| SNU18 SIMVI training time, 2.6 h | VM log `simvi_snu18_train.log` (not copied) | **not traceable locally** |
| SNU25 SIMVI training time, 5.8 h | VM log `simvi_snu25_train.log` (not copied) | **not traceable locally** |
| simvi version 0.1.2 | `simvi_env` on the VM (its pip freeze is not in the repository) | **not traceable locally** |
| 285 neighbor-type marker genes | docs/notes/01_data.md and the console output of `10a_export_simvi_input.py` (VM) | report only |
| 95,210 / 71,779 / 105,182 / 265,316 cells per section | docs/notes/02_graphs.md (counts from the authors' per-cell table) | report only |
| 729,307 cells, 348-gene panel, 4 patients | Sonpatki et al. and docs/notes/01_data.md | external fact |
| about 240 GBmap patients | GBmap paper; approximate | **[CHECK]** against the published version |
| SNU33 training time, 32.5 h | `results/simvi_snu33_train.log` (116,982 s) | local log, not a CSV |

Constants such as 63 genes, 284 genes, 347 genes, 20 latent dimensions, 100 epochs, k = 15, PCA-30, the 5 x 5 tile grid, 5 repeats, the 0.90 level, 8,000 / 15,000 / 40,000 test / calibration / training cells, MMD weight 1, layers 256 and 128, 6,000 landmarks, structure weights 0.02 / 0.1 / 0.5 and epsilon 0.1 come from `config.yaml` or the scripts (class CONFIG/CODE in `number_audit.csv`), not from result CSVs.

## B. Claims without a number that rest on earlier reports only
- Fixed-radius neighborhoods span 2.1 to 5.4 cell diameters across sections, and composition niches are a continuum with weak agreement across graphs and patients (STEP2, STEP3 reports; underlying CSVs exist but are not quoted).
- TERRA "did not transfer across platforms in our journal-club tests": reported by the author, no document in the repository.
- scRNA is available only as log2 CPM (STEP1 addendum).
- "A domain-adversarial variant was run and not retained": supported by the `dann` rows in `step7_mlp_e*_all.csv` (SNU21) but not run for the other three patients.

## C. Citations to verify before submission
Refs [12] (Gretton et al. 2012), [13] (Vovk et al. 2005), [14] (Lei et al. 2018) and the Harmony reference are written from memory and marked [CHECK] in the draft; SHERLOCK, TERRA and GBmap details come from the proposal bibliography.

## D. Inconsistencies and definitions to be aware of
- Two kNN baselines: Fig. 1 (SNU21) uses the landmark pipeline's kNN regression, Fig. 2 uses the encoder script's PCA-30 / k = 15 kNN for all four patients; the SNU21 values differ between the figures (composition, block: 66% in Fig. 1 vs 71% in Fig. 2; shift, block: 60% vs 66%).
- Fractions of ceiling are ratios of mean R² to mean ceiling everywhere; STEP5 reports the mean of per-repeat fractions for OT (61% vs 59%).
- The within-subtype metric's scope is the share of scRNA cells in subtypes with at least 20 held-out Xenium cells and 10 scRNA cells (SNU21 55%); `scrna_diagnosis.csv` uses a different definition (74% for SNU21). The draft uses the metric's scope.
- SNU25's shift ceiling, encoder and agreement runs use section S34 only; the conformal / leave-one-patient-out and OT composition analyses use all four SNU25 sections (conformal) or S34 (OT, step 6).
- SNU21's plain MMD and conditional MMD values come from a 3-repeat file; SNU21's other encoder results use 5 repeats.
- Conformal coverage is marginal over calibration patients; per-patient numbers are single held-out patients over 5 repeats of calibration tiles.

## E. Not done, stated as such in the draft
GBmap application; unreprogrammed cells; STEM, Cell2space and TERRA-niche baselines; OT on the shift target outside SNU21; a joint SIMVI for cross-patient shift transfer.
