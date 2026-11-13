# Number sources for interim_report.tex

`verify_numbers.py` recomputes the numbers of the report from the 4762 project's CSVs and prints PASS or FAIL for each (119 of 119 pass; log in `verify_numbers_log.txt`). The CSVs are copies, in `source_tables/`, of files in `sherlock_spatial/results/` of the 4762 repository on the VM (`results/eda/`, `results/baselines_folds/`, `results/interim/`; repository commit c559050). The text of `INTERIM_REPORT.md` and `STATUS.md` (identical on the VM and in the local mirror) was the source for the prose and the numbers' definitions.

| report part | source |
|---|---|
| cells per type and patient (Fig. 1a), 729,307 and 163,469 cells, per-patient counts | `results/eda/cells_per_type_per_patient.csv`, `section_summary.csv` |
| mean degree 5.8, under 1% isolated | `section_summary.csv` (5.77 unweighted, 5.83 weighted by cells, max isolated fraction 0.0074) |
| neighbor fractions (Fig. 1b; 56%, 0.18, 0.13, 0.01) | `results/eda/neighbor_fraction_distributions.csv`; the histogram is made from `obs.nonmy_frac` in `work/spatial_input_myeloid.h5ad` |
| PCA (Fig. 1c, d; 8.9% and 6.9% of variance) | `make_eda_figure.py` run on the AnnData (log2 CP10K of the raw counts, 348 genes, 30 components, randomized SVD, seed 0); variance numbers in `eda_pca_log.txt` |
| pair support 14 / 6 / 1 (Table 1) | `results/eda/neighbor_pair_support.csv` |
| controls (12 to 28% overlap; 27%, 19%, 17%) | `control_counts_by_patient.csv`, `control_region_enrichment.csv` |
| ligand-receptor coverage and the 63 / 285 genes | `lr_coverage_summary.json`, `myeloid_state_genes_63.csv` |
| ceilings 0.84 to 0.94, 16 to 20 labels, fold 0 ceilings, r 0.88, 0.20, 0.36 | `results/baselines_folds/meta.json` |
| Table 2 and Fig. 2 (baselines) | `results/baselines_folds/metrics_summary.csv`, `results/interim/table_baselines_5fold.csv` |
| Table 2 and Fig. 2 (SHERLOCK, placebo) | `results/interim/table_sherlock_fold0.csv` |

## Corrections found while checking
- Mean graph degree: `INTERIM_REPORT.md` and `STATUS.md` say 5.7; the CSV gives 5.77 (unweighted) or 5.83 (cell-weighted), which rounds to 5.8. The report says 5.8.
- SHERLOCK placebo held-out r runs from -0.165 to 0.083 (not "about zero" in a narrow sense): the report gives the range, between -0.17 and 0.08.
- The shuffled ridge on subtype plus fractions keeps 0.45 and 0.43, so "placebo about zero for all" does not hold for it; the report says so.

## Where the report differs from the source wording
- The 27%, 19% and 17% are the patient-wide version of the low-fraction flag per region (the CSV column `ctrl_lowfrac_patientwide`), so the text says "flagged", not "controls".
- Cell-type-only "0.50 +- 0.15 (56%)" is the avgcomp column; lowfrac is 0.51 +- 0.16 (0.56).
- Fig. 2 is re-plotted from the table values (rounded to two decimals) for legibility; the original image from the 4762 project is `figures/fig_results_original.png`.

## Left out
- The "2 versus 3.5 cell diameters" Delaunay-50 versus radius finding: it is in none of the files used (INTERIM_REPORT.md, STATUS.md, `results/eda/`, `results/baselines_folds/`, `results/interim/`).
- Cang and Nie: not cited, no source in the two files.

## Newer results now in the report (repository commit c559050)
| report part | source |
|---|---|
| Table 2 row and Fig. 2 row "SHERLOCK retune (5 folds, 3 seeds)": 0.68 +- 0.07, 0.75 +- 0.08 of the ceiling, gap 0.16 +- 0.07 | `results/next_steps/table_sherlock_5fold_3seed.csv` (mean +- sd over the five per-fold means, each a mean over three seeds; lowfrac controls only, 15 runs) |
| "lower than the ridge on fractions by 0.12 and on subtype plus fractions by 0.15, in all five folds; higher than cell-type only in four of five" | `results/next_steps/table_paired_comparisons.csv` |
| pairwise products gain "0.006 to 0.016, positive in all five folds"; 36 products of nine fractions | `results/linear_suite/folds_metrics_long.csv` (ridge penalty 1, both additive models, both controls), `interaction_coef_magnitude.csv` |

Differences from the source wording, with reasons: (1) the gain from pairwise products averages 0.006 to 0.016 at ridge penalty 1 (0.005 to 0.017 over all penalties tried, 0.01, 0.1 and 1); "0.007 to 0.017" mixes penalties, so the report uses the penalty-1 range, the one the baselines use. Per fold the gain is positive in all five folds, but it can be as small as 0.002 (lowfrac). (2) "Trails the ridge models by about 0.15" holds for the ridge on subtype plus fractions; the ridge on fractions alone is 0.12 ahead, so the report gives both. (3) The five-fold row exists for lowfrac controls only, so the avgcomp cell says "not run". (4) The same commit has set-composition SHERLOCK on five folds and three seeds (0.68 +- 0.06, no gain over pair labels); the report still lists set composition under next steps.

## Notes
- Reference 5 is the TERRA preprint (Birk et al., bioRxiv 2026), not the GitHub page the proposal cites.
- `interim_report.docx` is built from the LaTeX by `make_docx.py` (editable in Word; its pagination differs from the 3-page PDF).
- `INTERIM_REPORT.md` line 3 still reads "Falak Pabari (solo)"; it is not edited here (it belongs to the 4762 repository). `interim_report.tex` does not contain "solo".
- The interim date (2026-11-13) has not been checked on Courseworks, as STATUS.md says.
