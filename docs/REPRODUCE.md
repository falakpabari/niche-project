# Reproducing the results

Python 3.11.5, CPU only (an 8-core laptop with 17 GB of RAM was enough for the notebooks). Runtimes are approximate, from first runs on a laptop CPU; one Dirichlet-multinomial fit takes about 3 s.

## 1. Environment and data

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
bash scripts/download.sh          # see docs/DATA.md; add --yes-large for files over 5 GB
```

The committed `results/` tables and the saved notebook outputs are enough to read every number without rerunning anything. The steps below rebuild them.

## 2. Preparing the inputs

Run from the repository root. Every script takes `--config config.yaml` and `--out .`; they write below `--out` (tables in `results/`, figures in `figures/`, per-patient exports in `notebook_data/`, large intermediates in `data/`, which is git-ignored).

```
python scripts/prepare_scrna.py --config config.yaml --out .
python scripts/prepare_gbm.py --config config.yaml --out . [--steps name,name]
python scripts/prepare_external.py --config config.yaml --out . [--steps name,name]
```

`prepare_external.py` steps: `lung_labels`, `lung_compact`, `brain`, `nuclear_counts` (the last needs `export_patients`). `prepare_scrna.py` must run before the `prepare_gbm.py` steps `conformal_outlier` and later. The steps of `prepare_gbm.py` run in this order:

| step | does | writes |
|---|---|---|
| prepare | one AnnData per section (annotated cells only) | `results/runs.csv` |
| noise_ceiling | split-half ceilings of the composition target | `results/noise_ceiling*.csv` |
| ot_mapping | fused Gromov-Wasserstein mapping of held-out SNU21 cells | `results/ot_composition.csv`, `ot_composition_random.csv` |
| simvi_run | SIMVI, 100 epochs (needs the SIMVI environment; 19,116 s on a CPU) | `data/simvi/` |
| simvi_targets | ceilings of the SIMVI spatial latent | `results/simvi_ceiling_e100.csv` |
| ot_mapping_simvi | mapping of the SIMVI spatial latent | `results/ot_shift_simvi_block_e100.csv` |
| heldout_sections | train on SNU25 section S34, predict S1, S2, S5 | `results/heldout_sections_S34_all.csv` |
| placebo | encoder on permuted targets | `results/placebo_snu21.csv` |
| export_snu21, export_patients, export_context_inputs | arrays the notebooks read | `notebook_data/` |

`python scripts/prepare_gbm.py --help` lists the remaining steps, which build intermediates and tables the report does not read. The longest steps are `simvi_run` and `ot_mapping` (hours); the rest take minutes to tens of minutes. The notebooks read `notebook_data/patients/` (after `export_patients` and `export_context_inputs`) and `notebook_data/snu21/`.

## 3. Notebooks

Run them in `notebooks/` in this order. Each also writes intermediate tables the report does not read.

| notebook | tables the report reads (`results/`) | runtime |
|---|---|---|
| 01_ceiling | `noise_ceiling.csv`, `simvi_ceiling_e100.csv` | seconds |
| 02_within_patient | `baselines_table.csv`, `multinomial_head_table.csv`, `ridge_baseline_table.csv`, `flow_vs_mlp.csv`, `dm_baseline_time.json` | minutes |
| 03_scrna_transfer | `scrna_counterpart.csv`, `scrna_distance.csv`, `scrna_flags.csv`, `tangram_heldout.csv`, `tangram_scrna.csv` | about an hour |
| 04_paired_cells | `joint_training.csv`, `stochastic_pairing.csv`, `pairing_calibration.csv`, `learning_curve.csv` | tens of minutes |
| 05_leave_one_patient_out | `lopo.csv`, `patient_similarity.csv`, `subtype_embedding_table.csv`, `inverted_model_table.csv`, `closest_vs_farthest_patient.csv` | minutes |
| 06_context | `context_oracle_table.csv`, `context_summary.csv` | minutes to an hour per route |
| 07_population_graph | `population_context_lopo_table.csv`, `population_context_scrna_table.csv`, `population_context_within.csv`, `population_context_within_table.csv` | about an hour |
| 08_external_datasets | `gbm_per_patient.csv`, `nsclc_pooled_table.csv`, `brain_pooled_table.csv`, `breast_within.csv`, `breast_scffpe_*.csv`, `seaad_sections.csv`, `seaad_verdict.csv`, `seaad_layers_per_donor.csv`, `ring_js_dataset_summary.csv`, `predictability_diagnostic.csv` | minutes to an hour per dataset |
| 09_assumption_checks | `gene_sets_table.csv`, `dispersion.csv`, `ceiling_resampling*.csv`, `nuclear_table.csv`, `delaunay_checks.csv` | minutes each |

The notebooks 02 to 06 keep their saved outputs. Intermediate tables go to `results/scratch/`, which is git-ignored.

## 4. Report

```
cd report
python report_numbers.py      # writes numbers.tex and macro_map.txt from the tables in results/
python check_numbers.py       # compares every macro in the sections with its source table
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

`report_numbers.py` reads only committed tables in `results/`, so it runs without any data.
