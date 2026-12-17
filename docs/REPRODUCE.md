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
| prepare | one AnnData per section (annotated cells only) | `data/intermediate/h5ad/`, `results/runs.csv` |
| graphs | radius, kNN and Delaunay graphs | `data/intermediate/graphs/`, `figures/graphs_<section>.*` |
| consensus_niches | neighbor compositions, consensus niches at k = 3 to 5 | `data/intermediate/niches/`, `figures/consensus_*` |
| noise_ceiling | split-half and cross-graph ceilings of the composition target | `results/noise_ceiling.csv`, `noise_ceiling_S6.csv`, `noise_ceiling_S34.csv`, `noise_ceiling_SNU33.csv` |
| ot_mapping | fused Gromov-Wasserstein mapping of held-out SNU21 cells | `results/ot_composition.csv`, `ot_composition_random.csv` |
| simvi_export | SNU21 counts without neighbor-type marker genes | `data/simvi/` |
| simvi_run | SIMVI, 100 epochs (needs the SIMVI environment; 19,116 s on a CPU) | `data/simvi/simvi_latents_e100.npz` |
| simvi_targets | SIMVI latents as parquet; ceilings of the spatial latent | `results/simvi_ceiling_e100.csv` |
| ot_mapping_simvi | mapping of the SIMVI spatial latent | `results/ot_shift_simvi_block_e100.csv` |
| mlp_encoder | MLP encoder and kNN baselines on shift and composition | `results/mlp_encoder_e100_all.csv` |
| conformal_outlier | leave-one-patient-out conformal coverage, outlier flags, depth controls | `results/conformal_all_{native,thin_snu33,thin_scrna,thin_100,thin_60,testonly_60,testonly_145}.csv` |
| heldout_sections | train on SNU25 section S34, predict S1, S2, S5 | `results/heldout_sections_S34_all.csv` |
| placebo | encoder on permuted targets | `results/placebo_snu21.csv` |
| export_snu21 | SNU21 arrays, ceilings, baselines | `notebook_data/snu21/` |
| export_patients | per-patient arrays | `notebook_data/patients/<patient>/` |
| type_frequencies | cell-type frequencies per patient | `results/type_frequencies_raw.json` |
| export_envi_input | counts for the ENVI baseline (ENVI itself runs in its own environment) | `data/envi_input/` |
| export_step10 | all-cell counts, edges, regional composition | `notebook_data/patients/<patient>/step10/` |

The longest steps are `simvi_run` (hours), `ot_mapping` and `conformal_outlier` (hours); the rest take minutes to tens of minutes. The notebooks read `notebook_data/patients/` (after `export_patients` and `export_step10`), `notebook_data/snu21/` and `results/type_frequencies_raw.json`.

## 3. Notebooks

Run them in `notebooks/` in this order; a notebook that reads a table written by an earlier one is marked.

| notebook | tables it writes (`results/`) | reads | runtime |
|---|---|---|---|
| 01_ceiling | none (reads the ceiling tables of step 2) | `noise_ceiling*.csv`, `simvi_ceiling_e100.csv` | seconds |
| 02_within_patient | `floor.csv`, `ridge_baseline.csv`, `ridge_baseline_table.csv`, `flow_vs_mlp.csv`, `dm_head.csv`, `dm_vs_mlp_flow.csv`, `multinomial_head_table.csv`, `baselines_table.csv` | `envi_baseline.csv`, `dm_baseline_time.json` | minutes (ridge fit 173 s) |
| 03_scrna_transfer | `scrna_counterpart.csv`, `scrna_distance.csv`, `scrna_flags.csv`, `scrna_labelshift.csv`, `tangram_heldout.csv`, `tangram_scrna.csv` | 02 (`dm_head.csv`) | about an hour |
| 04_paired_cells | `hidden_pairs.csv`, `joint_training.csv`, `stochastic_pairing.csv`, `pairing_calibration.csv`, `learning_curve.csv` | 02 (`floor.csv`) | tens of minutes |
| 05_leave_one_patient_out | `lopo.csv`, `patient_similarity.csv`, `subtype_embedding_table.csv`, `inverted_model_table.csv`, `closest_vs_farthest_patient.csv` | 06 (`context_annulus_table.csv`) for the patient similarity | minutes |
| 06_context | `context_oracle_table.csv`, `context_annulus_table.csv`, `context_estimated*.csv`, `context_sparse_labels*.csv`, `context_tumor_level.csv`, `context_gcn.csv`, `context_affinity.csv`, `context_env_axes.csv`, `context_programs*.csv`, `context_quantile_mapping.csv`, `context_hier_dm.csv`, `context_hier_mean.csv`, `context_summary.csv` | 05 (`lopo.csv`) | minutes to an hour per route |
| 07_population_graph | `population_context_lopo_table.csv`, `population_context_scrna_table.csv`, `population_context_within.csv`, `population_context_within_table.csv` | 06 (annulus, estimated and program tables) | about an hour |
| 08_external_datasets | `nsclc_all.csv`, `brain_all.csv`, `breast_within.csv`, `breast_scffpe_*.csv`, `seaad_*.csv`, `*_pooled_table.csv`, `gbm_per_patient.csv`, `ring_js_dataset_summary.csv`, `predictability_diagnostic.csv` | 05, 06; the external inputs of `prepare_external.py` | minutes to an hour per dataset |
| 09_assumption_checks | `gene_sets_table.csv`, `dispersion.csv`, `ceiling_resampling*.csv`, `nuclear_table.csv`, `delaunay_checks.csv` | 05 (`lopo.csv`) | minutes each |

The notebooks 02 to 06 keep their saved outputs. Intermediate tables go to `results/scratch/`, which is git-ignored.

## 4. Report

```
cd report
python report_numbers.py      # writes numbers.tex and macro_map.txt from the tables in results/
python check_numbers.py       # compares every macro in the sections with its source table
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

`report_numbers.py` reads only committed tables in `results/`, so it runs without any data.
