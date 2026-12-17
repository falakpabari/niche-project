# BMCS 4480 final project: what of a niche survives dissociation?

Falak Pabari (solo project), Fall 2026. Report: `Pabari_BMCS4480_FinalReport.pdf` (same text as `.docx` and `.md`).

Predict the cell types of a myeloid cell's Delaunay neighbors from its own expression (glioblastoma Xenium atlas, four patients), score every result as a fraction of a split-half noise ceiling, and test transfer to the patient's own scRNA, to a new patient, and to other datasets.

## What is in this folder

| path | what it is |
|---|---|
| `Pabari_BMCS4480_FinalReport.{pdf,docx,md}` | the report |
| `code/src/` | pipeline from raw exports to graphs, targets, ceilings and early models (numbered scripts `01_` to `44_`); `common.py`, `mlplib.py`, `otlib.py` are shared helpers |
| `code/config.yaml` | all pipeline settings (graph rule, holdout grid, paths); paths point at the original compute disk and must be edited |
| `code/scripts/run/run_*.sh` | the shell drivers that were run on the compute machine, one per step |
| `code/experiments/08_supervision/`, `09_transfer_lopo/`, `10_context/`, `11_assumptions/` | executed notebooks (`*.ipynb`), the `make_*.py` script that builds and runs each notebook, the result tables (`results_*.csv`) and figures |
| `code/docs/notes/` | one project note per step (`01_data.md` to `11_assumptions.md`, `external.md`, `external_gates.md`) |
| `code/experiments/external/` | the other datasets: shared library `ext_lib.py`, baselines; the notes `external.md` (lung and mouse brain) and `external_gates.md` (what was checked before downloading) are in `code/docs/notes/` |
| `code/results/`, `code/figures/`, `code/logs/` | earlier-step tables, figures and run logs |
| `code/final_report/` | report text, build scripts, number-tracing files |
| `code/verify_numbers.py` | checks that numbers quoted in text appear in result files |

Where each part of the report comes from:

| report section | notebooks and tables |
|---|---|
| 2 and 4.1 (DM head, baselines, ceiling) | `experiments/09_transfer_lopo/step9_r1_lopo.ipynb`, `step9_r2b_dm.ipynb`, `baseline_ridge.ipynb`, `baselines_table.ipynb`; `experiments/10_context/tangram_baseline.ipynb`, `m1_multinomial_head.ipynb`; `experiments/11_assumptions/step11_1b_dispersion.ipynb`, `step11_1d_ceiling.ipynb`; `experiments/10_context/delaunay_checks.ipynb` |
| 4.2 (what the signal is made of) | `experiments/11_assumptions/step11_1a_gene_sets.ipynb` (`gene_sets.json`), `step11_1e_nuclear.ipynb` (`count_nuclear.py` builds nuclear counts) |
| 4.3 (scRNA transfer) | `experiments/09_transfer_lopo/step9_r3p_patients.ipynb`, `step9_r4b_*`, `step9_r4c_*` |
| 4.4 (new patient, context) | `experiments/09_transfer_lopo/step9_r1_lopo.ipynb`; `experiments/10_context/g0b_*`, `g0c_*`, `g0d_*`, `g0e_*`, `g1_*`, `g4_*`, `h1_*` to `h4b_*`; closing table `experiments/10_context/results_step10_summary.csv` (figure `experiments/10_context/step10_summary.png`) |
| 4.5 (population context) | `experiments/11_assumptions/step11_3_population_context.ipynb`, `results_3_*.csv`, `fig_3_population_context.png` |
| 4.6 (other datasets) | `docs/notes/external.md`; `experiments/11_assumptions/step11_2*_seaad*.ipynb`, `PREDICTION_item2.md` (the prediction, committed before the download), `docs/notes/11_assumptions.md` |

## Parameters that matter

| parameter | value | where |
|---|---|---|
| neighbor graph | Delaunay, edges over 50 µm removed (glioblastoma); cap set per dataset as the smallest cap keeping 97% of edges (lung 40 µm, brain 75 µm, cortex 100 µm) | `src/02_graphs.py`, `experiments/external/ext_lib.py` |
| target | counts of the 11 labelled neighbor types | `src/03_composition_niches.py` |
| ceiling | split-half of each cell's neighbors, Spearman-Brown corrected | `src/09_noise_ceiling.py`, `experiments/external/ext_lib.py` |
| holdout | 5 by 5 tile grid, about 20% of cells held out, 5 repeats | `experiments/09_transfer_lopo/lopo_lib.py`, `experiments/11_assumptions/common11.py` |
| DM head | 347-256-128-11, ReLU, dropout 0.1, softplus + 1e-4, Adam lr 5e-4, weight decay 1e-4, batch 128, early stopping (check every 50 steps, patience 6) | `experiments/09_transfer_lopo/lopo_lib.py`, `experiments/external/ext_lib.py` |
| MMD alignment | weight 1, kernel scales 0.5, 1, 2, 4 | `experiments/09_transfer_lopo/make_r3p.py` |
| ring context | annulus 50 to 100 µm and ring 100 to 200 µm, one-hop and two-hop neighbors excluded; labelled fractions 10%, 3%, 1% | `experiments/10_context/make_g0b.py`, `make_g0d.py` |
| population context | k = 15 or 50 expression neighbors in 50 PCs; GraphSAGE one layer; Harmony with 20 iterations | `experiments/11_assumptions/make_3.py` |

## How to reproduce

**1. Read the results without running anything.** Every number in the report is in a `results_*.csv` next to the notebook that wrote it, and each notebook was saved with its outputs. `experiments/10_context/results_step10_summary.csv` is Table 2, `experiments/11_assumptions/results_3_table_lopo.csv` is Table 3, `experiments/11_assumptions/results_2c_seaad_table.csv` is Table 4, `experiments/09_transfer_lopo/results_r3p_distance.csv` and `results_r3p_flags.csv` feed Table 1.

**2. Rebuild the inputs.** The notebooks read per-patient exports (`notebook_data/patients/<patient>/`: `xenium_expr.npy`, `xenium_meta.csv`, `xenium_neighbor_counts.npy`, `scrna_expr.npy`, `step10/all_*.npz`, and so on). These are about 460 MB and are not in this folder. They are produced from the public data below with `src/32_export_notebook_data.py`, `src/36_export_patients.py`, `src/37_extract_scrna_full.py` and `src/44_export_step10.py --patients <dir>`, after `run_all.sh` (steps 1 to 3). Edit the paths in `config.yaml` first.

**3. Re-run a notebook.** From the step folder, `python3 make_<name>.py` builds the notebook and executes it (`nbtools.build`), then writes the CSV. For example, with the inputs in place: `cd code/experiments/11_assumptions && python3 make_1b.py` (a few minutes); `python3 make_3.py` (about an hour on a laptop CPU); `python3 make_1e.py` needs `experiments/external/snu21raw/data/snu21_myeloid_counts.npz`, which `count_nuclear.py` builds from the SNU21 `transcripts.csv.gz` (`tar -xzOf SNU21.tar.gz ./SNU21/transcripts.csv.gz | python3 -I count_nuclear.py`). The SEA-AD notebooks need the cortex file below. The scripts set seeds (`1000 + repeat` for validation draws, repeat index for training), so results should match to rounding, not bitwise on a different CPU or PyTorch version.

**System requirements and dependencies.** Python 3.11; a laptop CPU is enough (17 GB RAM, no GPU). Versions used for the step 11 runs: torch 2.9.1, numpy 1.26.4, pandas 2.3.2, scipy 1.15.3, scikit-learn 1.8.0, scanpy 1.11.4, harmonypy 2.1.0, matplotlib 3.10.6, h5py 3.12.1, nbformat 5.9.2, nbclient. Earlier steps (`src/`, `step8` to `step10`) ran in the lab compute environment and also use squidpy, OTT-JAX, moscot, simvi 0.1.2 and scenvi 0.4.6 (see the step reports for where each is used). There is no compile step.

## Data (public, not included)

| data | source |
|---|---|
| Glioblastoma Xenium atlas, SNU21 | Zenodo 10.5281/zenodo.17622242, file `SNU21.tar.gz` (1.26 GB); other sections of the same record (S1, S2, S5, S6; 5 to 13 GB each) |
| Glioblastoma Xenium atlas, SNU33 and S34 | Zenodo 10.5281/zenodo.18029149 |
| Authors' per-cell annotations | Zenodo 10.5281/zenodo.21929980 (`xenium_4samples_meta.data.csv`) |
| Matched scRNA-seq | `https://cells.ucsc.edu/multiomic-gbm/scrna` (normalized counts only) |
| Lung cancer CosMx (He et al. 2022) | NanoString public bucket `s3://nanostring-public-share/SMI-Compressed/` |
| Mouse brain MERFISH (Zhuang ABCA-1, ABCA-2) | Allen Brain Cell Atlas, `s3://allen-brain-cell-atlas/`, release 20230830 |
| Human cortex MERFISH (SEA-AD) | `https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad` (498 MB) |

## Limits of this package

The raw data and the 460 MB of per-patient exports are not included (they are public or rebuildable from public data, as listed). The git history of the project is private; this folder is a snapshot of the committed files. Paths in `config.yaml` and the `run_*.sh` scripts refer to the original compute machine.
