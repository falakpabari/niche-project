# niche-project: predicting a cell's neighbors from its expression

BMCS 4480 final project, Falak Pabari. For myeloid cells of a four-patient glioblastoma Xenium atlas, the project predicts the cell types of each cell's Delaunay neighbors from its own expression, scores every result as a fraction of a split-half noise ceiling, and tests whether the prediction transfers to the same patient's dissociated scRNA-seq, to an unseen patient, and to other spatial datasets (lung, mouse brain, human cortex, breast). The main model is a small network with a Dirichlet-multinomial likelihood over the neighbor counts. The main finding is that expression carries the contact-scale neighbors inside a patient but not the district-scale context that differs between patients.

## Repository layout

| path | contents |
|---|---|
| `src/` | numbered pipeline scripts (data preparation, graphs, composition, niches, noise ceiling, SIMVI, encoder, exports); `common.py`, `mlplib.py`, `otlib.py` are shared helpers |
| `scripts/` | download and inspection helpers |
| `run_*.sh`, `gate_check.sh` | shell drivers for the pipeline steps and the long compute jobs |
| `config.yaml` | pipeline settings: paths, graph rule, holdout grid |
| `step8/` | literature table and the first Dirichlet-multinomial and scRNA transfer notebooks |
| `step9/` | within-patient baselines, supervision curve, scRNA transfer and abstention, leave-one-patient-out diagnosis |
| `step10/` | district-scale context routes, tumor-level context, sparse labels, Delaunay checks, closing table |
| `step11/` | checks of the assumptions (gene sets, dispersion, ceiling, nuclear counts), the cortex test, population-graph context |
| `external/` | lung (CosMx), mouse brain (MERFISH), cortex (SEA-AD) and breast (Xenium) datasets and the cross-dataset comparison |
| `results/` | tables from the early pipeline steps, named by configuration hash and step |
| `figures/` | figures from the early steps |
| `notebook_data/` | export scripts for the per-patient inputs the notebooks read (the data itself is not committed) |
| `final_report/` | report text, build scripts, assumptions, outline and number-tracing files |
| `josh_report/` | LaTeX progress report with its generated number macros |
| `outputs/` | the result tables and figures the final report uses (`outputs/tables/<step>/`, `outputs/figures/`) |
| `sherlock_spatial/` | scaffold of a second course project that reuses the graph and ceiling code |
| `STEP*_REPORT.md`, `step*/STEP*_REPORT.md` | one project note per step: methods, numbers, decisions |
| `STATUS.md`, `LYNX_NOTES.md` | compute setup notes and notes on the LYNX pseudotime attempt |
| `verify_numbers.py` | traces each number in the step 8 to step 10 notes to a cell of a result file |

## Data

No raw data is committed; `notebook_data/snu21/` holds a small derived SNU21 export (13 MB). Sizes below are the sizes of the downloads.

| data | reference | download |
|---|---|---|
| Glioblastoma Xenium atlas, sections S1, S2, S5, S6 and SNU21 | Sonpatki et al., Nat. Commun. (2026) | Zenodo 10.5281/zenodo.17622242 (`SNU21.tar.gz` 1.3 GB; S1 13.5 GB, S2 10.9 GB, S5 5.0 GB, S6 6.5 GB) |
| Glioblastoma Xenium atlas, S34 and SNU33 | same | Zenodo 10.5281/zenodo.18029149 |
| Authors' per-cell annotations (`xenium_4samples_meta.data.csv`) | same | Zenodo 10.5281/zenodo.21929980 |
| Matched scRNA-seq myeloid cells (normalized counts) | same | https://cells.ucsc.edu/multiomic-gbm/scrna |
| Lung cancer, CosMx SMI (8 slides, 5 patients) | He et al., Nat. Biotechnol. 40, 1794 (2022) | `s3://nanostring-public-share/SMI-Compressed/` (NSCLC FFPE dataset page on brukerspatialbiology.com) |
| Mouse brain MERFISH (Zhuang ABCA-1, ABCA-2) | Zhang et al., Nature 624, 343 (2023) | Allen Brain Cell Atlas, `s3://allen-brain-cell-atlas/`, release 20230830 |
| Human cortex MERFISH (SEA-AD) | Gabitto et al., Nat. Neurosci. 27, 2366 (2024) | https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad (498 MB) |
| Breast cancer, Xenium FFPE Rep1 and scFFPE-seq | Janesick et al., Nat. Commun. 14, 8353 (2023) | 10x Genomics Xenium human breast preview dataset; labels and scFFPE-seq from GEO GSE243280 and GSE243275 |

Not committed because of size: all raw data above, the per-patient exports in `notebook_data/patients/` (about 460 MB), the SEA-AD cache, and the transcript table used for the nuclear-count check. The scripts that rebuild the exports are listed under "Inputs" below. Dataset checks made before each external download are in `external/GATES.md`.

## Environment

Python 3.11.5. Install the core packages with `pip install -r requirements.txt` in a new virtual environment. `requirements-compute.txt` lists extra packages that the early compute steps (squidpy, moscot, SIMVI, ENVI, BANKSY, CellCharter) used on the compute machine; the notebooks in `step9/` to `step11/` do not need them. All notebooks run on a CPU (an 8-core laptop with 17 GB of RAM was enough); no GPU was used.

## Inputs

1. Download the Xenium data, annotations and scRNA from the table above and set the paths in `config.yaml`.
2. `bash run_all.sh` runs steps 1 to 3 (preparation, graphs, composition).
3. `src/32_export_notebook_data.py`, `src/36_export_patients.py`, `src/37_extract_scrna_full.py` and `src/44_export_step10.py --patients <dir>` write the per-patient files that the notebooks read (`notebook_data/patients/<patient>/`).

## Reproducing the result tables

Each `make_<name>.py` builds the notebook `<name>.ipynb` in its folder and executes it; the notebook writes the `results_*.csv` next to it. Run from the step folder, for example `cd step11 && python3 make_1b.py`. Runtimes are approximate, on an 8-core laptop CPU; one Dirichlet-multinomial fit takes about 3 seconds.

| order | table | script | runtime |
|---|---|---|---|
| 1 | within-patient baselines (ridge, kNN, MLP, DM head) | `step9/make_baselines_ridge.py`, `make_baseline_table_nb.py` | minutes (ridge: 173 s per fit) |
| 2 | leave-one-patient-out (R1) | `step9/make_r1.py` | minutes |
| 3 | supervision curve and unpaired bound | `step9/make_9_2.py`, `make_9_1c.py` | tens of minutes |
| 4 | scRNA transfer and flags | `step9/make_r3p.py` | about an hour |
| 5 | multinomial against DM | `step10/make_m1.py` | minutes |
| 6 | context routes and closing table | `step10/make_g0b.py`, `make_g0c.py`, `make_g0d.py`, `make_g0e.py`, `make_g1.py`, `make_h1.py` to `make_h4.py`, `make_closing10.py` | minutes to an hour each |
| 7 | Delaunay checks | `step10/make_delaunay_checks.py` | a few minutes |
| 8 | gene sets, dispersion, ceiling, nuclear counts | `step11/make_1a.py`, `make_1b.py`, `make_1d.py`, `make_1e.py` | minutes each |
| 9 | cortex (SEA-AD) | `step11/make_2_seaad.py`, `make_2b_seaad.py`, `make_2c_seaad.py` | tens of minutes to an hour |
| 10 | population-graph context | `step11/make_3.py` | about an hour |
| 11 | other datasets | `external/make_external_report.py`, `external/breast/make_breast.py` | minutes to tens of minutes |

SIMVI per patient (early steps) took 19,116 s for SNU21 on a CPU and longer for the larger patients; it is not needed for the later tables. Runtimes were not timed individually; the ones marked "about an hour" were the longest runs.

## Checking and rebuilding the report

- `python3 verify_numbers.py` traces every number in the step 8 to step 10 notes to a cell of a result file and writes `results/FINAL_TABLE.csv` and `results/untraced_step8_10.txt`.
- `python3 final_report/collect_outputs.py` copies the tables and figures that the report uses into `outputs/`.
- `bash final_report/build_report.sh` builds `final_report/FINAL_REPORT.pdf` and `.docx` from `FINAL_REPORT.md` (needs pandoc and LibreOffice).
