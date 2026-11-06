# niche-project

Two course projects live in this repository. They use the same public Xenium glioblastoma atlas (Sonpatki et al.) and a small amount of shared utility code, and ask different questions. Falak Pabari, solo.

| path | course | what it is |
|---|---|---|
| `src/`, `run_*.sh`, `config.yaml`, `scripts/` | **BMCS 4480** | the pipeline: data preparation, spatial graphs, neighborhood composition and niches, baselines, optimal transport, SIMVI, MLP encoder, conformal and outlier analysis, controls, LYNX |
| `results/`, `figures/`, `logs/` | BMCS 4480 | result tables (named by config hash and step), figures, run logs |
| `STEP1_REPORT.md` to `STEP7_REPORT.md`, `STEP5B_REPORT.md`, `LYNX_NOTES.md`, `STATUS.md` | BMCS 4480 | step reports and the running status log (start with `STEP7_REPORT.md` for the current results and `STATUS.md` for history) |
| `final_report/` | BMCS 4480 | manuscript skeleton for the final report |
| `sherlock_spatial/` | **COMS 4762** (ML4FG) | scaffold for the SHERLOCK-extension project: `spatialkit/` (graphs, composition, holdouts, noise ceiling) and a README with the plan |

## Shared code (disclosed in both proposals)
`sherlock_spatial/spatialkit/` is lifted from the 4480 pipeline (`src/02_graphs.py`, `03_composition_niches.py`, `09_noise_ceiling.py`, and the holdout helpers in `src/mlplib.py`) and does not import from it. Shared between the two courses: the Xenium data download, TERRA as a baseline, and this utility code. Not shared: models, targets, and questions (4480: transferring niche signal to dissociated scRNA-seq, outlier flags, conformal coverage; 4762: estimating niche effects within spatial data with SHERLOCK). Both instructors are to be told; the 4480 proposal (v2) and a revised copy of the 4762 proposal (`proposal_v2_shared_code.tex` next to the submitted one) state it.

## Running
Compute is on the lab's GCP project, VM `falak-pabari-cll-cpu`, working directory `/mnt/disks/gse311112/niche_transfer` (not in this repository; data and environments are large). Step order and commands are in `STATUS.md`; the latest control runs are `run_controls.sh`. Branch `step1-data` carries all work; it is not merged into `main`.

The proposals, slides and final-report drafts live outside this repository (`Desktop/BMCS4480/Final Project` and `Desktop/COMS4762`).
