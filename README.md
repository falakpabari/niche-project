# niche-project: predicting a cell's neighbors from its expression

BMCS 4480 final project, Falak Pabari. For myeloid cells of a four-patient glioblastoma Xenium atlas, the project predicts the cell types of each cell's Delaunay neighbors from its own expression, scores every result as a fraction of a split-half noise ceiling, and tests whether the prediction transfers to the same patient's dissociated scRNA-seq, to an unseen patient, and to other spatial datasets, including a 27-donor human cortex atlas chosen after the presentation as the larger and more uniform test that was suggested, plus lung, mouse brain and breast. The main model is a small network with a Dirichlet-multinomial likelihood over the neighbor counts. The main finding is that expression carries the contact-scale neighbors inside a patient but not the district-scale context that differs between patients.

![Accuracy on an unseen patient by method; dashed line = DM head within the patient](figures/unseen_patient_by_method.png)

## System requirements

Python 3.11.5, CPU only (no GPU). The test run below peaks at about 0.8 GB of RAM. The notebooks that train on all patients were run on an 8-core laptop with 17 GB.

## Test run (no downloads, about 2 minutes)

From the unzipped folder, run the part "Dirichlet-multinomial head" of `notebooks/02_within_patient.ipynb`. It reads only `notebook_data/snu21/` (the SNU21 expression matrix `xenium_expr.npy`, neighbor counts, composition, ceilings and holdout folds) and `results/flow_vs_mlp.csv`. It refits the DM head for 5 block and 5 random folds at 1,000 and all training cells, and rewrites `results/dm_head.csv`, which reproduces the within-patient DM fractions of the ceiling in the report (SNU21: 85% on block folds with all cells). Runtime is about 90 s on a laptop CPU.

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/test_run.py
```

The script runs that part of the notebook, then compares the new `results/dm_head.csv` with the committed one and prints whether they match. The notebook itself keeps its saved outputs, so the same cells can also be run from Jupyter.

## Quick start (full pipeline)

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # Python 3.11.5
bash scripts/download.sh                                                           # data/ and notebook_data/; files over 5 GB need --yes-large
python scripts/prepare_scrna.py --config config.yaml --out .
python scripts/prepare_gbm.py --config config.yaml --out .                         # all glioblastoma steps, or --steps name,name
cd report && python report_numbers.py
pdflatex report && bibtex report && pdflatex report && pdflatex report && python check_numbers.py
```

Open notebooks 02 to 06 in `notebooks/`; they keep their saved outputs, so they can be read without rerunning. Order, tables and steps: [docs/REPRODUCE.md](docs/REPRODUCE.md). Runtimes are approximate, from first runs on a laptop CPU: one DM fit takes about 3 s; most notebooks take minutes to tens of minutes; the longest (03, 06, 07, 08) take about an hour each.

## Parameters (`config.yaml`)

- `paths`: where raw downloads, intermediates, results, figures and logs go.
- `data`: which Xenium sections belong to which patient, which cells to keep (annotated only, myeloid and microglia as focal cells), and the optional count filter.
- `graph`: candidate spatial graphs (radius, kNN, Delaunay with an edge cap) and the 50 um length used to cut long edges.
- `niches`: neighbor-type level (11 major types), default graph `delaunay_50`, niche clustering settings and seeds.
- `step4`: consensus graphs and niche counts, the block holdout (`grid` 5, `fraction` 0.2, `repeats` 5), the baseline section SNU21, 30 PCs and k = 15 for kNN regression.
- `reporting`: how unannotated neighbors are shown (default: excluded).
- `step5`: the optimal-transport grid (alpha, epsilon, tau, graph structure, landmarks, metacells, iteration and time limits).

## Repository layout

- `niche/`: Python package (graphs, model, evaluation, context, data loaders)
- `scripts/`: `download.sh`, `prepare_gbm.py`, `prepare_scrna.py`, `prepare_external.py`, `test_run.py`
- `notebooks/`: nine notebooks, 01 to 09, with saved outputs
- `notebook_data/`: small committed inputs (SNU21); the larger exports are rebuilt by `scripts/`
- `results/`: result tables the notebooks write and the report reads
- `figures/`: the figures used in the report and this page
- `report/`: report sources, number macros (`report_numbers.py`), checker (`check_numbers.py`) and the PDF
- `docs/`: `DATA.md`, `REPRODUCE.md`

## Data

Public Xenium, CosMx, MERFISH and scRNA-seq datasets; no raw data is committed (the per-patient exports are about 460 MB and are rebuilt by the scripts).
Sources, sizes and rebuild steps: [docs/DATA.md](docs/DATA.md).

## Citation

Pabari, F. (2026). Predicting the neighbors of glioblastoma myeloid cells from their own expression. BMCS 4480 final project. https://github.com/falakpabari/niche-project

## License

MIT, see LICENSE.
