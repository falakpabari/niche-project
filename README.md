# niche-project: predicting a cell's neighbors from its expression

BMCS 4480 final project, Falak Pabari. For myeloid cells of a four-patient glioblastoma Xenium atlas, the project predicts the cell types of each cell's Delaunay neighbors from its own expression, scores every result as a fraction of a split-half noise ceiling, and tests whether the prediction transfers to the same patient's dissociated scRNA-seq, to an unseen patient, and to other spatial datasets, including a 27-donor human cortex atlas chosen after the presentation as the larger and more uniform test that was suggested, plus lung, mouse brain and breast. The main model is a small network with a Dirichlet-multinomial likelihood over the neighbor counts. The main finding is that expression carries the contact-scale neighbors inside a patient but not the district-scale context that differs between patients.

![Accuracy on an unseen patient by method; dashed line = DM head within the patient](figures/unseen_patient_by_method.png)

## Quick start

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # Python 3.11.5
bash scripts/download.sh                                                           # data/ and notebook_data/; files over 5 GB need --yes-large
python scripts/prepare_scrna.py --config config.yaml --out .
python scripts/prepare_gbm.py --config config.yaml --out .                         # all glioblastoma steps, or --steps name,name
cd report && python report_numbers.py && python check_numbers.py
pdflatex report && bibtex report && pdflatex report && pdflatex report             # LaTeX sources are added to report/
```

Open notebooks 02 to 06 in `notebooks/`; they keep their saved outputs, so they can be read without rerunning. Order, tables and steps: [docs/REPRODUCE.md](docs/REPRODUCE.md). Runtimes are approximate, from first runs on a laptop CPU: one DM fit takes about 3 s; most notebooks take minutes to tens of minutes; the longest (03, 06, 07, 08) take about an hour each.

## Repository layout

- `niche/`: Python package (graphs, model, evaluation, context, data loaders)
- `scripts/`: `download.sh`, `prepare_gbm.py`, `prepare_scrna.py`, `prepare_external.py`
- `notebooks/`: nine notebooks, 01 to 09, with saved outputs
- `notebook_data/`: small committed inputs (SNU21); the larger exports are rebuilt by `scripts/`
- `results/`: result tables the notebooks write and the report reads
- `figures/`: the figures used in the report and this page
- `report/`: number tracing (`report_numbers.py`, `check_numbers.py`) and the report sources
- `docs/`: `DATA.md`, `REPRODUCE.md`

## Data

Public Xenium, CosMx, MERFISH and scRNA-seq datasets; no raw data is committed (the per-patient exports are about 460 MB and are rebuilt by the scripts).
Sources, sizes and rebuild steps: [docs/DATA.md](docs/DATA.md).

## Citation

Pabari, F. (2026). Predicting the neighbors of glioblastoma myeloid cells from their own expression. BMCS 4480 final project. https://github.com/falakpabari/niche-project

## License

MIT, see LICENSE.
