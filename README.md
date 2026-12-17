# niche-project: predicting a cell's neighbors from its expression

BMCS 4480 final project, Falak Pabari. For myeloid cells of a four-patient glioblastoma Xenium atlas, the project predicts the cell types of each cell's Delaunay neighbors from its own expression, scores every result as a fraction of a split-half noise ceiling, and tests whether the prediction transfers to the same patient's dissociated scRNA-seq, to an unseen patient, and to other spatial datasets (lung, mouse brain, human cortex, breast). The main model is a small network with a Dirichlet-multinomial likelihood over the neighbor counts. The main finding is that expression carries the contact-scale neighbors inside a patient but not the district-scale context that differs between patients.

![Accuracy on an unseen patient by method; dashed line = DM head within the patient](figures/step10_summary.png)

## Quick start

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

Download the data: see [docs/DATA.md](docs/DATA.md). Then reproduce the GBM tables (more in [docs/REPRODUCE.md](docs/REPRODUCE.md)):

```
cd experiments/09_transfer_lopo && python3 make_baselines_ridge.py   # within-patient baselines
cd experiments/09_transfer_lopo && python3 make_r1.py                # leave-one-patient-out
cd experiments/10_context && python3 make_g0d.py                     # context routes
```

Rebuild the report: `bash final_report/build_report.sh`

## Repository layout

- `src/`: numbered pipeline scripts (preparation, graphs, niches, ceiling, encoder) and shared helpers
- `scripts/`: download and inspection helpers; `scripts/run/` holds the shell drivers of the compute steps
- `experiments/`: notebooks, build scripts and result tables, one folder per question (`08_supervision` to `11_assumptions`, `external`)
- `notebook_data/`: export scripts for the per-patient inputs (the data itself is not committed)
- `results/`: tables from the early pipeline steps and the number-tracing table
- `outputs/`: the result tables and figures the final report uses
- `figures/`: figures from the early steps
- `final_report/`: report text, build scripts, number-tracing files
- `docs/`: `notes/` (one project note per step), `DATA.md`, `REPRODUCE.md`

## Data

Public Xenium, CosMx, MERFISH and scRNA-seq datasets; no raw data is committed (the per-patient exports are about 460 MB and are rebuilt by scripts).
Sources, sizes and rebuild steps: [docs/DATA.md](docs/DATA.md).

## Citation

Pabari, F. (2026). Predicting the neighbors of glioblastoma myeloid cells from their own expression. BMCS 4480 final project. https://github.com/falakpabari/niche-project

## License

MIT, see LICENSE.
