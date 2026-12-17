# Reproducing the result tables

Each `make_<name>.py` builds the notebook `<name>.ipynb` in its folder and executes it; the notebook writes the `results_*.csv` next to it. Run from the experiment folder, for example `cd experiments/11_assumptions && python3 make_1b.py`. The per-patient inputs must be in `notebook_data/patients/` first (see `docs/DATA.md`). Runtimes are approximate, on an 8-core laptop CPU; one Dirichlet-multinomial fit takes about 3 seconds.

| order | table | script | runtime |
|---|---|---|---|
| 1 | within-patient baselines (ridge, kNN, MLP, DM head) | `experiments/09_transfer_lopo/make_baselines_ridge.py`, `make_baseline_table_nb.py` | minutes (ridge: 173 s per fit) |
| 2 | leave-one-patient-out (R1) | `experiments/09_transfer_lopo/make_r1.py` | minutes |
| 3 | supervision curve and unpaired bound | `experiments/09_transfer_lopo/make_9_2.py`, `make_9_1c.py` | tens of minutes |
| 4 | scRNA transfer and flags | `experiments/09_transfer_lopo/make_r3p.py` | about an hour |
| 5 | multinomial against DM | `experiments/10_context/make_m1.py` | minutes |
| 6 | context routes and closing table | `experiments/10_context/make_g0b.py`, `make_g0c.py`, `make_g0d.py`, `make_g0e.py`, `make_g1.py`, `make_h1.py` to `make_h4.py`, `make_closing10.py` | minutes to an hour each |
| 7 | Delaunay checks | `experiments/10_context/make_delaunay_checks.py` | a few minutes |
| 8 | gene sets, dispersion, ceiling, nuclear counts | `experiments/11_assumptions/make_1a.py`, `make_1b.py`, `make_1d.py`, `make_1e.py` | minutes each |
| 9 | cortex (SEA-AD) | `experiments/11_assumptions/make_2_seaad.py`, `make_2b_seaad.py`, `make_2c_seaad.py` | tens of minutes to an hour |
| 10 | population-graph context | `experiments/11_assumptions/make_3.py` | about an hour |
| 11 | other datasets | `experiments/external/make_external_report.py`, `experiments/external/breast/make_breast.py` | minutes to tens of minutes |

SIMVI per patient (early steps) took 19,116 s for SNU21 on a CPU and longer for the larger patients; it is not needed for the later tables. Runtimes were not timed individually; the ones marked "about an hour" were the longest runs. The shell drivers of the early compute steps are in `scripts/run/` (run from anywhere with `bash scripts/run/run_X.sh`; they change to the repository root themselves).

## Checking and rebuilding the report

- `python3 verify_numbers.py` traces every number in the step 8 to step 10 notes (`docs/notes/08_supervision.md`, `09_transfer_lopo.md`, `10_context.md`) to a cell of a result file and writes `results/FINAL_TABLE.csv` and `results/untraced_step8_10.txt`.
- `python3 final_report/collect_outputs.py` copies the tables and figures that the report uses into `outputs/`.
- `bash final_report/build_report.sh` builds `final_report/FINAL_REPORT.pdf` and `.docx` from `FINAL_REPORT.md` (needs pandoc and LibreOffice).
