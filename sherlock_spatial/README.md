# sherlock_spatial (COMS 4762 project scaffold)

Starting point for the COMS 4762 project (extending SHERLOCK to estimate niche effects *within* spatial data). The code in `spatialkit/` is lifted from the BMCS 4480 pipeline (`../src/`) so that both projects use the same, already-validated definitions of spatial graphs, neighborhood composition, holdouts and noise ceilings. It depends only on numpy and scipy and does not import anything from the 4480 code or config, so this folder can be moved out of the repo as is.

| module | what it provides | origin in the 4480 code |
|---|---|---|
| `graphs.py` | `build_graph(xy, "delaunay_50" / "radius_50" / "knn_10")` (Delaunay edges longer than the cap removed; default 50 um), `graph_stats` | `02_graphs.py` (squidpy there; scipy here, same edge rule) |
| `composition.py` | `neighbor_composition(A, labels, n_types, mode="exclude"/"count")` | `03_composition_niches.py` |
| `holdout.py` | `holdout_block` (whole tiles of a 5 x 5 grid until 20% of cells are held out), `holdout_random` (same size), deterministic in (seed, repeat) | `mlplib.py` (`tile_ids`, `holdout_block`, `holdout_random`) |
| `ceiling.py` | `split_half_ceiling` (two disjoint random halves of each cell's neighbors, R2, r, Spearman-Brown 2r/(1+r)), `r2` | `09_noise_ceiling.py` |

Check: `python3 tests/test_smoke.py` (synthetic data; graphs, composition, holdouts, ceiling).

### F items on SEA-AD cortex (script 17)
`SEAAD_H5AD=<path>/SEAAD_MTG_MERFISH.2024-12-11.h5ad python scripts/17_f_items_seaad.py` (about 4 min, 16 GB RAM) re-runs the 15_f_items suite on SEA-AD human MTG MERFISH (140 genes, 27 donors, Delaunay 100 um) with neurons and microglia (low signal) as focal types and data-driven focal/other marker gene sets. Outputs: `results/final/f_items_seaad*.csv`, `f_items_seaad_notes.md`, `figures/f_gain_seaad_{neurons,microglia}.png`. The h5ad is not committed.

## What to carry over as protocol (from the 4480 results)
- Report every accuracy as a fraction of a noise ceiling; a model that "beats a baseline" without a ceiling says little (4480: composition ceiling 0.41 block / 0.43 random, SIMVI shift 0.80 / 0.82).
- Use both spatial-block and random-cell holdouts; the block regime is the harder one (kNN regression 66% vs 84% of the composition ceiling).
- Neighborhood-composition targets are partly spillover (neighbor-type marker transcripts in the cell's own counts): with only myeloid/microglia marker genes as input the composition falls to 42-55% of its ceiling. Decide up front which genes may enter, and run the restricted-gene control.
- A positive control for any term that is meant to use spatial structure (4480: coordinate recovery with the Gromov-Wasserstein structure weight; it failed, so the structure term was dropped).

## What is not shared with the 4480 project
Models, targets and questions differ: 4480 is about transferring niche signal to dissociated scRNA (encoder, optimal transport baseline, outlier flags, conformal coverage); this project is about SHERLOCK within spatial data. Shared: the Xenium data download, TERRA as a baseline, and this utility code. This is disclosed in the 4480 proposal (v2) and has to be disclosed to the 4762 instructor too.

## Next steps (proposals, not done)
1. Port the two SNU21 evaluation harnesses (`../src/07_ot_mapping.py` holdout loop, `../src/21_mlp_encoder.py`) as thin examples that call `spatialkit` instead of the 4480 config.
2. Decide the SHERLOCK target: perturbation shift of a latent baseline vs the niche composition; define its split-half ceiling with `split_half_ceiling` before fitting anything.
3. Reproduce the 4480 numbers (graph degree, ceiling 0.41 / 0.43) from `spatialkit` on SNU21 as a regression test before using it on new data.
Outputs: `results/final/` (f_items.csv, f_items_summary.csv, f_decision.txt, f_items_notes.md), `figures/f_gain_within.png`, `figures/f_gain_lopo.png`; results in `STATUS.md`.

New files (scripts/16_extra_runs.py; needs the 4480 SNU21 nuclear count file for item 1 and a CellChatDB.human export for item 3, neither committed): `results/final/f_nuclear.csv` and `f_nuclear_notes.md` (nucleus-only vs depth-matched whole-cell refit), `results/final/interaction_genes.csv` and `figures/interaction_genes.png` (per-gene held-out R2 gain of pairs beyond squares), `results/final/lr_pairs.txt` and `lr_pairs.csv` (CellChatDB human pairs fully on the 348-gene panel).
