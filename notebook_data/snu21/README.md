# SNU21 arrays for notebook experiments

Everything is for the 34,321 SNU21 myeloid and microglia cells that have the SIMVI shift and at least one annotated neighbor (the cells of the main results), in one fixed order: the row order of `xenium_meta.csv`. Load all of it with `../load.py`:

```python
from load import load_snu21
D = load_snu21("snu21")
```

`xenium_expr.npy` (48 MB) is not tracked in git (see `.gitignore`); regenerate it with `PYTHONPATH=src python src/32_export_notebook_data.py --out notebook_data/snu21` on the project VM, or copy it from the delivered folder.

Written by `src/32_export_notebook_data.py` on the CPU VM from the files in `results/` and the project data. No model was trained for these files; the cell-type-only baseline is a group mean.

| file | shape | what it is and how it was made |
|---|---|---|
| `xenium_expr.npy` | 34321 x 347, float32 | Xenium counts of the cells, `normalize_total` to 10,000 then `log1p`, on the 347 genes shared with the scRNA, in the order of `genes.txt`. Not standardized: the models in the project z-score each gene with the mean and s.d. of the training cells and clip at +/-10. |
| `xenium_meta.csv` | 34321 x 15 | `cell_id`, `x`, `y` (um), `subtype` (the authors' myeloid subtype label), `block_id` (0 to 24, tile of the 5 x 5 grid over the section), then `block_holdout_rep0..4` and `random_holdout_rep0..4` (1 = held out in that repeat). |
| `xenium_composition.npy` | 34321 x 11, float32 | Delaunay-50 neighbor-type composition of each cell (edges up to 50 um); neighbors without an annotation are excluded and each row sums to 1. |
| `composition_columns.json` | 11 names | The cell types of the 11 composition columns, in order. |
| `xenium_neighbor_counts.npy` | 34321 x 11, int16 | Neighbor type counts behind `xenium_composition.npy` (same columns, `counts.sum(1)` = number of labeled neighbors). Exact for 32,015 cells (93%); for the 2,306 cells with no myeloid-type neighbor the total is not identified from local files and the smallest consistent total is used (`xenium_neighbor_counts_exact.npy` is False for them). Recovery method in `make_counts.py`; an exact recomputation from the all-cell graph is possible on the project VM. |
| `xenium_shift.npy` | 34321 x 20, float32 | SIMVI spatial-induced latent state (`s`), 100-epoch model trained on SNU21 (`data/simvi/simvi_s_e100.parquet`). |
| `xenium_delaunay_edges.npy` | 47248 x 2, int64 | Undirected edges (each pair once, smaller index first) between cells of this table, as row indices into the cell order. Built by a Delaunay triangulation of all 95,210 annotated cells of the section, keeping edges up to 50 um, then keeping edges whose two ends are both in this table. Edges to non-myeloid neighbors are not in this list; the composition file already summarizes them. `edges_composition_check.json` records that composition recomputed from the all-cell graph matches `xenium_composition.npy` (mean absolute difference 0.0000, all cells within 0.01). |
| `genes.txt` | 347 names, one per line | Gene order of `xenium_expr.npy` and `scrna_expr.npy`. |
| `scrna_expr.npy` | 1287 x 347, float32 | SNU21 scRNA myeloid cells (samples SNU21 and SNU21accutase), same genes in the same order. The scRNA was available only as log2 CPM, so values were converted back (2^x for nonzero entries), renormalized to 10,000 per cell and `log1p`. |
| `scrna_meta.csv` | 1287 x 4 | `cell_id`, `subtype` (the atlas cell type, same naming as the Xenium subtype), `major_celltype`, `sample`. Row order matches `scrna_expr.npy`. |
| `ceiling.json` | | Split-half noise ceilings with the Spearman-Brown correction, mean and s.d. over the five repeats, for composition and the SIMVI shift, block and random holdout (from `results/noise_ceiling_afea06ee.csv` and `results/simvi_ceiling_e100.csv`). |
| `baselines.json` | | For each regime (block, random): five-repeat lists of held-out R2 and fraction of ceiling for the shift and for composition, for `encoder`, `knn` and `cell_type_only`, plus summaries (mean and s.d.) and the ceilings used. Paired: repeat `k` uses the same held-out cells for all three and for the `*_holdout_rep{k}` columns. |

## Layout window (2,000 cells, all cell types)

A square region of the SNU21 section for layout and graph experiments with every annotated cell type, not only myeloid cells. Load it with `load_snu21_window("snu21")`.

| file | shape | what it is and how it was made |
|---|---|---|
| `window_meta.csv` | 2000 x 6 | `cell_id`, `x`, `y` (um), `cell_type` (the authors' major type, one of the 11 composition types), `is_myeloid` (1 for microglia and myeloid cells), `subtype` (the authors' fine label). |
| `window_expr.npy` | 2000 x 347, float32 | Same normalization (`normalize_total` to 10,000, `log1p`) and the same gene order (`genes.txt`) as `xenium_expr.npy`; the 458 myeloid cells of the window have identical values in both files. |
| `window_delaunay_edges.npy` | 5395 x 2, int64 | The Delaunay-50 graph among the 2,000 cells of the window only: a Delaunay triangulation of the window's cells, keeping edges up to 50 um; each pair once, smaller row index first. |
| `window_info.json` | | The numbers below and the cell-type counts. |

- Bounding box (um, section coordinates): x from 8630.5 to 9821.6 and y from 2783.1 to 3974.6, so 1191 um by 1192 um, centered near (9226, 3379).
- Selection: for candidate centers on a 100 um grid, the 2,000 cells nearest in Chebyshev distance form an exact square; the window kept is the one with the highest cell-type entropy among those with every one of the 11 cell types present at least 10 times, myeloid cells 10 to 60% of the cells, and the region grown by 150 um on each side inside the tissue (at least 95% of its 50 um bins contain a cell), so it is at least 150 um from the tissue edge. Script: `src/33_export_window.py`.
- Cell types: oligodendrocyte 565, microglia 336, neoplastic 275, neurons 201, astrocyte 182, endothelial 150, myeloid 122, OPC 64, pericytes 57, lymphoid 37, fibroblast 11 (458 myeloid-lineage cells, 22.9%).
- Mean degree of the window graph: 5.395 (5395 edges). Cells near the window boundary lose neighbors outside it: the same 2,000 cells have mean degree 5.51 in the full-section graph, and cells more than 50 um inside the window have 5.53.

## Definitions used in the baselines

- Holdouts: `block_holdout_rep{k}` holds out whole tiles of the 5 x 5 grid, drawn in random order (seed k) until at least 20% of cells are held out (about 7,000 cells); `random_holdout_rep{k}` holds out the same number of random cells.
- R2 is pooled over target dimensions: 1 minus the summed squared error over the summed squared deviation from the held-out mean (`mlplib.r2`). Fraction of ceiling is that R2 divided by the mean ceiling of the same regime and target.
- `encoder`: MLP (347 -> 256 -> 128 -> heads for the 20 shift dims and 11 composition dims), no domain term, dropout 0.1, Adam (learning rate 1e-3, weight decay 1e-4), batch 256, at most 40 epochs, early stopping with patience 5 on a random 10% of the training cells, targets standardized with the training mean and s.d., seed = repeat. Numbers are from `results/step7_mlp_e100_all.csv`, variant `none`.
- `knn`: kNN regression (k = 15) in a 30-dimensional PCA space of the standardized expression, from the same file, variant `knn`. The landmark-pipeline kNN used for the OT comparison in the report differs and gives 60% (block) of the shift ceiling.
- `cell_type_only`: predicts the mean target of the training cells that share the cell's `subtype` (global training mean for a subtype not in the training cells). Computed here, not read from a results file.

## Reference numbers (fraction of ceiling, mean over five repeats)

| | shift, block | shift, random | composition, block | composition, random |
|---|---|---|---|---|
| encoder | 0.833 | 0.878 | 0.827 | 0.898 |
| kNN | 0.661 | 0.770 | 0.710 | 0.836 |
| cell type only | -0.064 | 0.129 | -0.006 | 0.130 |

A shuffled-neighborhood placebo (targets permuted across cells, encoder retrained) is in `results/placebo_snu21.csv`: about -11% of the ceiling under block holdout for both targets, and -1% (shift) and -4% (composition) under random holdout.
