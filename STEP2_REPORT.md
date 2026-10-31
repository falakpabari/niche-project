# Step 2: spatial graphs (parameterized sweep)

Run: `bash run_step2.sh` (resumable; config in `config.yaml`; config hash `468a8a38` for graph outputs). Squidpy 1.8.2 `spatial_neighbors`, generic coordinates in um. All 14 settings x 5 sections ran with no failures; each section takes 8 to 41 seconds. Metrics: `results/graph_metrics_468a8a38.csv`, every metric also in `results/runs.csv`. Graphs (sparse npz) are in `intermediate/graphs/` on the VM (not in git). Figures: `figures/graphs_<section>.png/.pdf` (degree distributions for each graph type, plus radius 50, kNN 10 and Delaunay 50 drawn on an 800 um window of the densest region).

Sections used (authors' annotated cells; cells with a blank cell type are kept as `unlabeled` so they stay in the graph): S1 95,794 (myeloid+microglia 21,183), S2 66,067 (14,102), S5 29,959 (5,633), S6 71,779 (23,539), SNU21/EGFR-4 95,210 (34,420). S34 and SNU33 (s1-3) are being downloaded (Zenodo Bucket 2) and will be added by rerunning with those sections in `config.yaml`.

## How big is 50 um in this tissue
| section | median NN dist (um) | cell diameter from median area (um) | 50 um in cell diameters |
|---|---|---|---|
| S1 | 15.7 | 22.8 | 2.2 |
| S2 | 16.3 | 23.7 | 2.1 |
| S5 | 16.2 | 23.6 | 2.1 |
| S6 | 9.8 | 14.1 | 3.5 |
| SNU21 | 13.4 | 19.5 | 2.6 |

So 50 um is only about 2 cell diameters (about 3 nearest-neighbor spacings) in the SNU25 sections and about 3.5 diameters in S6. A fixed 50 um radius therefore means different neighborhoods in different patients; kNN or a density-scaled radius is more comparable across patients.

## Graph statistics (rows = settings, columns = sections)
### Mean degree
| setting | S1 | S2 | S5 | S6 | SNU21 |
|---|---|---|---|---|---|
| radius_20 | 2.8 | 2.3 | 2.3 | 7.8 | 3.6 |
| radius_30 | 7.0 | 6.0 | 6.0 | 17.9 | 8.9 |
| radius_50 | 18.7 | 16.2 | 16.0 | 48.9 | 24.6 |
| radius_75 | 40.1 | 34.9 | 34.4 | 107.7 | 54.2 |
| radius_100 | 69.0 | 60.3 | 59.2 | 187.7 | 94.9 |
| knn_5 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 |
| knn_10 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 |
| knn_15 | 15.0 | 15.0 | 15.0 | 15.0 | 15.0 |
| knn_20 | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 |
| knn_30 | 30.0 | 30.0 | 30.0 | 30.0 | 30.0 |
| delaunay_30 | 4.3 | 4.2 | 4.1 | 5.7 | 5.0 |
| delaunay_50 | 5.7 | 5.7 | 5.5 | 5.9 | 5.8 |
| delaunay_75 | 5.9 | 5.9 | 5.8 | 5.9 | 5.9 |
| delaunay_none | 6.0 | 6.0 | 6.0 | 6.0 | 6.0 |

### Fraction of cells with zero neighbors
| setting | S1 | S2 | S5 | S6 | SNU21 |
|---|---|---|---|---|---|
| radius_20 | 0.204 | 0.228 | 0.234 | 0.035 | 0.122 |
| radius_30 | 0.013 | 0.014 | 0.031 | 0.009 | 0.013 |
| radius_50 | 0.001 | 0.002 | 0.007 | 0.003 | 0.003 |
| radius_75 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 |
| radius_100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_10 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_15 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delaunay_30 | 0.013 | 0.014 | 0.031 | 0.009 | 0.013 |
| delaunay_50 | 0.001 | 0.002 | 0.007 | 0.003 | 0.003 |
| delaunay_75 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 |
| delaunay_none | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### Connected components
| setting | S1 | S2 | S5 | S6 | SNU21 |
|---|---|---|---|---|---|
| radius_20 | 27,158 | 21,145 | 9,527 | 3,078 | 15,270 |
| radius_30 | 1,950 | 1,305 | 1,329 | 886 | 2,004 |
| radius_50 | 270 | 270 | 434 | 426 | 416 |
| radius_75 | 79 | 81 | 100 | 110 | 135 |
| radius_100 | 25 | 28 | 11 | 30 | 64 |
| knn_5 | 3 | 3 | 1 | 2 | 1 |
| knn_10 | 1 | 2 | 1 | 1 | 1 |
| knn_15 | 1 | 1 | 1 | 1 | 1 |
| knn_20 | 1 | 1 | 1 | 1 | 1 |
| knn_30 | 1 | 1 | 1 | 1 | 1 |
| delaunay_30 | 1,950 | 1,305 | 1,329 | 886 | 2,004 |
| delaunay_50 | 270 | 270 | 434 | 426 | 416 |
| delaunay_75 | 79 | 81 | 100 | 110 | 135 |
| delaunay_none | 1 | 1 | 1 | 1 | 1 |

### Fraction of edges longer than 50 um
| setting | S1 | S2 | S5 | S6 | SNU21 |
|---|---|---|---|---|---|
| radius_20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| radius_30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| radius_50 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| radius_75 | 0.535 | 0.537 | 0.534 | 0.546 | 0.547 |
| radius_100 | 0.729 | 0.732 | 0.729 | 0.739 | 0.741 |
| knn_5 | 0.009 | 0.010 | 0.030 | 0.011 | 0.013 |
| knn_10 | 0.051 | 0.050 | 0.079 | 0.016 | 0.040 |
| knn_15 | 0.155 | 0.169 | 0.183 | 0.024 | 0.090 |
| knn_20 | 0.270 | 0.305 | 0.304 | 0.039 | 0.149 |
| knn_30 | 0.452 | 0.497 | 0.497 | 0.091 | 0.279 |
| delaunay_30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delaunay_50 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delaunay_75 | 0.041 | 0.040 | 0.050 | 0.008 | 0.026 |
| delaunay_none | 0.050 | 0.051 | 0.076 | 0.019 | 0.038 |

## Reading the table
- **Radius 20 um** is too small: 12 to 23% of cells have no neighbor in every section except S6 (3.5%), and the graph shatters into thousands of components.
- **Radius 75 and 100 um** put most edges beyond 50 um (about 55% and 74%), so they mostly measure tissue region, not local niche.
- **kNN** gives exactly k neighbors, no isolated cells and 1 to 2 components, but 1.6 to 8% of the k=10 edges are longer than 50 um (cells in sparse areas get far neighbors).
- **Delaunay** gives about 6 neighbors per cell regardless of cutoff; the 30, 50 and 75 um cutoffs only prune sparse-area edges. Unpruned Delaunay is one component, with 1.5 to 7% of edges over 50 um.
- Radius 50 um mean degree varies 3-fold across sections (16 in S2/S5, 49 in S6), which is the cell-size effect above.

## Notes
- First pass dropped cells whose label was blank (about 2 to 7% of cells); fixed so these remain as `unlabeled` neighbors. Old-hash files exist on the VM and are unused.
- Unannotated SNU21 cells are excluded from the SNU21 graph (they are spatially separate tissue on the slide, see STEP1_REPORT addendum).
