# Step 2: spatial graphs (parameterized sweep)

Run: `bash run_all.sh` (steps 1 to 3; resumable; config in `config.yaml`; graph config hash `64426e85`). Squidpy 1.8.2 `spatial_neighbors`, generic coordinates in um. All 14 settings x 7 sections ran with no failures. Metrics: `results/graph_metrics_64426e85.csv`, every metric also in `results/runs.csv`. Graphs (sparse npz) are in `intermediate/graphs/` on the VM (not in git). Figures: `figures/graphs_<section>.png/.pdf` (degree distributions for each graph type, plus radius 50, kNN 10 and Delaunay 50 drawn on an 800 um window of the densest region).

Sections (authors' annotated cells; cells with a blank cell type are kept as `unlabeled` so they stay in the graph; the 556k other cells on the SNU21 slide are excluded): S1 (SNU25) 95,794 cells, 21,183 myeloid+microglia, S2 (SNU25) 66,067 cells, 14,102 myeloid+microglia, S5 (SNU25) 29,959 cells, 5,633 myeloid+microglia, S6 (SNU18) 71,779 cells, 23,539 myeloid+microglia, SNU21 (SNU21) 95,210 cells, 34,420 myeloid+microglia, S34 (SNU25) 105,182 cells, 44,635 myeloid+microglia, SNU33 (SNU33) 265,316 cells, 20,419 myeloid+microglia.

## Result: a fixed 50 um radius is a different neighborhood in every patient
| section (patient) | median NN dist (um) | cell diameter from median area (um) | 50 um in cell diameters |
|---|---|---|---|
| S1 (SNU25) | 15.7 | 22.8 | 2.2 |
| S2 (SNU25) | 16.3 | 23.7 | 2.1 |
| S5 (SNU25) | 16.2 | 23.6 | 2.1 |
| S6 (SNU18) | 9.8 | 14.1 | 3.5 |
| SNU21 (SNU21) | 13.4 | 19.5 | 2.6 |
| S34 (SNU25) | 13.6 | 19.8 | 2.5 |
| SNU33 (SNU33) | 6.8 | 9.3 | 5.4 |

Cell diameter differs 2.6-fold between sections (9.3 to 23.7 um), so 50 um spans 2.1 to 5.4 cell diameters. A fixed 50 um radius therefore captures 16 to 99 neighbors per cell on average depending on the section, a 6.1-fold difference in neighborhood size caused by cell size and tissue density, not by biology. Radius-based neighborhoods are not comparable across patients, which is why the default below is not a fixed radius.

## Default and comparison graphs (decision, 2026-11-01)
- **Default: pruned Delaunay, 50 um edge cap** (`delaunay_50`): mean degree 5.5 to 6.0 in every section (radius 50 varies 6.1-fold), at most 0.7% isolated cells, and no edge over 50 um.
- **SIMVI-matched comparison: radius 50 um** (`radius_50`).
- **Third graph: kNN 10** (`knn_10`).
- The full 14-setting sweep is run everywhere downstream.

## Graph statistics (rows = settings, columns = sections)
### Mean degree
| setting | S1 | S2 | S5 | S6 | SNU21 | S34 | SNU33 |
|---|---|---|---|---|---|---|---|
| radius_20 | 2.8 | 2.3 | 2.3 | 7.8 | 3.6 | 3.8 | 15.9 |
| radius_30 | 7.0 | 6.0 | 6.0 | 17.9 | 8.9 | 9.2 | 36.1 |
| radius_50 | 18.7 | 16.2 | 16.0 | 48.9 | 24.6 | 24.7 | 98.6 |
| radius_75 | 40.1 | 34.9 | 34.4 | 107.7 | 54.2 | 53.3 | 217.1 |
| radius_100 | 69.0 | 60.3 | 59.2 | 187.7 | 94.9 | 91.7 | 379.3 |
| knn_5 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 |
| knn_10 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 |
| knn_15 | 15.0 | 15.0 | 15.0 | 15.0 | 15.0 | 15.0 | 15.0 |
| knn_20 | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 |
| knn_30 | 30.0 | 30.0 | 30.0 | 30.0 | 30.0 | 30.0 | 30.0 |
| delaunay_30 | 4.3 | 4.2 | 4.1 | 5.7 | 5.0 | 5.0 | 5.8 |
| delaunay_50 | 5.7 | 5.7 | 5.5 | 5.9 | 5.8 | 5.8 | 6.0 |
| delaunay_75 | 5.9 | 5.9 | 5.8 | 5.9 | 5.9 | 5.9 | 6.0 |
| delaunay_none | 6.0 | 6.0 | 6.0 | 6.0 | 6.0 | 6.0 | 6.0 |

### Fraction of cells with zero neighbors
| setting | S1 | S2 | S5 | S6 | SNU21 | S34 | SNU33 |
|---|---|---|---|---|---|---|---|
| radius_20 | 0.204 | 0.228 | 0.234 | 0.035 | 0.122 | 0.109 | 0.014 |
| radius_30 | 0.013 | 0.014 | 0.031 | 0.009 | 0.013 | 0.013 | 0.001 |
| radius_50 | 0.001 | 0.002 | 0.007 | 0.003 | 0.003 | 0.003 | 0.000 |
| radius_75 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.000 |
| radius_100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_10 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_15 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| knn_30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delaunay_30 | 0.013 | 0.014 | 0.031 | 0.009 | 0.013 | 0.013 | 0.001 |
| delaunay_50 | 0.001 | 0.002 | 0.007 | 0.003 | 0.003 | 0.003 | 0.000 |
| delaunay_75 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.000 |
| delaunay_none | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### Connected components
| setting | S1 | S2 | S5 | S6 | SNU21 | S34 | SNU33 |
|---|---|---|---|---|---|---|---|
| radius_20 | 27,158 | 21,145 | 9,527 | 3,078 | 15,270 | 14,932 | 5,000 |
| radius_30 | 1,950 | 1,305 | 1,329 | 886 | 2,004 | 1,989 | 218 |
| radius_50 | 270 | 270 | 434 | 426 | 416 | 735 | 83 |
| radius_75 | 79 | 81 | 100 | 110 | 135 | 182 | 29 |
| radius_100 | 25 | 28 | 11 | 30 | 64 | 41 | 15 |
| knn_5 | 3 | 3 | 1 | 2 | 1 | 3 | 3 |
| knn_10 | 1 | 2 | 1 | 1 | 1 | 1 | 2 |
| knn_15 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| knn_20 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| knn_30 | 1 | 1 | 1 | 1 | 1 | 1 | 2 |
| delaunay_30 | 1,950 | 1,305 | 1,329 | 886 | 2,004 | 1,989 | 218 |
| delaunay_50 | 270 | 270 | 434 | 426 | 416 | 735 | 83 |
| delaunay_75 | 79 | 81 | 100 | 110 | 135 | 182 | 29 |
| delaunay_none | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

### Fraction of edges longer than 50 um
| setting | S1 | S2 | S5 | S6 | SNU21 | S34 | SNU33 |
|---|---|---|---|---|---|---|---|
| radius_20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| radius_30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| radius_50 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| radius_75 | 0.535 | 0.537 | 0.534 | 0.546 | 0.547 | 0.536 | 0.546 |
| radius_100 | 0.729 | 0.732 | 0.729 | 0.739 | 0.741 | 0.730 | 0.740 |
| knn_5 | 0.009 | 0.010 | 0.030 | 0.011 | 0.013 | 0.015 | 0.001 |
| knn_10 | 0.051 | 0.050 | 0.079 | 0.016 | 0.040 | 0.031 | 0.002 |
| knn_15 | 0.155 | 0.169 | 0.183 | 0.024 | 0.090 | 0.065 | 0.007 |
| knn_20 | 0.270 | 0.305 | 0.304 | 0.039 | 0.149 | 0.128 | 0.017 |
| knn_30 | 0.452 | 0.497 | 0.497 | 0.091 | 0.279 | 0.288 | 0.044 |
| delaunay_30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delaunay_50 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delaunay_75 | 0.041 | 0.040 | 0.050 | 0.008 | 0.026 | 0.020 | 0.003 |
| delaunay_none | 0.050 | 0.051 | 0.076 | 0.019 | 0.038 | 0.034 | 0.005 |

## Reading the table
- **Radius 20 um** is too small: 1 to 23% of cells have no neighbor depending on the section, and the graph shatters into thousands of components.
- **Radius 75 and 100 um** put most edges beyond 50 um, so they mostly measure tissue region, not local niche.
- **kNN** gives exactly k neighbors, no isolated cells and 1 to 2 components, but some k=10 edges are longer than 50 um (cells in sparse areas get far neighbors).
- **Delaunay** gives about 6 neighbors per cell regardless of cutoff; the cutoffs only prune sparse-area edges. Unpruned Delaunay is one component.
