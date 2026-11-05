# LYNX notes (SNU21): where the graph filter is, and how the H&E was prepared

## Where `cluster_key` drops same-type edges
Repository `azizilab/Lynx` (cloned 2026-11-05, HEAD `8696906`, 2026-11-02). The `lynx` package only re-exports (`lynx/dataset.py` line 3: `from dataset import HeteroDataset, XeniumDataset`); the code is in **`models/dataset.py`, `XeniumDataset.load_graphs`** (`HeteroDataset` inherits it and `HeteroAttnVGAE.evaluate` rebuilds a `HeteroDataset`, so the filter also applies at inference):

| lines | what |
|---|---|
| 59 | `cluster_key` default `None` (set through the `cluster_key=` keyword of the dataset) |
| 77-86 | cluster labels: `pd.Categorical(adata.obs[self.cluster_key]).codes` if `cluster_key` is in `adata.obs`, else Leiden (resolution 0.5) on log-normalized PCA |
| 90-91 | radius-50 neighbor lists (`get_neighbors(..., is_grid=False, r=self.r)`) become `edge_index` through `construct_graph` (the plain radius graph) |
| **93** | comment `# REMOVE same-cell-type edges` |
| 94-95 | `src = edge_index[0]...`, `dst = edge_index[1]...` |
| **97** | `keep = clusters[src] != clusters[dst]   # boolean mask over edges` |
| **100** | `edge_index = edge_index[:, keep]` |
| 103-104 | `edge_weight = edge_weight[keep]` (weighted graphs) |

There is no switch: the filter is unconditional, and with no `cluster_key` it uses the Leiden clusters. `git log -S"REMOVE same-cell-type edges"` shows it was introduced in commit **`b5a0702` "interaction v2" (myersjd, 2026-01-21)**; before that commit `load_graphs` ended at the `construct_graph` call (line 93 of the earlier file), i.e. a plain radius graph. The plain-graph runs here use a copy of the repository (`Lynx_plain`) in which only line 97 is replaced by `keep = np.ones(len(src), dtype=bool)`.

## H&E registration and patches (SNU21, Zenodo 20483420 `SNU21.tiff`)
`src/24_register_he_patches.py`. The TIFF is 25,600 x 54,035 px (JPEG, 10 pyramid levels). The authors' per-cell bounding boxes (`x1, x2, y1, y2`, `imagename = HE_TA3859A_registered.ome`) are in this image's pixel frame; an affine fit of their box centers on the Xenium centroids (95,210 cells) gives 4.7058 px/um = 1 / 0.2125 um per pixel, rotation 0.0003 degrees, no flip, median residual 3.1 um (95th percentile 6.7 um, about the box-center versus centroid offset). A scan over image offsets of the cell-density versus H&E-darkness correlation (25 um bins) peaks at zero shift (rho 0.38; 0.01 at 600 um), so the image is aligned to within the 25 to 50 um resolution of the scan. Patches follow `breast/annotation.py extract_patches(img, coords, P=32)`: image resampled to 1 um/px in the Xenium frame (the breast code indexes the image directly with Xenium um coordinates), per-channel standardization over the whole image, reflect padding, 32 x 32 window centered on each cell, flattened to 3 x 32 x 32 = 3,072 features. QC figure: `figures/he_registration_qc.png`.
