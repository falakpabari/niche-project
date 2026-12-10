# Easier dataset candidates for neighbor composition

Gate: per-cell labels AND cell coordinates AND at least four donors. No data file was downloaded. Facts come from repository file listings, HTTP HEAD, partial (range) reads of h5ad files on the server, paper full text and APIs. "not verified" means it could not be confirmed. Sources are the [S..] keys, listed under the table.

**Disk note.** This machine had 6.3 GB free at check time, not the 10 GB assumed.

## Candidates

| # | Dataset | Donors | Cells | Gene panel | Cell-type labels | Cell coordinates | Matched dissociated data (same donors?) | Download size | License | Access | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SEA-AD MTG (middle temporal gyrus) MERFISH, aged human cortex, Allen | 27, 69 sections [S1][S2] | 1,887,729 [S1] | 140 genes + 40 blanks [S1][S2] | yes: Class, 24 Subclass, Supertype, mapped from snRNA [S1][S2] | yes: per section; cortical layer on 341,595 cells [S1] | **yes**: snRNA-seq for all 27 MERFISH donors [S1][S3] | 0.50 GB MERFISH; snRNA 11.87 GB, optional, one file per donor [S1][S3] | Allen Institute terms: noncommercial use [S4] | open, no account [S5] | **PASS** |
| 2 | Fang 2022 human cortex MERFISH (MTG and STG) | 4 (2 MTG, 2 STG; surgical and postmortem) [S6] | not verified | 4000 and 250 genes [S7][S8] | in paper (125 populations) [S6]; in files: not verified | in files: not verified | no: compared with a published SMART-seq set [S6] (different donors: not verified) | 13.21 GB, 70 files, includes mouse [S7] | CC0 [S8] | public record; scripted download returned 401 (needs a token), browser download not tested [S9] | **not confirmed** |
| 3a | KPMP / HuBMAP kidney CosMx and Xenium | not verified | not verified | not verified | not verified | not verified | not verified | not verified | not verified | HuBMAP search API returned no kidney Xenium or CosMx dataset [S10]; KPMP files not verified [S11] | **not confirmed** |
| 3b | Kidney Xenium, GSE294965 (Hamburg; not KPMP) | 63 patients: 32 ANCA, 19 lupus, 6 anti-GBM, 6 control [S12] | 3,218,210 [S13] | 480 genes [S13] | yes: `celltype_l1`, 30 types [S13] | yes: `obsm/spatial` [S13] | none in the series [S12] | 4.22 GB, one h5ad (all patients) [S14] | no data license stated on GEO (not verified); paper CC BY 4.0 [S15] | open [S12][S16] | **PASS** |
| 3c | Susztak diabetic kidney CosMx 1k + Xenium 5k | not verified | not verified | 1k and 5k [S17] | annotated [S17] | not verified | not verified | 8.7 GB (search result) [S17] | CC BY 4.0 field, plus a data use agreement [S17] | **restricted**, non-commercial agreement [S17] | not open |
| 4a | 10x Xenium tonsil (2 datasets) | 2 [S18] | 1,349,620 and 864,388 (search result) [S18] | 377 genes [S18] | none provided (not verified, page refused) | in the output bundle (not verified) | not verified | 27.96 and 23.30 GB [S19][S20] | CC BY 4.0 (search result) [S18] | open file server [S19] | **FAIL**: 2 donors |
| 4b | 10x Xenium lymph node (377 preview; 5K) | 1 each (377: search result; 5K: not verified) [S21][S22] | 377,985 and 708,983 (search result) [S21][S22] | 377 and 5K [S21][S22] | not verified | not verified | not verified | 7.38 and 22.56 GB [S23][S24] | 5K: CC BY (search result) [S22]; 377: not verified | open file server [S23] | **FAIL**: too few donors |

10x.com returned HTTP 429, so 10x facts other than file sizes come from search snippets. No further candidate was added; 3b is the verified form of candidate 3.

### Sources

- S1 MERFISH h5ad, read in part: https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad
- S2 Gabitto et al., Nat Neurosci 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC11614693/
- S3 snRNA per-donor listing: https://sea-ad-single-cell-profiling.s3.amazonaws.com/?list-type=2&prefix=MTG/RNAseq/donors_objects/
- S4 https://alleninstitute.org/terms-of-use/
- S5 https://registry.opendata.aws/allen-sea-ad-atlas/
- S6 Fang et al., Science 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC9262715/
- S7 File list: https://datadryad.org/api/v2/versions/196740/files?per_page=100
- S8 https://datadryad.org/dataset/doi:10.5061/dryad.x3ffbg7mw (API: https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.x3ffbg7mw)
- S9 https://datadryad.org/api/v2/files/1817933/download
- S10 https://search.api.hubmapconsortium.org/v3/portal/search (queried for dataset type Xenium and CosMx, organ left kidney)
- S11 https://www.kpmp.org/available-data (lists "spatial transcriptomics"; does not name Xenium or CosMx)
- S12 https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE294965
- S13 h5ad, read in part: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE294nnn/GSE294965/suppl/GSE294965_processed_data.h5ad
- S14 https://ftp.ncbi.nlm.nih.gov/geo/series/GSE294nnn/GSE294965/suppl/
- S15 Sultana et al., Nat Immunol 2025: https://doi.org/10.1038/s41590-025-02291-8 (license from https://api.crossref.org/works/10.1038/s41590-025-02291-8)
- S16 https://zenodo.org/records/23971728 (third-party audit of the GSE294965 labels; states no registration or agreement)
- S17 https://zenodo.org/records/19868428
- S18 https://www.10xgenomics.com/datasets/human-tonsil-data-xenium-human-multi-tissue-and-cancer-panel-1-standard
- S19 https://cf.10xgenomics.com/samples/xenium/1.9.0/Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE/Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE_outs.zip
- S20 https://cf.10xgenomics.com/samples/xenium/1.9.0/Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE/Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE_outs.zip
- S21 https://www.10xgenomics.com/datasets/human-lymph-node-preview-data-xenium-human-multi-tissue-and-cancer-panel-1-standard
- S22 https://www.10xgenomics.com/datasets/preview-data-xenium-prime-gene-expression
- S23 https://cf.10xgenomics.com/samples/xenium/1.5.0/Xenium_V1_hLymphNode_nondiseased_section/Xenium_V1_hLymphNode_nondiseased_section_outs.zip
- S24 https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Human_Lymph_Node_Reactive_FFPE/Xenium_Prime_Human_Lymph_Node_Reactive_FFPE_outs.zip

## Recommendation: SEA-AD MTG MERFISH (candidate 1)

Reasons:
1. Conserved architecture: layered cortex, with layer labels on part of each of the 69 sections.
2. 27 donors (against 4 for GBM), so leave-one-donor-out has real training breadth and a spread of per-donor scores.
3. Matched snRNA-seq for all 27 donors. No other passing candidate has this.
4. Small: one 0.50 GB file holds expression, coordinates, labels and donor ID.
5. Open, no registration or agreement.

Weak points:
- Only 140 genes, picked mainly to tell brain cell types apart. Expect own cell type to be easy and extra niche signal to be modest.
- Labels were transferred from snRNA-seq, not annotated independently in space.
- Aged donors, most with some Alzheimer pathology (4 of 27 are "Not AD"). Disease stage can act as a donor effect.
- Composition follows layer strongly, so report a layer-only or depth-only baseline next to the model. Otherwise a good score may only mean "it found the layer".

**Backup: kidney GSE294965.** Choose it if more genes (480) and patients (63) matter more than matched dissociated data. It is diseased tissue with immune infiltration, so it is likely harder than cortex (a judgment, not tested). It fits on disk (4.22 GB) but leaves only about 2 GB free.

## Download list (SEA-AD)

### Needed (0.50 GB)

| Contents | URL | Bytes |
|---|---|---|
| Per-cell expression, coordinates, labels, donor ID, section, layer, depth | https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad | 497,737,587 |

Fields: `X` (1,887,729 x 180), `var/_index`, `obsm/X_spatial_raw` (same values as `obsm/spatial`), `obs/Donor ID`, `obs/Section`, `obs/Class`, `obs/Subclass`, `obs/Supertype`, `obs/Supertype confidence`, `obs/Layer annotation`, `obs/Depth from pia`.

It is one file for all donors, already under 5 GB, so no subsetting is needed. The folders per donor in the same bucket hold images (up to about 29 GB each) and transcript tables; do not download them.

### Pre-processing

1. Drop the 40 `Blank-*` columns, leaving 140 genes.
2. **Fix expression before use.** `X` is not uniform. Most cells are raw integer counts, but some are log transformed (probe of one cell per section: 3 of 69 non-integer, from donors H20.33.015 and H21.33.031; 12% of the first 200,000 rows had non-integer values). The file labels `X` as `ln(Spots per 10K +1)`, which does not match. In the two non-integer cells tested, `2^x - 1` divided by its smallest positive value gave whole numbers, so counts look recoverable. Check every cell; recover or drop those that fail, then normalize all the same way.
3. Build the Delaunay graph separately for each `Section`. Coordinates look like micrometers (median nearest neighbor 13.4 in one section; the unit is not stated in the material read). Cut very long edges.
4. Build the graph on all cells, then use as centre cells only those with a layer label starting with `L` (341,595 cells, all 69 sections, all 27 donors). Blank or missing layer means outside the annotated cortical area.
5. Use `Subclass` (24 types) as the composition target; consider merging rare neuron types.
6. Memory: load `X` in chunks as float32 (about 1.1 GB for 140 genes); do not load the full float64 matrix (about 2.7 GB).
7. Whether low quality cells were removed before release (which would leave gaps in the graph) is not verified.

### Optional: matched snRNA-seq (27 files, 11,874,166,868 bytes, 11.87 GB)

Not needed for the main task. Each file has all 36,601 genes (all 140 panel genes confirmed present in one donor file), raw counts in `layers/UMIs`, and `obs` Donor ID, Class, Subclass, Supertype. To stay under 5 GB: download one donor, keep the 140 genes and the labels, write a small file, delete the original, repeat. Peak use stays under 1 GB. Keeping all 27 originals would not fit on this disk.

For cell-type proportions only (no expression), the metadata table is enough: https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/SEAAD_MTG_RNAseq_final-nuclei_metadata.2026-06-22.csv (1,153,185,413 bytes).

| Donor | URL | Bytes |
|---|---|---|
| H20.33.001 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.001_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 570,191,260 |
| H20.33.004 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.004_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 634,548,910 |
| H20.33.012 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.012_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 465,545,482 |
| H20.33.015 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.015_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 500,209,350 |
| H20.33.025 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.025_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 659,836,005 |
| H20.33.035 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.035_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 269,773,536 |
| H20.33.040 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.040_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 342,507,626 |
| H20.33.044 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H20.33.044_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 419,626,326 |
| H21.33.001 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.001_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 430,047,129 |
| H21.33.005 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.005_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 378,771,655 |
| H21.33.006 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.006_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 600,707,362 |
| H21.33.011 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.011_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 536,584,008 |
| H21.33.012 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.012_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 447,032,487 |
| H21.33.013 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.013_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 325,285,495 |
| H21.33.014 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.014_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 422,154,688 |
| H21.33.015 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.015_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 521,239,270 |
| H21.33.016 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.016_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 324,661,542 |
| H21.33.019 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.019_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 726,991,627 |
| H21.33.021 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.021_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 290,534,391 |
| H21.33.022 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.022_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 523,838,898 |
| H21.33.023 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.023_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 478,551,512 |
| H21.33.025 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.025_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 319,465,793 |
| H21.33.028 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.028_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 313,297,935 |
| H21.33.031 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.031_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 354,427,237 |
| H21.33.032 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.032_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 448,061,112 |
| H21.33.038 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.038_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 184,778,487 |
| H21.33.040 | https://sea-ad-single-cell-profiling.s3.amazonaws.com/MTG/RNAseq/donors_objects/H21.33.040_SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad | 385,497,745 |

## Not verified

- Fang 2022: cell count, and whether labels and coordinates are in the Dryad files (the README needs a token or a browser download).
- KPMP / HuBMAP kidney CosMx and Xenium: donors, cells, panel, labels, access.
- GSE294965: data license; label quality (a third party published an audit, S16, not read in full).
- 10x tonsil and lymph node: labels, file contents, and the facts marked "search result".
- SEA-AD: coordinate unit, cell filtering, and how many cells in total have non-integer expression.
