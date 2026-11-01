# Step 1: data facts (Sonpatki et al. Xenium GBM atlas)

Source: Zenodo 10.5281/zenodo.17622242 (CC-BY-4.0), 37 GB, 5 archives, all md5 verified. Downloaded straight to the VM data disk.

## Sections
| Archive | Xenium region_name | Run | Cells | x range (um) | y range (um) | Hard labels? | Score matrix? |
|---|---|---|---|---|---|---|---|
| S1 | 21_083_1 | 230810 | 95,794 | 10,239 | 6,520 | no | no |
| S2 | 21_083_2 | 230810 | 66,067 | 11,456 | 4,358 | partial (34,999 cells) | yes |
| S5 | 21_083_5 | 230810 | 29,959 | 5,429 | 5,770 | no | no |
| S6 | 21_028_6 | 230810 | 71,779 | 6,019 | 5,773 | all cells | yes |
| SNU21 | TA3859A | 20231108 | 651,590 | 11,436 | 23,815 | no | no |

Total 915,189 cells, versus 729,307 annotated cells in the paper. Pixel size 0.2125 um everywhere.

## File formats and contents
- Standard 10x Xenium outputs. S1/S2/S5/S6 are `outs_10x/`; SNU21 is a leaner `SNU21/` folder (no morphology images, no per-section minorCelltype).
- Cell coordinates: yes, all five (`cells.csv.gz`: `x_centroid`, `y_centroid` in um, plus areas and counts).
- Raw counts: yes, `cell_feature_matrix.h5` is int32 counts. It has 541 features (348 "Gene Expression" plus negative control probes/codewords and unassigned codewords), so filter to `Gene Expression`.
- 348-gene list: yes, `gene_panel.json`. All five sections have the identical 348 genes (shared = 348).
- Section/patient ID: only `region_name` in `experiment.xenium`. There is no SNU patient ID in the files. 21_083_1/2/5 look like one patient (three sections), 21_028_6 another, TA3859A (the SNU21 archive) a third. That is 3 apparent IDs, not the paper's 4 (SNU18/21/25/33), and I cannot tell from the files which section is SNU18/25/33.

## Cell-type labels (the main problem)
- No file contains clean hard labels for the section.
- `minorCelltype.csv` (S2, S6) holds 58 per-cell-type score columns plus `max` and `minorcelltype`. The shipped `minorcelltype` has only 12 classes (Art1 ... CD8_TRM, i.e. the first 12 score columns alphabetically). It matches argmax over the first 12 columns only 76% (S2) and 70% (S6) of the time, and has no myeloid class. It is unusable for this project.
- If I take the argmax over all 58 score columns (my inference, not the authors' labels), myeloid-like cells are:
  - S2: 6,472 of 34,999 (Mg_1_3 2,608; Mg_1_1 1,564; Mac_5_1_2 1,376; Mg_prolif 386; Granulocyte 185; Mac_prolif 109; Mac_5_1_3 82; Monocyte 69; DC 40; DC_mig 28; Monocyte_Nc 18; FBMC 7)
  - S6: 22,628 of 71,779 (Mac_5_1_2 7,702; Mac_5_1_3 2,831; Mg_1_1 2,271; Mg_prolif 2,147; Mac_prolif 1,935; Monocyte 1,279; Granulocyte 1,190; Mg_1_3 940; FBMC 772; DC 703; DC_mig 575; Monocyte_Nc 283)
- Mg_1_2 and Mg_4_1 (mentioned in the paper) have no score column.
- S1, S5 and SNU21 (including the 651k-cell section) have no labels at all.
- The authors' 729,307 annotated cells are probably in the separate "Source data" Zenodo record (10.5281/zenodo.18093125) or the Bucket records linked from the description. Not downloaded.

## Matched scRNA-seq (SRA PRJNA1337938)
- 41 runs, 294.5 GB of raw FASTQ-level data, no processed objects in the Zenodo record. Using it needs a Cell Ranger run.
- SNU21: 3 runs (SRR35741740, SRR35741729, SRR35741741 accutase), about 30 GB.
- SNU25: 1 run (SRR35756740, FFPE fixed-probe, 4.4 GB).
- SNU33: core and peri (SRR35741715, SRR35741714) plus two FFPE runs (SRR35756737, SRR35756736).
- SNU18: no runs in this project.
- I could not read Supplementary Data 1 (not in the PDF), so which Xenium patient has a matched sample is inferred from SRA sample names only.

## Decisions needed before step 2
1. Labels: get the authors' labels (source-data record) or accept argmax over the 58 scores?
2. Which section belongs to which patient (SNU18/21/25/33)?
3. scRNA: download and process raw SRA (SNU21/25/33 are about 50 GB) or find processed objects?
4. Patient for steps 4 to 5: SNU21 has the most matched scRNA but its 651k-cell section has no labels.

---
# Addendum (2026-10-31): labels, patient mapping, scRNA, siblings

## The authors' per-cell labels exist
`xenium_4samples_meta.data.csv` in the newer source-data record (Zenodo 21929980, `source_data_files.tar.xz`, 0.47 GB; the older 18093125 has only `xenium_all_samples_metadata.csv`, 357,506 cells) has **729,307 rows**, matching the paper. Columns: `sample, celltype, major, bc (= Xenium cell_id), combine, x1/x2/y1/y2 (H&E image coords, not Xenium centroids), imagename, core_info (= patient)`. Barcodes match local `cells.csv.gz` 100% for S1, S2, S5, S6 and EGFR-4. Use local `x_centroid/y_centroid` for coordinates.

My earlier "argmax of the 58 scores" idea is **wrong**: it agrees with the authors' labels only 25.3% (S2) and 18.1% (S6). Do not use it.

## Patient to section mapping (core_info)
| Patient | Sections (annotated cells) | Myeloid+microglia (authors' labels) | In hand? |
|---|---|---|---|
| SNU18 | S6 (71,779) | 23,539 | yes |
| SNU21 | EGFR-4 (95,210), a subset of the 651,590-cell SNU21 archive (TA3859A) | 34,420 | yes (subset not marked in cells.csv; select by `bc`) |
| SNU25 | S1 (95,794), S2 (66,067), S5 (29,959), S34 (105,182) | 21,183 / 14,102 / 5,633 / 44,635 | S1, S2, S5 yes; **S34 no** (Bucket 2) |
| SNU33 | s1-3 (265,316) | 20,419 | **no** (Bucket 2) |

Totals check: 71,779 + 95,210 + 95,794 + 66,067 + 29,959 + 105,182 + 265,316 = 729,307.
Myeloid-lineage subtypes in the authors' labels: Mac_5_1_2 94,728; Mg_1_1 22,789; Mg_1_3 21,226; Mac_5_1_3 7,750; DC 6,052; Mg_prolif 5,429; Monocyte 3,533; Granulocytes 1,900; Monocyte_nonclassic 524. **Mg_1_2 and Mg_4_1 do not exist in the Xenium labels** (scRNA reference only).

## SNU21 archive
No slide or section column in `cells.csv.gz`. One connected tissue region, x 13 to 11,449 um, y 28 to 23,843 um, 651,588 of 651,590 cells in a single blob at 200 um resolution. Only 95,210 cells (EGFR-4) are annotated, so there is nothing to split; subset by `bc`.

## Explicit cell-type panel
Yes. TSKGA `Fig5/scRef_xeniumPanel.csv`: 348 genes (one row per panel gene), each with `celltype` (52 groups) and `major_celltype` (10 groups) plus 56 reference-profile columns. Genes per major type: Fibroblasts 55, Pericytes 51, Myeloid 44, Endothelial 44, Lymphoid 41, Oligodendrocyte/OPC 36, Neoplastic 28, Microglia 19, Neurons 17, Astrocytes 13. Use this to define neighbor marker genes.

## Matched scRNA: processed objects exist
Not in the source-data record or TSKGA (TSKGA `Fig2/meta_scRNAseq.csv` is metadata only), but the authors' UCSC browser serves the scRNA: `https://cells.ucsc.edu/multiomic-gbm/scrna/` has `matrix.mtx.gz` (1.44 GB), `features.tsv.gz`, `barcodes.tsv.gz`, `meta.tsv` (84 MB; 223,113 cells, `celltype`, `ID1` patient, clinical columns). Not yet downloaded; I have not checked whether the matrix is raw counts or normalized.
scRNA cells per Xenium patient (meta_scRNAseq): SNU18 5,633; SNU21 2,682 (+826 accutase); SNU25 4,550; SNU33 13,863 (+14,505 CITE-seq). So all four have scRNA there, including SNU18, which has no runs in SRA PRJNA1337938.
scRNA `celltype` includes Mg_1_2 (43,394) and Mg_4_1 (10,480), absent from the Xenium labels.
Cell Ranger is therefore not needed. For reference, the SRA route would have been about 55 GB of SRA files for SNU21/25/33, an estimated 10 to 14 hours on this 32-core VM, and the FFPE runs (sample names `CR_..._FP`) look like fixed-RNA profiling needing a probe set that is not on the VM.

## Sibling Zenodo records (listed, not downloaded)
| Record | Content | Size |
|---|---|---|
| 17622242 | Xenium (have): S1, S2, S5, S6, SNU21 | 37.1 GB |
| 18029149 (Xenium Bucket 2) | SNU33.tar (14.86 GB), S34.tar (14.06 GB) | 28.9 GB |
| 20483420 (Xenium Bucket 3) | images only: HE_21-109_registered.ome.tif (2.2), SNU21.tiff (0.29), SNU25_SNU18.tif (16.16) | 18.7 GB |
| 18093125 | source data, older (have) | 0.24 GB |
| 21929980 | source data, newer (have; has the 729,307-cell table) | 0.47 GB |
| 17572905 + Visium Buckets 2 to 8 (17624239, 17636515, 17696234, 17905793, 18007730, 18008803, 18072699) | Visium; bucket 1 is 9 files, 44.2 GB; others not listed | n/a |

## Open items
- `xenium_all_samples_normalised_data.rds` (96 MB) not opened (needs R).
- Patient for steps 4 to 5: SNU25 has the most myeloid cells (85.5k) but its largest section S34 needs the 14 GB Bucket 2 download; SNU21 (34.4k) and S1 (21.2k) are in hand.

---
# Addendum 2 (2026-10-31): the 556k unannotated SNU21 cells, and the UCSC scRNA matrix

## Unannotated SNU21 cells are other tissue on the same slide, not QC failures
Figure: `figures/snu21_annotated_vs_unannotated.png`. The SNU21 archive is a whole slide. The authors' annotated section (EGFR-4, 95,210 cells) is a strip at the top (y 0.3 to 5.3 mm). Below it are about 17 round tissue cores and a long strip on the right: 556,380 cells that are not in the authors' table.
- No unannotated cell lies inside the annotated bounding box; the nearest is 1.4 mm away (5th percentile) and the median is 8.0 mm. None is within 50 um of an annotated cell, so they cannot be graph neighbors of the annotated section. They are excluded from the SNU21 graph.
- Quality: median gene counts 128 (unannotated) vs 317 (annotated); median genes detected 53 vs 91; median cell area 131 vs 298 um2. Fraction with under 10 counts is 1.5% vs 1.2%, so the unannotated cells are lower-depth and smaller but not failures.
- Labelability: a kNN classifier trained on the annotated cells (30 SVD components) gets 83% major-type accuracy on held-out annotated cells; its median confidence is 0.93 on both annotated and unannotated cells. It calls the unannotated cells 70% neoplastic, 10% oligodendrocyte and 4% myeloid. Treat this as a hint only; these cells stay out of the analysis.

## UCSC scRNA matrix (downloaded to `data/ucsc_scrna/`)
`matrix.mtx.gz` is 29,661 genes x 223,113 cells, 390,951,915 non-zeros, values are non-integer on a log scale (minimum 3.62; the value 7.30 recurs for the smallest entries), so it is **normalized, not raw counts**. `meta.tsv` has `nCount_RNA`, `celltype`, `ID1` (patient) and clinical columns. Anything needing raw counts (scANVI) cannot use it directly.

---
# Addendum 3 (2026-11-01): is raw scRNA available?
UCSC does not serve a raw counts file. `dataset.json` for `multiomic-gbm/scrna` gives `unit: "normalized counts"`, and the directory contains only `matrix.mtx.gz`, `features.tsv.gz`, `barcodes.tsv.gz`, `meta.tsv`, UMAP coordinate files and descriptions (probed `rawMatrix`, `raw_matrix`, `counts`, `exprMatrix.tsv.gz`, `raw.mtx.gz`: all 404). The matrix is the only processed scRNA expression found (not in Zenodo source data or TSKGA either).
Consequences: **scANVI cannot use this matrix** (it models raw counts). Mapping will use log-normalized expression on both sides (Xenium counts normalized to 1e4 and log1p; scRNA values as served), which is fine for optimal transport on shared genes. Raw counts would require the SRA runs plus Cell Ranger (about 55 GB for SNU21/25/33), not planned.
Bucket 2 (`SNU33`, `S34`) is extracted (`cells.csv.gz`, `cell_feature_matrix.h5`, `experiment.xenium`, `gene_panel.json`) and in the pipeline: 7 sections, 4 patients.
