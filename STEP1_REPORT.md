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
