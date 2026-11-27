# Dataset candidates for the two open problems

Nothing was downloaded. Facts come from landing pages, Zenodo and CELLxGENE API metadata, Europe PMC full text and HTTP HEAD sizes. "Verified" below means the Zenodo record metadata was checked directly (file list, size, license, access); everything else is from secondary reports and is marked "reported". "Not found" means it could not be found, not that it does not exist. The 10x.com dataset pages returned HTTP 429, so 10x facts come from search snippets, the 10x file server and HEAD requests.

**The two open problems.** P1: cross-patient transfer (more patients with per-cell labels and true neighborhoods, ideally the same panel). P2: biology outside the panel (a spatial set with a much larger panel, true neighborhoods, per-cell labels, and a dissociated counterpart).

## Corrections to the premises

- **CosMx 1000-plex GBM, Nat Commun 2024, "10 tumors":** the paper is Harwood et al. (doi 10.1038/s41467-024-52167-y). It profiled 11 patients overall, but CosMx covers 5 tumors (Results) or 6 samples (Methods). The panel is the 1000-plex Universal Cell panel, stated as 960 genes in the text. "About 650 genes the model never saw" is not verified: it depends on the overlap with the 347 panel genes, which needs the gene list.
- **Breast Xenium 5K with scFFPE-seq from the same tissue:** not found. The Xenium Prime 5K FFPE breast dataset (5,001 + 100 genes, 699,110 cells, one block, CC BY 4.0 per snippet) has no matched scRNA. The breast set with matched scFFPE is Janesick et al. 2023, whose Xenium panel is 313 genes with one matched patient.
- **Radionecrosis Xenium GBM, Neuro-Oncology 2026:** it uses the off-the-shelf 266-gene Human Brain panel, not 347/348 (the 348-gene panel is the Sonpatki atlas panel), and the data are "available upon reasonable request" (preprint statement).

## Candidates

| # | Dataset | Panel | Patients | Cells | Labels | Dissociated side | Size | License | Access | Fits |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | CosMx GBM, Harwood 2024, Zenodo 10521687 (verified) | 1000-plex (960 per text) | 5 or 6 tumors (of 11 patients) | about 48k (inferred) | manual clusters in the paper; **whether labels and coordinates are inside the zip: not found** | none matched; GBmap as external reference | 6.4 GB zip + 13 MB gene list xlsx (verified) | data CC BY 4.0, article CC BY-NC-ND | open | P2 mainly |
| 2 | CosMx GBM, Acta Neuropathol Commun 2025, Zenodo 16957940 (verified) | 1000-plex + 30 custom | 8 patients, 1 section each (record shows 4 files, A to D) | not reported | malignant states plus astrocytes, oligodendrocytes/OPC, endothelial, pericytes, fibroblasts, microglia, macrophages, T cells (closest to our 11 types); in-file availability not found | none matched | 19.9 GB, 4 zips (verified) | data CC BY 4.0 | open | P1 and P2 |
| 3 | Core-to-edge GBM, bioRxiv 10.1101/2025.04.04.647096, Zenodo 15014838 (verified) | Xenium panel size not found | 9 patients Visium (22 samples), 6 also Xenium (reported) | not found | broad cell types in Xenium Seurat objects (reported) | matched scRNA reference rds, 1.76 GB (reported) | 49.3 GB, 35 files (verified) | CC BY 4.0 | open | P1; P2 only if the panel is large |
| 4 | GBmap, Neuro-Oncology 2025, CELLxGENE collection 999f2a15 | full transcriptome | core about 110 patients, extended 240 | 338k core, 1.14M extended | TAM-BDM and TAM-MG states, DC, others | this is the dissociated side (unpaired with any spatial set) | 8.1 GB core h5ad, 11.2 GB extended | article CC BY 4.0; collection license field empty | open | P2 (dissociated side) |
| 5 | CRC, Oliveira 2025 Nat Genet: Visium HD + Xenium 422 + Flex, GEO GSE280318 | Visium HD whole transcriptome (bins), Xenium 422 | 5 patients (Xenium 4, Flex 8 sections) | scRNA 260k | atlas annotated by authors; macrophage subsets (SELENOP+, SPP1+) | Flex from the same FFPE blocks | not found | paper CC BY-NC-ND; dataset license not verified | open | P2 in a different tissue |
| 6 | Breast, Janesick 2023: Xenium 313 + scFFPE + Visium CytAssist, GSE243280 | 313 (Visium 18.5k) | 1 matched patient (2 blocks) | Xenium 167k + 119k | 17 clusters, two macrophage clusters | scFFPE from the same block | about 10 GB per replicate | paper CC BY 4.0 | open | GBM-specificity check only |
| 7 | Xenium Prime 5K FFPE breast (10x) | 5,001 + 100 | 1 block | 699k | none from 10x | none | 41 GB (HEAD) | CC BY 4.0 (snippet) | open | P2 only with an external reference |
| 8 | Radionecrosis Xenium GBM (Seferbekova 2026) | 266 | 9 patients, 10 samples | 1.19M | in paper | not found | n/a | preprint CC BY-NC 4.0 | **on request, not public** | P1 only if obtained; panel does not match |
| 9 | Heidelberg glioma TMA | 344 custom (abstract); 5,096-gene validation mentioned | 284 patients, 310 cores | not found | not found | not found | n/a | n/a | **not public**; contact the group | P1 at scale, if released |
| 10 | Greenwald 2024, Zenodo 12624860 | Visium spots, CODEX protein | 13 GBM | spots | spot-level | none | 25 GB | CC BY 4.0 | open | does not help (spots, no MERFISH found) |

In hand and unused: the annotation table covers 7 sections from the 4 patients (SNU25 has 4 sections, only S34 is used). So there are no extra patients in the Sonpatki deposit, but there are extra sections of SNU25 for a leave-one-section-out check.

## Ranking against the open problems

**P2 (biology beyond the panel).**
1. **CosMx Harwood (1) with GBmap (4) as the dissociated side.** The only open GBM set with about 1000 genes at single-cell resolution and true neighborhoods. It answers the biology question directly, in the right tissue. Risks: unpaired dissociated side (different patients, so the test is at population level, not per tumor); labels and coordinates unverified inside the zip; CosMx and Xenium chemistry differ; labels must be mapped to the 11 types, with malignant states collapsed to neoplastic; 5 to 6 tumors only.
2. **CosMx Acta Neuropathol (2)**, same design, and its label vocabulary is closer to ours. The record shows 4 of 8 patients, so the upload may be partial.
3. **CRC (5)**: whole-transcriptome Visium HD with matched Flex gives the strongest paired design, but it is colorectal, FFPE and bin-level, and it tests whether the method works outside GBM rather than the GBM biology.
4. Breast (6, 7): small panels or no scRNA; not for P2.

**P1 (cross-patient).**
1. **CosMx (1) plus (2): up to about 13 more patients** (possible overlap not checked), with a different platform and a larger panel, so the gene overlap with the 347 must be computed before any reuse. They test transfer across platforms, not just patients.
2. **Core-to-edge (3)**: 9 patients with a matched scRNA reference, but the Xenium panel is unknown; the paper's Methods should say before any 49 GB download.
3. **SNU25 sections S1, S2, S5** (in hand): leave-one-section-out within one patient; cheap, but it is not a new patient.
4. Radionecrosis (8) and Heidelberg (9): the most patients, but not public; email the groups.

## Recommendation

Pick **CosMx Harwood (1) with GBmap core (4)**, and add (2) if (1) is too small. Before committing to the full downloads, three small checks: (a) the 13 MB gene list xlsx, to compute the overlap with the 347 genes and count the held-out genes; (b) a range request of the zip's central directory (file names only, no full download) to see whether labels, coordinates and tumor IDs are inside; (c) the GBmap raw-counts layer in the CELLxGENE h5ad metadata. If (b) shows no labels or coordinates, the CosMx route needs the authors' annotation and ranks below the core-to-edge set.

## Not verified

Total cells for (1) and (2); whether (1) and (2) share patients; the Xenium panel and Xenium cell count of (3); file sizes and dataset licenses of (5); whether the 960 versus 1000 gene count matters for overlap; whether GBmap shares patients with the CosMx cohorts (the cohort is Danish; no evidence of overlap found).

## Addendum: the two CosMx deposits, checked from file names, headers and a few MB of transcripts

Only file names, table headers and the first 4 to 5 MB (compressed) of `molecules.csv` of one sample per deposit were read (range requests; nothing extracted to disk except two small gene-list workbooks). The earlier "gene list" xlsx in the Harwood record (`raw_data_filtered_genes.xlsx`) is a **GeoMx** workbook (6,904 targets, 309 ROI segments, 4 slides), not CosMx.

| | Harwood 2024 (Zenodo 10521687) | Acta Neuropathol Commun 2025 (Zenodo 16957940) |
|---|---|---|
| Samples in the deposit | 3 (A, B, C); paper: 5 or 6 tumors | 4 (A to D); paper: 8 patients ("will be deposited", so likely partial) |
| Patient or tumor metadata | none in the files; sample-to-tumor mapping unknown | none in the files; sample-to-patient mapping unknown |
| Per-cell labels | none | none (paper: patient-specific clustering, Baysor segmentation, count matrix and metadata kept by the authors, not deposited) |
| Per-cell matrix | none; transcript table `molecules.csv` with columns fov, cell_ID, x/y global and local px, z, target, CellComp (cell_ID 0 = unassigned), so per-cell counts can be built | same layout |
| Cell polygons or centroids | none (centroids would be mean transcript positions) | none |
| Panel | 990 genes + 19 negative probes (1,009 targets) | the same 990 genes + 19 negative probes (identical set) |
| Published Bruker list | 864 of 990 are in the published 1000-plex Universal Cell Characterization list (LBL-11178-04: 960 core + 50 add-on rows); 125 genes are not in it (renamed symbols, a replaced add-on and custom genes, e.g. ACE2, AQP4, CCL3, CXCL2); 96 core genes of the published list are absent. So it is the 1000-plex panel with a modified add-on, and the list version used cannot be identified from the public file | same |
| Overlap with our 347 | 146 genes in; **844 outside**; 201 of our 347 not on the panel | same |
| E2 markers on CosMx | in both panels: VEGFA, HILPDA, CD163, MRC1, P2RY12, CX3CR1; **outside our panel: SLC2A1, NDRG1** (hypoxia); not on CosMx: BNIP3, TMEM119 (ours only), CA9, LYVE1, F13A1 | same |
| Verified outside-panel genes of C4 present | SLC2A1, NDRG1 only (CA9, LYVE1, SALL1 absent); FABP5, SPP1, LGALS3 present but outside C4's kept lists | same |
| Download | zip 6.4 GB; the three `molecules.csv` are 0.75 GB compressed (3.04 GB uncompressed), the rest is images | four zips 19.9 GB; the four `molecules.csv` are 0.86 GB compressed (3.46 GB uncompressed) |
| Estimated working days to neighbor composition per myeloid cell | about 4 to 5 | about 5 to 6; both together about 6 to 8 (the second reuses the pipeline) |
| License | CC BY 4.0 (record) | CC BY 4.0 (record) |

Estimate basis (one person, local CPU, assumptions not measured): per-cell matrix from transcripts and QC 0.75 d; pixel to micron conversion and Delaunay graph 0.25 d (the CosMx pixel size is not stated in the deposit and must be confirmed); clustering and annotation into the 11 types, including neoplastic versus non-neoplastic without CNV information, 2 to 3 d and the main risk; compositions, myeloid selection and QA 0.5 d.

**What this does to the held-out-marker test.** With true ground truth outside the panel, only the **hypoxia** set can be tested (SLC2A1, NDRG1). The perivascular and homeostatic microglia E2 markers are either already in the panel or absent from CosMx. For those two sets a CosMx test would be within-CosMx (hold the genes out of the model) rather than outside the Xenium panel.

**Recommendation.** Acta (Zenodo 16957940): one more sample than Harwood, an 8-patient study with a label vocabulary (endothelial, pericytes, fibroblasts, microglia, macrophages, malignant states) that is closest to the 11 types, and the same panel and format, so Harwood can be added later at a lower marginal cost. Both need the own annotation, and the useful download is under 1 GB per deposit if only `molecules.csv` is extracted by range.
