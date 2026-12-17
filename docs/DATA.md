# Data

The project uses one public glioblastoma Xenium atlas and four other public spatial datasets. No raw data is committed. `bash scripts/download.sh` fetches every raw file below (it prints each file and its size first, and refuses any file over 5 GB unless called with `--yes-large`); `scripts/prepare_*.py` rebuild the derived arrays from them. Sizes are download sizes.

| dataset | reference | link | files used |
|---|---|---|---|
| Glioblastoma Xenium atlas, S1, S2, S5, S6, SNU21 | Sonpatki et al., Nat. Commun. (2026) | Zenodo [10.5281/zenodo.17622242](https://zenodo.org/records/17622242) | `cells.csv.gz`, `cell_feature_matrix.h5`, `experiment.xenium`, `gene_panel.json` of each section (archives: SNU21 1.3 GB; S1 13.5 GB, S2 10.9 GB, S5 5.0 GB, S6 6.5 GB) |
| Glioblastoma Xenium atlas, S34, SNU33 | same | Zenodo [10.5281/zenodo.18029149](https://zenodo.org/records/18029149) | same files (S34 14.1 GB, SNU33 14.9 GB) |
| Authors' per-cell annotations and source data | same | Zenodo [10.5281/zenodo.21929980](https://zenodo.org/records/21929980) | `source_data_files.tar.xz` (0.47 GB), of which `xenium_4samples_meta.data.csv` and the anatomical-feature bins |
| Matched scRNA-seq (SNU18, SNU21, SNU25, SNU33) | same | [cells.ucsc.edu/multiomic-gbm/scrna](https://cells.ucsc.edu/multiomic-gbm/scrna) | `matrix.mtx.gz` (1.4 GB), `features.tsv.gz`, `meta.tsv` (84 MB) |
| Xenium panel table | Sonpatki et al. | github.com/nameetas/TSKGA | `Fig5/scRef_xeniumPanel.csv` |
| Lung cancer, CosMx SMI (8 slides, 5 patients) | He et al., Nat. Biotechnol. 40, 1794 (2022) | `s3://nanostring-public-share/SMI-Compressed/` (NSCLC FFPE dataset page on brukerspatialbiology.com) | the eight `<slide> SMI Flat data.tar.gz` archives (1 to 2 GB each; counts, metadata and FOV files are kept) and `All SMI Giotto object.tar.gz` (0.9 GB, cell labels) |
| Mouse brain MERFISH (Zhuang ABCA-1, ABCA-2) | Zhang et al., Nature 624, 343 (2023) | Allen Brain Cell Atlas, `s3://allen-brain-cell-atlas/`, release 20230830 | annotated cell metadata and `Zhuang-ABCA-<n>-raw.h5ad` (1.2 GB each) |
| Human cortex MERFISH (SEA-AD) | Gabitto et al., Nat. Neurosci. 27, 2366 (2024) | [SEAAD_MTG_MERFISH.2024-12-11.h5ad](https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad) | the h5ad (498 MB; 27 donors, 69 sections) |
| Breast cancer, Xenium FFPE Rep1 and scFFPE-seq | Janesick et al., Nat. Commun. 14, 8353 (2023) | 10x Genomics Xenium human breast preview dataset; GEO GSE243280 (labels) and GSE243275 (scFFPE-seq) | `cell_feature_matrix.h5` (12 MB), `cells.csv.gz` (8 MB), `GSM7780153_Xenium_R1_Fig1-5_supervised.csv.gz`, `GSM7782698_count_raw_feature_bc_matrix.h5` (the 9.9 GB `outs.zip` is not needed) |

## Where files go

`scripts/download.sh` writes the glioblastoma data below `data/` (`zenodo_*/`, `extracted/`, `source_data/`, `ucsc_scrna/`, `TSKGA/`) and the external datasets below `notebook_data/<dataset>/` (`nsclc/raw/`, `brain/raw/`, `seaad/data/`, `breast/data/`). All of these paths are git-ignored. The Xenium archives are extracted with GNU tar down to the four files per section listed above.

## Committed and not committed

Committed: `notebook_data/snu21/` (13 MB; the SNU21 arrays the notebooks read, without `xenium_expr.npy`), `notebook_data/breast/scffpe_myeloid_selected.npz`, and all tables in `results/`.

Not committed, because of size: all raw data above; `notebook_data/snu21/xenium_expr.npy` (48 MB); `notebook_data/patients/` (about 460 MB); `notebook_data/<dataset>/data/` of the external datasets; `data/` (intermediates: AnnData files, graphs, niche tables, SIMVI input and latents); the SEA-AD cache; the Xenium transcript table used for the nuclear-count check (`transcripts.csv.gz`, Zenodo 17622242).

## Regenerating the derived arrays

```
bash scripts/download.sh
python scripts/prepare_scrna.py --config config.yaml --out .
python scripts/prepare_gbm.py --config config.yaml --out .
python scripts/prepare_external.py --config config.yaml --out .
```

- `prepare_scrna.py` keeps the matched myeloid scRNA cells on the 347 panel genes (`data/scrna/`).
- `prepare_gbm.py` runs the glioblastoma pipeline; the steps `export_snu21`, `export_patients` and `export_context_inputs` write `notebook_data/snu21/`, `notebook_data/patients/<patient>/` and `notebook_data/patients/<patient>/step10/`. `--steps name,name` runs a subset; the step list and outputs are in [REPRODUCE.md](REPRODUCE.md).
- `prepare_external.py` compacts the lung CosMx and mouse brain downloads (steps `lung_labels`, which needs R with data.table, `lung_compact`, `brain`) into `notebook_data/nsclc/data/` and `notebook_data/brain/data/`, and counts nuclear transcripts of SNU21 (`nuclear_counts`, from the SNU21 Xenium archive; needs `export_patients` first). The SEA-AD and breast notebooks read their downloads directly.

`config.yaml` holds the section-to-patient map, graph, niche and holdout settings; `paths.root` is overridden by `--out`.

## Environment

Python 3.11.5. `pip install -r requirements.txt` in a new virtual environment; the last block of that file lists optional heavy packages (squidpy, moscot, SIMVI, ENVI, BANKSY, CellCharter) used only by the compute steps, and SIMVI needs its own environment. All notebooks run on a CPU; no GPU was used.
