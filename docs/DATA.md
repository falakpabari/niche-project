# Data

The project uses one public glioblastoma Xenium atlas and four other public spatial datasets. No raw data is committed; this page lists where each dataset comes from, what is not committed, and how the per-patient inputs that the notebooks read are rebuilt.

`notebook_data/snu21/` holds a small derived SNU21 export (13 MB). Sizes below are the sizes of the downloads.

| data | reference | download |
|---|---|---|
| Glioblastoma Xenium atlas, sections S1, S2, S5, S6 and SNU21 | Sonpatki et al., Nat. Commun. (2026) | Zenodo 10.5281/zenodo.17622242 (`SNU21.tar.gz` 1.3 GB; S1 13.5 GB, S2 10.9 GB, S5 5.0 GB, S6 6.5 GB) |
| Glioblastoma Xenium atlas, S34 and SNU33 | same | Zenodo 10.5281/zenodo.18029149 |
| Authors' per-cell annotations (`xenium_4samples_meta.data.csv`) | same | Zenodo 10.5281/zenodo.21929980 |
| Matched scRNA-seq myeloid cells (normalized counts) | same | https://cells.ucsc.edu/multiomic-gbm/scrna |
| Lung cancer, CosMx SMI (8 slides, 5 patients) | He et al., Nat. Biotechnol. 40, 1794 (2022) | `s3://nanostring-public-share/SMI-Compressed/` (NSCLC FFPE dataset page on brukerspatialbiology.com) |
| Mouse brain MERFISH (Zhuang ABCA-1, ABCA-2) | Zhang et al., Nature 624, 343 (2023) | Allen Brain Cell Atlas, `s3://allen-brain-cell-atlas/`, release 20230830 |
| Human cortex MERFISH (SEA-AD) | Gabitto et al., Nat. Neurosci. 27, 2366 (2024) | https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad (498 MB) |
| Breast cancer, Xenium FFPE Rep1 and scFFPE-seq | Janesick et al., Nat. Commun. 14, 8353 (2023) | 10x Genomics Xenium human breast preview dataset; labels and scFFPE-seq from GEO GSE243280 and GSE243275 |

Not committed because of size: all raw data above, the per-patient exports in `notebook_data/patients/` (about 460 MB), the SEA-AD cache, and the transcript table used for the nuclear-count check. The scripts that rebuild the exports are listed under "Inputs" below. Dataset checks made before each external download are in `docs/notes/external_gates.md`.

## Inputs

1. Download the Xenium data, annotations and scRNA from the table above and set the paths in `config.yaml`.
2. `bash scripts/run/run_step2.sh` runs steps 1 and 2 (preparation, graphs); `python3 src/03_composition_niches.py` then builds the composition (step 3).
3. `src/32_export_notebook_data.py`, `src/36_export_patients.py`, `src/37_extract_scrna_full.py` and `src/44_export_step10.py --patients <dir>` write the per-patient files that the notebooks read (`notebook_data/patients/<patient>/`).

## Environment

Python 3.11.5. Install the packages with `pip install -r requirements.txt` in a new virtual environment; the last block of that file lists optional heavy packages used only by the early compute steps (squidpy, moscot, SIMVI, ENVI, BANKSY, CellCharter). All notebooks run on a CPU (an 8-core laptop with 17 GB of RAM was enough); no GPU was used.
