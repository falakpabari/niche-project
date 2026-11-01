# niche_transfer status

Working dir on VM: `falak-pabari-cll-cpu` (us-central1-b), `/mnt/disks/gse311112/niche_transfer` (disk had 1.2 TB free).
Env: `/mnt/disks/gse311112/niche_transfer/env` (clone of `cll_scrna` + squidpy 1.8.2, moscot 0.5.2, scvi-tools 1.4.2, harmonypy, pybanksy 1.3.5, cellcharter 0.3.7, leidenalg). Freeze in `logs/`.

## Step 0, setup (done 2026-10-30)
- Existing VM used, no new VM created. Boot disk is 95% full, so everything lives on the data disk.
- Env clone + installs: about 2 min. Zenodo download (37 GB, md5 verified): 20:28 to 21:51 UTC.

## Step 1, data (done, awaiting review)
See `STEP1_REPORT.md` (original findings plus the 2026-10-31 addendum). 2026-10-31 session: source-data records downloaded to `data/source_data/` (0.7 GB), TSKGA cloned to `TSKGA/`, authors' labels found (729,307 cells), patient mapping resolved, processed scRNA found on UCSC (not downloaded). VM stopped afterwards. No step 2 work started.

## Not yet run
Steps 2 to 7. Step 5 onward is planned for `falak-pabari-cll-a`; confirm it is idle from the CLL side first.

## Step 2, spatial graphs (done 2026-10-31, awaiting review)
Ran `run_step2.sh` on S1, S2, S5, S6, SNU21 (14 graph settings each, about 2 minutes total). Outputs: `STEP2_REPORT.md`, `results/graph_metrics_468a8a38.csv`, `results/runs.csv`, `figures/graphs_*.png/.pdf`. Code: `src/`, `config.yaml`. Bucket 2 (SNU33, S34) downloaded and md5 verified. Re-run on 2026-11-01 with all 7 sections (hash `64426e85`); see `STEP2_REPORT.md`.

## Step 3, neighbor composition and niches (done 2026-11-01, awaiting review)
Ran `bash run_all.sh` (prepare, graphs, `03_composition_niches.py`) then `04_alt_niches.py` (BANKSY, CellCharter) on all 7 sections (config hash `72afaae2`). About 25 minutes for steps 1 to 3 plus about 12 minutes for the alternatives, CPU VM only. Outputs: `STEP3_REPORT.md`, `results/*_72afaae2.csv`, `figures/niche_composition_heatmap.*`, `figures/niches_<section>.*`. Default graph: Delaunay-50; comparison radius-50 and kNN-10. Default-graph niches: 5 (silhouette 0.08); ARI vs other graphs at most 0.31; cross-patient ARI 0.05 to 0.28; BANKSY/CellCharter median ARI vs composition niches 0.13 / 0.24. Bucket 2 extracted and in the pipeline. UCSC has no raw scRNA counts (STEP1_REPORT addendum 3). Step 4 not started. `falak-pabari-cll-a` not touched.
