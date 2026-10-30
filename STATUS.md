# niche_transfer status

Working dir on VM: `falak-pabari-cll-cpu` (us-central1-b), `/mnt/disks/gse311112/niche_transfer` (disk had 1.2 TB free).
Env: `/mnt/disks/gse311112/niche_transfer/env` (clone of `cll_scrna` + squidpy 1.8.2, moscot 0.5.2, scvi-tools 1.4.2, harmonypy, pybanksy 1.3.5, cellcharter 0.3.7, leidenalg). Freeze in `logs/`.

## Step 0, setup (done 2026-10-30)
- Existing VM used, no new VM created. Boot disk is 95% full, so everything lives on the data disk.
- Env clone + installs: about 2 min. Zenodo download (37 GB, md5 verified): 20:28 to 21:51 UTC.

## Step 1, data (download and inspection done, awaiting review)
See `STEP1_REPORT.md`. No step 2 work started.

## Not yet run
Steps 2 to 7. Step 5 onward is planned for `falak-pabari-cll-a`; confirm it is idle from the CLL side first.
