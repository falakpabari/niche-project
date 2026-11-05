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

## Step 4, consensus niches and floor baselines on SNU21 (done 2026-11-04, awaiting review)
Ran `bash run_step4.sh` (`05_consensus_niches.py`, then `06_baselines.py`), config hash `afea06ee`; about 10 minutes for 05 and 5 minutes for 06 on the CPU VM. Outputs: `STEP4_REPORT.md`, `results/*_afea06ee.csv`, `figures/consensus_*`, `figures/step4_baselines.*`. Changes made as requested: continuous primary metrics (neighbor hit rate, cosine, R2), consensus coarse niches at fixed k = 3, 4, 5, both unannotated-cell treatments (decision: exclude; ARI count vs exclude 0.97 to 0.98, no tissue-edge niche at k <= 5), authors' anatomical labels mapped onto cells as an external level (ARI with consensus niches below 0.1). Baselines (5 spatial-block repeats, ~20.5 to 23% held out): expression-only kNN regression explains 27% of composition variance (R2 0.27), nearest centroid 0.04, cell-type-only 0.00, permuted -1.10; neighbor hit rate about 6x chance but under 1%. `STEP3_REPORT.md` gained the "niches are a continuum" result for both class reports. Bug history: barcode lookup across samples (fixed), config hash invalidation (reporting choices now in an unhashed `reporting` block), cell-type-only baseline lambda (fixed). `falak-pabari-cll-a` not touched. Step 5 not started.

## Step 5, OT mapping of held-out SNU21 myeloid cells (done 2026-11-04, awaiting review)
Ran `run_step5.sh` and `run_step5_final.sh` (`src/07_ot_mapping.py`) on the CPU VM only; `falak-pabari-cll-a` untouched. 298 fused-GW solves with OTT-JAX (moscot's backend) onto 6,000 training landmarks, hierarchical (k = 4 consensus niches first) and flat, Euclidean and Delaunay-50 shortest-path structure, balanced and unbalanced; every solve took 15 to 121 s (none near the 30-minute line; peak RSS 16.6 GB). Outputs: `STEP5_REPORT.md`, `results/step5_ot_011612f9.csv`, `results/step5_ot_d69dc255.csv`, `results/step5_report_pieces.json`, `figures/step5_*.png`. Result: targets (R² > 0.27 and hit rate > 0.009) not both met; best confirmed config (hier, alpha 0.1, epsilon 0.1, tau 0.1) R² 0.239 ± 0.036 and hit 0.0100 ± 0.0027 on repeats 1 to 4 (selected on repeat 0: 0.261, 0.0100) versus kNN regression on the same landmarks 0.255 / 0.0092; the structure term does not help (alpha -> 0.02 is as good); unbalanced transport (tau 0.1 to 0.25) was the largest gain. Not run: diffusion-distance structure, unbalanced + shortest path, full 27k targets, numerical check against moscot. Proposal, docx, slides updated: kNN regression added to the baseline list. Step 6 not started.

## Steps 5b and 6 (done 2026-11-05, awaiting review): ceiling, regimes, positive control, SIMVI, other patients
Reports: `STEP5B_REPORT.md` (new), `STEP5_REPORT.md` (now opens with the finding and the ceiling). CPU VM only; `falak-pabari-cll-a` untouched. Scripts: `src/09_noise_ceiling.py`, `src/07_ot_mapping.py` (`--holdout random`, location error, `--simvi`, `--section`), `src/13_moscot_crosscheck.py`, `src/10a/10b` (SIMVI, own env `simvi_env`), `src/12_scrna_to_xenium.py`, `src/14` to `src/17` (report tables), `run_step5c.sh`, `run_step6.sh`, `run_simvi_eval.sh`.
- Composition ceiling (Spearman-Brown reliability) 0.41 ± 0.10 block, 0.43 random; radius-75 predicts Delaunay-50 at R² 0.44 to 0.45. kNN regression = 66% (block) and 84% (random) of it, OT hierarchical 61% and 73%, best balanced OT 45%.
- Positive control (coordinate recovery, random holdout) fails: alpha 0.5 worse than alpha 0.02; moscot's own solver agrees with the OTT-JAX code (plan correlation 0.93 to 0.99 at epsilon 0.1).
- SIMVI (50 epochs, 63 myeloid/microglia marker genes, 95k cells; spillover genes excluded): spatial-shift ceiling 0.84 to 0.85; kNN 59% / 76%, OT 43% / 62% of it.
- Step 6 (no retuning): other patients reach 43% to 61% of their own ceilings (OT) and 48% to 64% (kNN); scRNA to Xenium mapping fine for SNU18, biased for SNU21 and SNU25, fails confidently for SNU33 (92% of cells in one niche, entropy lower than held-out Xenium).
Peak memory in the longest OT process 16.6 GB. SIMVI training took 8,603 s on CPU while sharing cores.

## LYNX on SNU21 (2026-11-05, Xenium only)
Own environment `lynx_env` on the VM (Python 3.9, torch 2.3.1 CPU, squidpy 1.6.1): LYNX pins versions that cannot coexist with `env` (Python 3.11) or `simvi_env` (in use). Scripts `src/23a_export_lynx_input.py`, `src/23b_run_lynx.py`, `src/23c_lynx_eval.py`; outputs `results/lynx_snu21_*.csv|json`, `figures/lynx_snu21_slide.*`. Native single-modality call `HeteroDataset(adatas_query=None)` fails (`TypeError: 'NoneType' object is not iterable`); runs with a constant 'null' query modality (95,210 cells, 348 genes, fit 21 min on CPU, early stopped). Pseudotime vs distance to the tumor-dominated niche: Spearman -0.03 (all cells), -0.21 (myeloid); association with anatomical labels eta^2 0.24 (0.16 for myeloid). lynx_pseudotime ceiling (Spearman-Brown) 0.97, kNN recovery R2 0.36 (block) / 0.54 (random); lynx_zone split-half agreement 0.93, kNN accuracy 0.74 / 0.75.
