#!/bin/bash
# Optional alternative to the per-patient runs: one joint multi-batch SIMVI over several patients, giving cross-patient comparable latents (true targets for leave-one-patient-out).
# Use only with GPU time. Untested beyond SNU21; the joint model changes SNU21's targets too, so every SNU21 number must then be recomputed.
# If used, run this instead of the per-patient runs and recompute all four patients from it (15 per section on the joint latents; 21 per section; 26 and 18 with true shifts for every patient: 26 currently supports one --truth-patient and has to be extended to all four before use; drop the 'proxy' labels only for patients that then have true shifts).
# Needs: a GPU environment for simvi_env (10b_run_simvi.py currently trains with use_gpu=False; change it), then 10a with all sections, 10b with the joint dir, 15 for latents/parquet, and the cross-patient scripts (18, 26 without --section).
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
W=/mnt/disks/gse311112/niche_transfer; PY=$W/env/bin/python; SV=$W/simvi_env/bin/python
$PY -W ignore src/10a_export_simvi_input.py --sections SNU21 S6 S34 SNU33 --tag joint          # about 537k cells; add S1 S2 S5 for all SNU25 sections (about 730k)
NT_THREADS=${NT_THREADS:-16} $SV -W ignore src/10b_run_simvi.py --dir simvi_joint --epochs 100 --mae-epochs 15 --out simvi_latents_joint.npz --no-delaunay
echo "joint latents written to data/simvi_joint/ (batch = section); next: 15 per section, then cross-patient evaluation"
