#!/bin/bash
# Spillover ablation (63 myeloid/microglia genes as the only input) for the held-out-section test and the leave-one-patient-out conformal analysis.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src OMP_NUM_THREADS=4
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
$PY -W ignore src/20_heldout_sections.py --genes myeloid63
$PY -W ignore src/18_conformal_outlier.py --genes myeloid63
echo SPILL_DONE
