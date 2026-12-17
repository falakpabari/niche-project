#!/bin/bash
# Waits for the dev encoder run, then: step 9 (SNU25 held-out sections) and step 8 (conformal / outlier, leave-one-patient-out). Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src OMP_NUM_THREADS=4
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
while ! grep -q STEP7_DEV_DONE /mnt/disks/gse311112/niche_transfer/logs/step7_dev.log 2>/dev/null; do sleep 30; done
$PY -W ignore src/20_heldout_sections.py
$PY -W ignore src/18_conformal_outlier.py
echo STEP8_9_DONE
