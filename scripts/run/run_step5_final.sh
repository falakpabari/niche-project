#!/bin/bash
# Step 5 follow-up: (1) ablation toward alpha -> 0 on repeat 0; (2) finalists (chosen on repeat 0) on repeats 1-4. Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
ABL="0.02,0.1,euclid,0.1;0.05,0.1,euclid,0.1;0.1,0.1,euclid,0.05"
FIN="0.1,0.1,euclid,0.1;0.1,0.1,euclid,0.25;0.3,0.1,euclid,0.1;0.3,0.1,euclid,0.25"
$PY -W ignore src/07_ot_mapping.py --repeats 0 --configs "$ABL" && $PY -W ignore src/07_ot_mapping.py --repeats 1 2 3 4 --configs "$FIN"
