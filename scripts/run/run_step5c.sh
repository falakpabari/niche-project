#!/bin/bash
# Random-cell holdout (same held-out counts as the block holdouts) with the structure-term positive control, then the block holdout with the new location-error metric. Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
CTL="0.02,0.1,euclid,0.1;0.1,0.1,euclid,0.1;0.5,0.1,euclid,0.1;0.02,0.01,euclid,0.1;0.1,0.01,euclid,0.1;0.5,0.01,euclid,0.1"
BEST="0.1,0.1,euclid,0.1"
$PY -W ignore src/07_ot_mapping.py --holdout random --tag random --repeats 0 1 2 3 4 --configs "$CTL" && $PY -W ignore src/07_ot_mapping.py --holdout block --tag block2 --repeats 0 1 2 3 4 --configs "$BEST"
