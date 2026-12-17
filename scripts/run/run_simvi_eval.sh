#!/bin/bash
# SIMVI spatial shift as an additional target: ceilings, then the best config and kNN references on both holdout regimes (SNU21). Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python; SV=/mnt/disks/gse311112/niche_transfer/data/simvi/simvi_s.parquet; BEST="0.1,0.1,euclid,0.1"
$PY -W ignore src/15_simvi_targets.py
$PY -W ignore src/07_ot_mapping.py --holdout block  --tag simvi_block  --simvi $SV --repeats 0 1 2 3 4 --configs "$BEST"
$PY -W ignore src/07_ot_mapping.py --holdout random --tag simvi_random --simvi $SV --repeats 0 1 2 3 4 --configs "$BEST"
echo SIMVI_EVAL_DONE
