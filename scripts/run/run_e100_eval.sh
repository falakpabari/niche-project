#!/bin/bash
# Evaluations on the 100-epoch SIMVI latents: ceilings, OT/kNN (best config, both holdouts), MLP encoder (both gene sets), 5 repeats. Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
W=/mnt/disks/gse311112/niche_transfer; PY=$W/env/bin/python; SV=$W/data/simvi/simvi_s_e100.parquet; BEST="0.1,0.1,euclid,0.1"
$PY -W ignore src/15_simvi_targets.py --latents simvi_latents_e100.npz --suffix _e100
( OMP_NUM_THREADS=4 $PY -W ignore src/21_mlp_encoder.py --simvi $SV --tag e100 --genes all > $W/logs/mlp_e100_all.log 2>&1; OMP_NUM_THREADS=4 $PY -W ignore src/21_mlp_encoder.py --simvi $SV --tag e100 --genes myeloid63 > $W/logs/mlp_e100_63.log 2>&1 ) &
$PY -W ignore src/07_ot_mapping.py --holdout block  --tag simvi_block_e100  --simvi $SV --repeats 0 1 2 3 4 --configs "$BEST"
$PY -W ignore src/07_ot_mapping.py --holdout random --tag simvi_random_e100 --simvi $SV --repeats 0 1 2 3 4 --configs "$BEST"
wait; echo E100_EVAL_DONE
