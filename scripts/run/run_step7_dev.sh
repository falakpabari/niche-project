#!/bin/bash
# MLP encoder experiments on the 50-epoch SIMVI latents (development / sensitivity run): both gene sets, both holdouts, 5 repeats. Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src OMP_NUM_THREADS=4
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python; SV=/mnt/disks/gse311112/niche_transfer/data/simvi/simvi_s.parquet
for G in all myeloid63; do $PY -W ignore src/21_mlp_encoder.py --simvi $SV --tag e50 --genes $G; done
echo STEP7_DEV_DONE
