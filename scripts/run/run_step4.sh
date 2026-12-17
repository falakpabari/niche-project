#!/bin/bash
# Step 4: consensus niches, then baselines. Usage: bash run_step4.sh
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
$PY -W ignore src/05_consensus_niches.py && $PY -W ignore src/06_baselines.py
