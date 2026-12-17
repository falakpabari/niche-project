#!/bin/bash
# Step 5: expanded screening on repeat 0, then the specified small grid on repeats 1-4. Resumable. Usage: bash run_step5.sh
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
$PY -W ignore src/07_ot_mapping.py --repeats 0 --grid expand && $PY -W ignore src/07_ot_mapping.py --repeats 1 2 3 4 --grid small
