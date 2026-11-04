#!/bin/bash
# Steps 1-3 for all sections. Resumable. Usage: bash run_all.sh
cd "$(dirname "$0")"; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
$PY -W ignore src/01_prepare.py && $PY -W ignore src/02_graphs.py && $PY -W ignore src/03_composition_niches.py
