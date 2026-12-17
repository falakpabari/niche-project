#!/bin/bash
# Resumable. Usage: bash run_step2.sh [section ...]
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
$PY -W ignore src/01_prepare.py "$@" && $PY -W ignore src/02_graphs.py "$@"
