#!/bin/bash
# Four full LYNX runs on SNU21 (Xenium + H&E patches vs the null-query ablation; repo graph vs plain radius graph). Resumable (skips finished runs).
cd "$(dirname "$0")/../.."; W=/mnt/disks/gse311112/niche_transfer; PY=$W/lynx_env/bin/python; export OMP_NUM_THREADS=8
run() {  # name query filter
  [ -f $W/data/lynx/$1_log.json ] && { echo "skip $1"; return; }
  if [ "$3" = off ]; then export PYTHONPATH=$W/Lynx_plain; else unset PYTHONPATH; fi
  $PY -W ignore src/23b_run_lynx.py --query $2 --epochs 500 --subgraphs 16 --threads 8 --out $1 > $W/logs/$1.log 2>&1; echo "finished $1 $(date +%T)"
}
run lynx_he_on he on; run lynx_null_on null on; run lynx_he_off he off; run lynx_null_off null off
echo LYNX_HE_ALL_DONE
