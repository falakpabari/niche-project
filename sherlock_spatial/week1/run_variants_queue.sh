#!/bin/bash
# fold-0 variants for both control definitions, one heavy job at a time
cd /mnt/disks/gse311112/niche-project/sherlock_spatial
for c in lowfrac avgcomp; do
  for v in retune retune_dose v1_placebo retune_dose_placebo; do
    echo "=== $v $c $(date +%H:%M:%S)" >> work/07_queue.log
    nice -n 5 env NT=24 work/venv/bin/python -u week1/07_sherlock_variants.py $v $c 0 > work/07_${v}_${c}_rep0.log 2>&1
    tail -3 work/07_${v}_${c}_rep0.log | tr "\r" "\n" | grep -E "DONE|Error" >> work/07_queue.log
  done
done
echo QUEUE_FINISHED >> work/07_queue.log
