#!/bin/bash
# item 1: retune, lowfrac controls, folds 0-4, seeds 0-2 (fold 0 seed 0 already exists)
cd /mnt/disks/gse311112/niche-project/sherlock_spatial
for s in 0 1 2; do for f in 0 1 2 3 4; do
  if [ $s -eq 0 ] && [ $f -eq 0 ]; then continue; fi
  echo "=== retune lowfrac fold $f seed $s $(date +%H:%M:%S)" >> work/queue_item1.log
  SEED=$s nice -n 5 env NT=24 work/venv/bin/python -u week1/07_sherlock_variants.py retune lowfrac $f > work/q1_retune_lowfrac_f${f}_s${s}.log 2>&1
  tail -3 work/q1_retune_lowfrac_f${f}_s${s}.log | tr "\r" "\n" | grep -E "DONE|Error" >> work/queue_item1.log
done; done
echo QUEUE_FINISHED >> work/queue_item1.log
