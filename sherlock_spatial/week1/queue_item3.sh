#!/bin/bash
# item 3: set-composition SHERLOCK (retune settings), lowfrac controls, folds 0-4, seeds 0-2; starts after item 1 has finished
cd /mnt/disks/gse311112/niche-project/sherlock_spatial
while ! grep -q QUEUE_FINISHED work/queue_item1.log 2>/dev/null; do sleep 30; done
for s in 0 1 2; do for f in 0 1 2 3 4; do
  echo "=== retune_set lowfrac fold $f seed $s $(date +%H:%M:%S)" >> work/queue_item3.log
  SEED=$s nice -n 5 env NT=24 work/venv/bin/python -u week1/07_sherlock_variants.py retune_set lowfrac $f > work/q3_set_lowfrac_f${f}_s${s}.log 2>&1
  tail -3 work/q3_set_lowfrac_f${f}_s${s}.log | tr "\r" "\n" | grep -E "DONE|Error" >> work/queue_item3.log
done; done
echo QUEUE_FINISHED >> work/queue_item3.log
