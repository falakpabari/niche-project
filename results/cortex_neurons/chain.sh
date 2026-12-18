#!/bin/bash
# wait for download, smoke test (QUICK=1), then full run
cd /Users/falakpabari/Desktop/BMCS4480/niche-project-wt
D=notebook_data/seaad/data/SEAAD_MTG_MERFISH.2024-12-11.h5ad
until [ "$(stat -f %z $D)" = "497737587" ]; do sleep 20; done
echo "$(date) download complete" >> results/cortex_neurons/chain.log
cd notebooks
QUICK=1 python3 -u ../results/cortex_neurons/run.py > ../results/cortex_neurons/smoke.log 2>&1
if [ $? -ne 0 ]; then echo "$(date) SMOKE FAILED see smoke.log" >> ../results/cortex_neurons/chain.log; exit 1; fi
echo "$(date) smoke ok" >> ../results/cortex_neurons/chain.log
rm -rf ../results/cortex_neurons/quick ../notebook_data/seaad/data/sections_neurons_quick.pkl
python3 -u ../results/cortex_neurons/run.py > ../results/cortex_neurons/run.log 2>&1
echo "$(date) full run exit $?" >> ../results/cortex_neurons/chain.log
