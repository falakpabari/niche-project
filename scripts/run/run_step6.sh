#!/bin/bash
# Step 6 (no tuning): best config from steps 5 and 5c = hierarchical fused GW, alpha 0.1, epsilon 0.1, tau 0.1, Euclidean structure.
# (a) matched scRNA myeloid cells -> Xenium section, per patient; (b) steps 4 and 5 on the other three patients' largest sections. Resumable.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
PY=/mnt/disks/gse311112/niche_transfer/env/bin/python
BEST="0.1,0.1,euclid,0.1"
$PY -W ignore src/12_scrna_to_xenium.py --section SNU21 --patient SNU21 --ids SNU21 SNU21accutase --alpha 0.1 --eps 0.1 --tau 0.1 --method hier
$PY -W ignore src/12_scrna_to_xenium.py --section S6    --patient SNU18 --ids SNU18 --alpha 0.1 --eps 0.1 --tau 0.1 --method hier
$PY -W ignore src/12_scrna_to_xenium.py --section S34   --patient SNU25 --ids SNU25 --alpha 0.1 --eps 0.1 --tau 0.1 --method hier
$PY -W ignore src/12_scrna_to_xenium.py --section SNU33 --patient SNU33 --ids SNU33 --alpha 0.1 --eps 0.1 --tau 0.1 --method hier
for SEC in S6 S34 SNU33; do
  $PY -W ignore src/09_noise_ceiling.py --section $SEC --tag _$SEC
  $PY -W ignore src/06_baselines.py --section $SEC --tag _$SEC
  $PY -W ignore src/07_ot_mapping.py --section $SEC --tag $SEC --holdout block --repeats 0 1 2 3 4 --configs "$BEST"
done
echo STEP6_ALL_DONE
