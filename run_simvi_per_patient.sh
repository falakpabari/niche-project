#!/bin/bash
# Per-patient SIMVI, evaluated within patient only. Needs the idle VM (gate_check.sh); SNU33 alone is projected at 6 to 14 h on CPU, above the 6 h-per-step limit.
# Each patient gets its own SIMVI model (100 epochs, the same 63 genes, 20 + 20 dims); latents of different patients are NOT comparable and are never pooled. Everything downstream is within patient:
#   ceilings (15) -> encoder within the patient's own section (21: blocks/random holdouts) -> scRNA of the SAME patient encoded by that encoder and compared with the patient's own true shifts (26).
# Usage: bash run_simvi_per_patient.sh snu18|snu25|snu33   (one patient per call; run sequentially or on separate machines)
set -euo pipefail
cd "$(dirname "$0")"; export PYTHONPATH=src
W=/mnt/disks/gse311112/niche_transfer; PY=$W/env/bin/python; SV=$W/simvi_env/bin/python; L=$W/logs
case "$1" in
  snu18) SECS="S6";   PAT=SNU18; IDS="SNU18" ;;           # 71,779 cells, projected 1.6 to 3.6 h
  snu25) SECS="S34";  PAT=SNU25; IDS="SNU25" ;;           # 105,182 cells (largest SNU25 section; S1, S2, S5 are not used for training), projected 2.4 to 5.5 h
  snu33) SECS="SNU33"; PAT=SNU33; IDS="SNU33" ;;          # 265,316 cells, projected 6 to 14 h (CPU, or use a GPU)
  *) echo "usage: $0 snu18|snu25|snu33"; exit 1 ;;
esac
D=simvi_$1; TAG=e100_$1
# gate and lock: never start over another running job, never twice
bash gate_check.sh || { echo "refusing to start: VM busy"; exit 2; }
LOCK=$W/logs/simvi_per_patient.lock; [ -e $LOCK ] && { echo "another per-patient run holds $LOCK"; exit 3; }; echo "$1 $(date)" > $LOCK; trap "rm -f $LOCK" EXIT
# first: export, then a 1-epoch time test (catches errors in the untested multi-section path in minutes, before the long run)
$PY -W ignore src/10a_export_simvi_input.py --sections $SECS --tag $1 > $L/${D}_export.log 2>&1
NT_THREADS=${NT_THREADS:-16} $SV -W ignore src/10b_run_simvi.py --dir $D --time-test --no-delaunay > $L/${D}_timetest.log 2>&1
NT_THREADS=${NT_THREADS:-16} nice -n 10 $SV -W ignore src/10b_run_simvi.py --dir $D --epochs 100 --mae-epochs 15 --out simvi_latents_e100.npz > $L/${D}_train.log 2>&1
$PY -W ignore src/15_simvi_targets.py --dir $D --section $SECS --latents simvi_latents_e100.npz --suffix _e100 > $L/${D}_ceiling.log 2>&1
SVP=$W/data/$D/simvi_s_e100.parquet
for G in all myeloid63 excluded; do
  $PY -W ignore src/21_mlp_encoder.py --simvi $SVP --section $SECS --scrna-ids $IDS --tag $TAG --genes $G --variants knn none mmd --out-suffix "" > $L/${D}_mlp_$G.log 2>&1
done
$PY -W ignore src/26_scrna_shift_eval.py --simvi $SVP --section $SECS --truth-patient $PAT --patients $PAT --tag $TAG --genes all --variants none mmd cmmd --repeats 0 1 2 --out-suffix _$1 > $L/${D}_scrna_agreement.log 2>&1
echo "DONE $1"
