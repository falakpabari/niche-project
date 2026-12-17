#!/bin/bash
# Controls before the numbers are final, in priority order. Jobs 1-3 run in parallel (4 threads each); LYNX seeds last (8 threads, after they finish).
#  A. scRNA agreement for the MLP +/- MMD: 18 (leave-one-patient-out composition, flags, conformal widths, Wasserstein / mean difference) and 26 (SIMVI shift; SNU21 truth, others proxy)
#  B. depth control: 18 with Xenium thinned to SNU33's depth, and to each patient's scRNA-like detection level (+ 3 extra dose points, variant none, 3 repeats)
#  C. circularity control: MLP on the genes SIMVI never saw (already run: 21_mlp_encoder.py --genes excluded --tag e100, results/step7_mlp_e100_excluded.csv)
#  D. LYNX null-query seeds 43, 44
cd "$(dirname "$0")/../.."; export PYTHONPATH=src
W=/mnt/disks/gse311112/niche_transfer; PY=$W/env/bin/python; LY=$W/lynx_env/bin/python; SV=$W/data/simvi/simvi_s_e100.parquet; L=$W/logs
( OMP_NUM_THREADS=4 $PY -W ignore src/18_conformal_outlier.py --genes all --tag _native > $L/ctrl_A18.log 2>&1; echo "finished A18 $(date +%T)"
  OMP_NUM_THREADS=4 $PY -W ignore src/18_conformal_outlier.py --genes all --thin snu33 --tag _thin_snu33 > $L/ctrl_B_snu33.log 2>&1; echo "finished B snu33 $(date +%T)" ) &
( OMP_NUM_THREADS=4 $PY -W ignore src/26_scrna_shift_eval.py --simvi $SV --tag e100 --genes all > $L/ctrl_A26_all.log 2>&1; echo "finished A26 all $(date +%T)"
  OMP_NUM_THREADS=4 $PY -W ignore src/26_scrna_shift_eval.py --simvi $SV --tag e100 --genes myeloid63 > $L/ctrl_A26_63.log 2>&1; echo "finished A26 63 $(date +%T)"
  OMP_NUM_THREADS=4 $PY -W ignore src/18_conformal_outlier.py --genes all --thin scrna --tag _thin_scrna > $L/ctrl_B_scrna.log 2>&1; echo "finished B scrna $(date +%T)" ) &
( for t in 220 100 60; do OMP_NUM_THREADS=4 $PY -W ignore src/18_conformal_outlier.py --genes all --thin $t --variants none --repeats 3 --tag _thin_$t > $L/ctrl_B_$t.log 2>&1; echo "finished B thin $t $(date +%T)"; done ) &
wait
for s in 43 44; do
  [ -f $W/data/lynx/lynx_null_on_s${s}_log.json ] || OMP_NUM_THREADS=8 $LY -W ignore src/23b_run_lynx.py --query null --epochs 500 --subgraphs 16 --threads 8 --seed $s --out lynx_null_on_s$s > $L/lynx_null_on_s$s.log 2>&1
  $LY -W ignore src/23c_lynx_eval.py lynx_null_on_s$s > $L/lynx_null_on_s$s.eval.log 2>&1; echo "finished lynx seed $s $(date +%T)"
done
echo CONTROLS_DONE
