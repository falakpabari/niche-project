#!/bin/bash
# Queue: SNU25 right after SNU18's agreement run, then SNU33 on CPU (6 to 14 h).
# A failure of one patient does not block the next (each run's first minutes include a 1-epoch time test).
# The VM is left running at the end.
cd "$(dirname "$0")/../.."; W=/mnt/disks/gse311112/niche_transfer; L=$W/logs; Q=$L/simvi_queue.log
log() { echo "$(date '+%F %T') $*" >> $Q; }
log "queue started; waiting for SNU18 pipeline to release the lock"
while [ -e $L/simvi_per_patient.lock ]; do sleep 60; done
grep -q "DONE snu18" $L/simvi_snu18_run.log && log "snu18 finished OK" || log "snu18 did NOT report DONE (check logs); continuing as instructed"
for p in snu25 snu33; do
  log "starting $p"; bash scripts/run/run_simvi_per_patient.sh $p > $L/simvi_${p}_run.log 2>&1 && log "$p finished OK" || log "$p FAILED or refused (see simvi_${p}_run.log)"
done
sleep 120
log "queue finished; VM left running (idle-gate shutdown removed)"
