#!/bin/bash
# Queue: SNU25 right after SNU18's agreement run, then SNU33 on CPU (6 to 14 h), then stop the VM.
# Each launch waits for the idle gate (gate_check.sh: no other heavy job); nothing is started over another job. A failure of one patient does not block the next (each run's first minutes include a 1-epoch time test).
# The final shutdown happens only if nothing but this queue was running; if another job is present the VM is left up and this is logged.
cd "$(dirname "$0")"; W=/mnt/disks/gse311112/niche_transfer; L=$W/logs; Q=$L/simvi_queue.log
log() { echo "$(date '+%F %T') $*" >> $Q; }
log "queue started; waiting for SNU18 pipeline to release the lock"
while [ -e $L/simvi_per_patient.lock ]; do sleep 60; done
grep -q "DONE snu18" $L/simvi_snu18_run.log && log "snu18 finished OK" || log "snu18 did NOT report DONE (check logs); continuing as instructed"
for p in snu25 snu33; do
  n=0; until bash gate_check.sh > $L/gate_$p.log 2>&1; do n=$((n+1)); log "gate busy before $p (try $n), waiting 10 min"; [ $n -ge 144 ] && { log "gave up on $p after 24 h of busy gate"; continue 2; }; sleep 600; done
  log "starting $p"; bash run_simvi_per_patient.sh $p > $L/simvi_${p}_run.log 2>&1 && log "$p finished OK" || log "$p FAILED or refused (see simvi_${p}_run.log)"
done
sleep 120
if bash gate_check.sh > $L/gate_final.log 2>&1; then log "nothing else running: shutting the VM down"; sudo shutdown -h now; else log "other jobs present: VM left running (see gate_final.log)"; fi
