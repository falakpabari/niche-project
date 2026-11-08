#!/bin/bash
# End-of-queue driver: shutting down right after SNU33 would lose the chance to copy results off the VM, so this waits first.
# Waits for the SNU33 pipeline (lock released), marks results ready, waits up to 4 h for logs/FETCHED (written after results are copied off the VM), then shuts the VM down if nothing else is running.
cd "$(dirname "$0")"; W=/mnt/disks/gse311112/niche_transfer; L=$W/logs; Q=$L/simvi_queue.log
log() { echo "$(date '+%F %T') $*" >> $Q; }
log "finish driver started (replaces the queue driver)"
while [ -e $L/simvi_per_patient.lock ]; do sleep 60; done
grep -q "DONE snu33" $L/simvi_snu33_run.log && log "snu33 finished OK" || log "snu33 did NOT report DONE (see simvi_snu33_run.log)"
touch $L/SNU33_READY; log "results ready: waiting up to 4 h for $L/FETCHED"
for i in $(seq 1 240); do [ -e $L/FETCHED ] && break; sleep 60; done
[ -e $L/FETCHED ] && log "results fetched" || log "no FETCHED marker after 4 h"
sleep 60
if bash gate_check.sh > $L/gate_final.log 2>&1; then log "nothing else running: shutting the VM down"; sudo shutdown -h now; else log "other jobs present: VM left running (see gate_final.log)"; fi
