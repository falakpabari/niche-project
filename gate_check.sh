#!/bin/bash
# Idle gate: exits 1 if the VM looks busy. Usage: bash gate_check.sh, run on the VM right before launching a long job.
# Busy = other processes above 400% CPU in total, load average above 6, under 100 GB free memory, or a SIMVI / training / OT job already running.
LOAD=$(awk '{print $1}' /proc/loadavg); FREEG=$(free -g | awk '/Mem:/{print $7}'); OTHER=$(ps -eo pcpu,args --no-headers | grep -v -E "gate_check|ps -eo|awk|grep" | awk '{s+=$1} END{printf "%d", s}')
RUNNING=$(ps -eo args --no-headers | grep -E "10b_run_simvi|21_mlp|26_scrna|18_conf|07_ot|23b_run|train|python.*(torch|jax)" | grep -v -E "grep|gate_check" | wc -l)
echo "load1=$LOAD  free_mem_GB=$FREEG  total_cpu_pct=$OTHER  training-like processes=$RUNNING"; ps -eo pid,user,pcpu,pmem,etime,args --sort=-pcpu --no-headers | head -n 8 | cut -c1-150
if awk "BEGIN{exit !($LOAD > 6)}" || [ "$OTHER" -gt 400 ] || [ "$FREEG" -lt 100 ] || [ "$RUNNING" -gt 0 ]; then echo "GATE: BUSY, do not start"; exit 1; fi
echo "GATE: idle"; exit 0
