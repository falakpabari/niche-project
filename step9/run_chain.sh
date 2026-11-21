#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "make_r2.py" > /dev/null; do sleep 20; done
python3 make_2b.py > make_2b.log 2>&1
python3 make_2c.py > make_2c.log 2>&1
echo CHAIN_DONE > chain_done.txt
