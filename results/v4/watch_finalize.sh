#!/bin/bash
cd "$(dirname "$0")/../.."
for i in $(seq 1 1000); do grep -q ALL_DONE results/v4/run_v4.log && break; sleep 60; done
grep -q ALL_DONE results/v4/run_v4.log && .venv/bin/python results/v4/finalize_v4.py >> results/v4/finalize.log 2>&1
echo "FINALIZE_DONE $(date '+%F %T')" >> results/v4/finalize.log
