#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
log=results/v2/repeats.log
echo "wrapper start $(date '+%F %T') waiting for pid ${1:-none}" >> "$log"
if [ -n "${1:-}" ]; then
  while ps -p "$1" >/dev/null 2>&1; do sleep 20; done
  echo "pid $1 exited $(date '+%F %T')" >> "$log"
fi
if ! grep -q "Wrote " results/v2/seed0/run.log 2>/dev/null; then
  echo "seed0 did not finish cleanly" >> "$log"
  tail -20 results/v2/seed0/run.log >> "$log"
  exit 1
fi
echo "seed0 ok $(date '+%F %T')" >> "$log"
for s in 1 2; do
  mkdir -p "results/v2/seed$s"
  cp -n results/v1/arm_a.jsonl "results/v2/seed$s/" 2>/dev/null || true
  # don't resume stale pre-expand rows
  rm -f "results/v2/seed$s/arm_b.jsonl"
  echo "START seed $s $(date '+%F %T')" >> "$log"
  .venv/bin/python -u run_benchmark.py --n 50 --seed 0 --data data/hotpot_sample50.json \
    --arm b --skip-upload --llm-seed "$s" --outdir "results/v2/seed$s" \
    > "results/v2/seed$s/run.log" 2>&1
  echo "END seed $s exit:$? $(date '+%F %T')" >> "$log"
done
.venv/bin/python aggregate_ci.py >> "$log" 2>&1
echo "ALL_DONE $(date '+%F %T')" >> "$log"
