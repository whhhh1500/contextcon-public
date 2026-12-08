#!/bin/bash
# Wait for run_remaining.sh / benchmark to finish, then aggregate CI if needed.
set -u
cd "$(dirname "$0")/../.."
log=results/v2/watch.log
echo "watch start $(date '+%F %T')" >> "$log"
# wait until no run_benchmark / run_remaining
while pgrep -f "run_benchmark.py|run_remaining.sh" >/dev/null 2>&1; do
  sleep 30
done
echo "bench procs gone $(date '+%F %T')" >> "$log"
# if all three arm_b exist with 50 lines, aggregate
ok=1
for s in 0 1 2; do
  n=$(wc -l < results/v2/seed$s/arm_b.jsonl 2>/dev/null || echo 0)
  echo "seed$s n=$n" >> "$log"
  [ "$n" -ge 50 ] || ok=0
done
if [ "$ok" = 1 ]; then
  .venv/bin/python aggregate_ci.py > results/v2/aggregate_ci.out 2>&1
  echo "aggregate exit:$? $(date '+%F %T')" >> "$log"
else
  echo "not all seeds complete, skip aggregate" >> "$log"
fi
echo "watch done $(date '+%F %T')" >> "$log"
