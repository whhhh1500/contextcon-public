#!/bin/bash
# v3: B arm (rank-preserving evidence + Meko bridge hop + robust answer parse), then A rerun per seed.
set -u
cd "$(dirname "$0")/../.."
log=results/v3/run_v3.log
echo "v3 start $(date '+%F %T')" >> "$log"
for s in 0 1 2; do
  mkdir -p "results/v3/seed$s"
  echo "START B seed $s $(date '+%F %T')" >> "$log"
  .venv/bin/python -u run_benchmark.py --n 50 --seed 0 --data data/hotpot_sample50.json \
    --arm b --skip-upload --llm-seed "$s" --outdir "results/v3/seed$s" > "results/v3/seed$s/run_b.log" 2>&1
  echo "END B seed $s exit:$? $(date '+%F %T')" >> "$log"
done
for s in 0 1 2; do
  echo "START A seed $s $(date '+%F %T')" >> "$log"
  .venv/bin/python -u run_benchmark.py --n 50 --seed 0 --data data/hotpot_sample50.json \
    --arm a --llm-seed "$s" --outdir "results/v3/seed$s" > "results/v3/seed$s/run_a.log" 2>&1
  echo "END A seed $s exit:$? $(date '+%F %T')" >> "$log"
done
.venv/bin/python aggregate_ci.py --a-dirs results/v3/seed0 results/v3/seed1 results/v3/seed2 \
  --b-dirs results/v3/seed0 results/v3/seed1 results/v3/seed2 --out results/v3/repeats_ci.json --title v3 >> "$log" 2>&1
echo "ALL_DONE $(date '+%F %T')" >> "$log"
