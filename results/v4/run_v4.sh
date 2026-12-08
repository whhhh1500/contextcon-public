#!/bin/bash
# v4: B' adaptive fallback (Meko B first; full-context single answerer if label-free signals fire).
# Pre-registered config (chosen from v3 analysis before this run):
export BP_SIGNALS=thin_evidence,two_entity_q,ans_not_in_ev,empty_answer,ans_in_question
export BP_THIN_SENTS=5
export BP_FALLBACK_MODE=direct
# box CPU is shared with another llama server; avoid thread oversubscription
export CONTEXTCON_THREADS=${CONTEXTCON_THREADS:-4}
set -u
cd "$(dirname "$0")/../.."
log=results/v4/run_v4.log
echo "v4 start $(date '+%F %T') signals=$BP_SIGNALS thin=$BP_THIN_SENTS mode=$BP_FALLBACK_MODE" >> "$log"
for s in 0 1 2; do
  mkdir -p "results/v4/seed$s"
  n=$(cat "results/v4/seed$s/arm_bprime.jsonl" 2>/dev/null | wc -l)
  if [ "$n" -ge 50 ]; then echo "SKIP seed $s (done)" >> "$log"; continue; fi
  for attempt in 1 2 3; do
    echo "START BP seed $s attempt $attempt $(date '+%F %T')" >> "$log"
    .venv/bin/python -u run_benchmark.py --n 50 --seed 0 --data data/hotpot_sample50.json \
      --arm bp --llm-seed "$s" --outdir "results/v4/seed$s" >> "results/v4/seed$s/run_bp.log" 2>&1
    rc=$?
    echo "END BP seed $s exit:$rc $(date '+%F %T')" >> "$log"
    n=$(cat "results/v4/seed$s/arm_bprime.jsonl" 2>/dev/null | wc -l)
    [ "$n" -ge 50 ] && break
    sleep 60
  done
done
.venv/bin/python results/v4/extract_bstage.py results/v4/seed0 results/v4/seed1 results/v4/seed2 >> "$log" 2>&1
.venv/bin/python aggregate_ci.py --a-dirs results/v3/seed0 results/v3/seed1 results/v3/seed2 \
  --b-dirs results/v4/seed0 results/v4/seed1 results/v4/seed2 --b-file arm_bprime.jsonl --b-label "B'" \
  --out results/v4/repeats_ci.json --title v4 >> "$log" 2>&1
.venv/bin/python aggregate_ci.py --a-dirs results/v3/seed0 results/v3/seed1 results/v3/seed2 \
  --b-dirs results/v4/seed0 results/v4/seed1 results/v4/seed2 --b-file arm_bstage.jsonl --b-label "B(v4 stage)" \
  --out results/v4/bstage_ci.json --title v4-bstage >> "$log" 2>&1
echo "ALL_DONE $(date '+%F %T')" >> "$log"
