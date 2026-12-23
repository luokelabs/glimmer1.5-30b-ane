#!/bin/bash
# 380-item accuracy comparison, GPU vs best ANE setup (tree drafts + 12 GPU prefill layers). Resumes if the memory guard stops it.
#   scripts/accuracy.sh <items.json>        items from eval/acc_items.py; GRADE_PY = python with lm_eval[ifeval] and evalplus
set -uo pipefail
cd "$(dirname "$0")/.."
items=${1:?items.json}; PY=${PY:-.venv/bin/python}; mkdir -p logs
for m in ${MODES:-gpu best}; do
  for _ in 1 2 3 4 5 6; do
    scripts/memguard.sh logs/acc_$m "$PY" eval/acc_gen.py $m "$items" logs/acc_$m.jsonl >> logs/acc_$m.log 2>&1
    grep -q GENDONE logs/acc_$m.log && break; sleep 60
  done
done
"${GRADE_PY:?set GRADE_PY to grade the answers}" eval/acc_grade.py logs/acc_gpu.jsonl logs/acc_best.jsonl
