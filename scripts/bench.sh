#!/bin/bash
# One measured run: speed, machine power (mactop, every 500 ms), peak used memory, memory-guard pauses.
#   scripts/bench.sh <name> gpu <prompts.json> [max tokens]     GPU only: MLX INT4 + DFlash-2 (PLAIN=1: no drafter)
#   scripts/bench.sh <name> <N> <prompts.json> [max tokens]     ANE target; first N layers of the prefill on the GPU (0, 4, 8, ...)
# env: TREE=1 (default) tree drafts, TREE=0 one chain; MD=<ANE model dir>; IDLE_W=idle machine power, subtracted in "above idle"
# Writes logs/<name>.{json,log}, logs/pw_<name>.json, logs/mem_<name>.txt. Needs mactop for power (brew install mactop).
set -uo pipefail
cd "$(dirname "$0")/.."
n=${1:?name}; mode=${2:?gpu or number of GPU prefill layers}; pr=${3:?prompts.json}; mx=${4:-128}
PY=${PY:-.venv/bin/python}; MD=${MD:-models/glimmer15-ane-32k}; MACTOP=${MACTOP:-mactop}; mkdir -p logs
export TREE=${TREE:-1} MLX_CACHE_MB=${MLX_CACHE_MB:-256}
snap() { vm_stat | awk '{gsub("\\.","",$NF)} /page size of/{p=$8} /wired down/{w=$NF} /Anonymous pages/{a=$NF} /occupied by compressor/{c=$NF} END{printf "%.2f\n", (w+a+c)*p/2^30}'; }
snap > logs/mem_$n.txt
MP=; command -v "$MACTOP" >/dev/null && { "$MACTOP" --headless --count 0 --interval 500 > logs/pw_$n.json 2>/dev/null & MP=$!; }
( while :; do sleep 1; snap; done >> logs/mem_$n.txt ) & SP=$!
trap 'kill $MP $SP 2>/dev/null' EXIT
if [ "$mode" = gpu ]; then OUT=logs/$n.json MAXTOK=$mx scripts/memguard.sh logs/$n "$PY" eval/gpu_bench.py "$pr" > logs/$n.log 2>&1
else GPU_LAYERS=$mode scripts/memguard.sh logs/$n "$PY" ane_spec.py "$MD" "$pr" --block 16 --max "$mx" --out logs/$n.json > logs/$n.log 2>&1; fi
rc=$?
echo "== $n: exit $rc"; grep -E "ALL|Error|peak mem" logs/$n.log
echo "memory-guard pauses: $(grep -c PAUSE logs/$n.memguard.log)"   # any pause makes the timing invalid
awk 'NR==1{b=$1} $1>m{m=$1} END{printf "used memory: before %.1f, peak %.1f, +%.1f GB\n", b, m, m-b}' logs/mem_$n.txt
if [ $rc = 0 ] && [ -n "$MP" ]; then for f in --pf ""; do "$PY" eval/pw.py logs/pw_$n.json logs/$n.json "${IDLE_W:-0}" $f; done; fi
exit $rc
