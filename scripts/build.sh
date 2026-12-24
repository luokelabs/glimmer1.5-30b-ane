#!/bin/bash
# Build the ANE model: 13 chunks of 4 layers + the output head, 4-bit LUTs fitted on the fly from the MLX weights.
#   scripts/build.sh [out_dir]      (default models/glimmer15-ane-32k; ~85 min on an M6 mini, ~12.7 GB)
# Needs EXPORT=1 scripts/setup.sh. Finished chunks are skipped, so rerun it if it was stopped. Keep 20+ GB free: when the disk runs low macOS evicts
# freshly compiled programs and loading fails with nilError (then: fix_cache.py <model_dir>).
# TREE_T=16: the T=16 entry takes its within-block mask as an input (chain and tree drafts both work).
# Entries: 1, 16 and 32 tokens at the full 32K context, 16 and 64 at 4K. No T=64 at 32K: every chunk would hold ~0.1 GB more working
# memory even while only the 4K entries run, which pushes a 32 GB machine into memory pressure, and it is no faster per token than T=32.
# KT_ATTN=1: blocked attention over the global history; without it 32K does not compile for the ANE.
# LUT_GROUP: table repeated per 128 output channels keeps the weights compact in memory; 202048 is not a multiple of 128, so the head uses 64.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-models/glimmer15-ane-32k}; PY=${PY:-.venv-export/bin/python}; mkdir -p logs "$OUT"
export TS=1,16,32,16c4096,64c4096 HEAD_TS=1,8,16,64 TREE_T=16 KT_ATTN=1
LUT_GROUP=128 scripts/memguard.sh logs/build "$PY" glimmer_ane.py build "$OUT" --ctx 32768 --chunk 4
[ -d "$OUT/head.aimodel" ] || LUT_GROUP=64 scripts/memguard.sh logs/build_head "$PY" glimmer_ane.py head "$OUT"
"${RUN_PY:-.venv/bin/python}" fix_cache.py "$OUT"
echo "built $OUT"
