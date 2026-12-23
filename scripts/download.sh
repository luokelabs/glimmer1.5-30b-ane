#!/bin/bash
# Download the source model (~17.4 GB) and the DFlash-2 drafter (~1.9 GB) into ./models and check the weights' SHA-256.
# Both are Meta's INT4 (QAT) codes, byte-identical, in MLX layout. If it stalls, stop it and rerun: finished files are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf; [ -x "$HF" ] || HF=hf
M=models/glimmer15-int4-mlx; D=models/glimmer15-int4-assistant-mlx
"$HF" download Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX --local-dir $M
"$HF" download Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX --local-dir $D
shasum -a 256 -c <<EOF
2f466defb4bb3f6ae5e9eff3f34efb59de234686e080a48d858c9790e0522033  $M/model-00001-of-00004.safetensors
d4ed26ba1f15aba813918ff9c9096650e8eff08800b96602180023b00e4b76a1  $M/model-00002-of-00004.safetensors
1a5713ee1a16e02a84cdd2742c4afb39728570e8243c195cac454a25d1d4205b  $M/model-00003-of-00004.safetensors
96ddbe366e160dcad7e34722fa8dc0c61650aab49bf60b6bb4ab89f1ac741852  $M/model-00004-of-00004.safetensors
615f1a6d941ed37f71a86e132b18ae93a784c9b463b3fea90acdf621e566971f  $D/model-00001-of-00001.safetensors
EOF
