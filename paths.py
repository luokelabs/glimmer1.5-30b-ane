"""Where things live. Every path can be overridden with an environment variable.

GLIM_MLX     GPU / source weights: Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX (Meta's INT4 codes in MLX layout); also the
             tokenizer, the token embeddings and the source of the ANE conversion
DRAFT        DFlash-2 drafter for the GPU: Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX
FORGE_DIR    ANEMLL Forge checkout (Swift bridge to Core AI), see scripts/setup.sh
GLIM_WORK    scratch space (probe artifacts)
QUALITY_DATA folder with cmmlu/cmmlu_v1_0_1.zip and ifeval/ifeval_input_data.jsonl (eval/acc_items.py only)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.path.expanduser(os.environ.get(env, str(default))))


GLIM_MLX = _p("GLIM_MLX", ROOT / "models/glimmer15-int4-mlx")
DRAFT = _p("DRAFT", ROOT / "models/glimmer15-int4-assistant-mlx")
ANE_MODEL = _p("MD", ROOT / "models/glimmer15-ane-32k")
FORGE = _p("FORGE_DIR", ROOT / "third_party/anemll-forge")
BRIDGE = FORGE / "coreai/swift_bridge"
WORK = _p("GLIM_WORK", ROOT / "work")
QUALITY_DATA = _p("QUALITY_DATA", WORK / "quality_data")


def coreai_cache_dirs():
    """Core AI's compiled-program cache, one folder per macOS build and host binary (e.g. 26A434/python3-12)."""
    base = Path.home() / "Library/Caches/coreai-cache"
    return sorted(base.glob("*/python*")) if base.exists() else []
