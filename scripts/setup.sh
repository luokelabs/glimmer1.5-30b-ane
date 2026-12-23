#!/bin/bash
# One-time setup: Python venv, ANEMLL Forge
# (Swift bridge to Core AI) at the tested commit, bridge build.
# EXPORT=1 adds .venv-export (Python 3.13; its torch / numpy pins conflict with the runtime), only needed for scripts/build.sh.
#   scripts/setup.sh            (env PY312=/path/to/python3.12 PY313=/path/to/python3.13 to pick interpreters)
set -euo pipefail
cd "$(dirname "$0")/.."
FORGE_URL=https://github.com/Anemll/anemll-forge.git
FORGE_COMMIT=703131ebaa8fb43180926e2fbe4480ceaa445bdf

venv() {   # venv <dir> <version> <interpreter or "">
  [ -d "$1" ] && return
  local py=${3:-$(command -v "python$2" || true)}
  if [ -n "$py" ]; then "$py" -m venv "$1"
  elif command -v uv >/dev/null; then uv venv -q --seed --python "$2" "$1"
  else echo "Python $2 not found: brew install python@$2, or install uv (https://docs.astral.sh/uv/) and rerun" >&2; exit 1; fi
}
venv .venv 3.12 "${PY312:-}"
.venv/bin/python -m pip install -q -U pip; .venv/bin/python -m pip install -q -r requirements.txt
if [ "${EXPORT:-0}" = 1 ]; then
  venv .venv-export 3.13 "${PY313:-}"
  .venv-export/bin/python -m pip install -q -U pip; .venv-export/bin/python -m pip install -q -r requirements-export.txt
fi

mkdir -p third_party
[ -d third_party/anemll-forge/.git ] || git clone -q "$FORGE_URL" third_party/anemll-forge
git -C third_party/anemll-forge fetch -q origin
git -C third_party/anemll-forge checkout -q "$FORGE_COMMIT"
bash third_party/anemll-forge/coreai/swift_bridge/build.sh > /dev/null
echo "setup done: .venv, third_party/anemll-forge @ ${FORGE_COMMIT:0:8}"
