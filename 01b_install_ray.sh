#!/bin/bash
# Only needed for BACKEND=ray when the image has no Ray (vllm/vllm-openai:latest
# doesn't). Installs vLLM's own Ray requirement into $RAY_PYDIR;
# the job scripts add it to PYTHONPATH/PATH inside the container.
# Packages the image already has are pinned to the image's versions, so the
# copies installed here can't change what vLLM sees.
#   bash 01b_install_ray.sh        (login node: needs internet)
# Output: logs/ray-install-<timestamp>.txt
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env
load_apptainer
require_sif
mkdir -p logs "$RAY_PYDIR"
LOG="logs/ray-install-$(date +%Y%m%d-%H%M%S).txt"
exec > >(tee "$LOG") 2>&1

# pip build/unpack scratch: local, unique, removed on exit
WORK_TMP=$(mktemp -d /tmp/rayinst-${USER}-XXXXXX)
trap 'rm -rf "$WORK_TMP"; echo "== removed $WORK_TMP; remaining $USER entries in /tmp: $(find /tmp -maxdepth 1 -user "$USER" 2>/dev/null | tr "\n" " ")"' EXIT

apptainer exec --bind "$PROJECT_DIR" --env "TMPDIR=$WORK_TMP,PYTHONNOUSERSITE=1" "$SIF" bash -c '
set -euo pipefail
RAY_PYDIR='"$RAY_PYDIR"'
CONSTRAINTS=$TMPDIR/constraints.txt

# The ray requirement vLLM itself declares (its "ray" extra), e.g. ray[cgraph]>=2.48
REQS=$(python3 - <<EOF
import re
from importlib.metadata import requires
reqs = [r.split(";")[0].strip() for r in (requires("vllm") or [])
        if re.search(r"extra\s*==\s*.ray.", r)]
print(" ".join(reqs) or "ray[default]")
EOF
)
echo "== vLLM ray requirement: $REQS"

if python3 -m pip --version >/dev/null 2>&1; then
  python3 -m pip freeze | grep -vE " @ |^-e" > "$CONSTRAINTS"
  INSTALL=(python3 -m pip install --no-cache-dir --target "$RAY_PYDIR" -c "$CONSTRAINTS")
elif command -v uv >/dev/null 2>&1; then
  uv pip freeze --python python3 | grep -vE " @ |^-e" > "$CONSTRAINTS"
  INSTALL=(uv pip install --no-cache --python python3 --target "$RAY_PYDIR" -c "$CONSTRAINTS")
else
  echo "ERROR: neither pip nor uv in the image"; exit 1
fi
echo "== installer: ${INSTALL[0]} ${INSTALL[1]}"

# cgraph pulls in cupy, which may have no wheel for this arch/CUDA. Fall back to plain ray.
if ! "${INSTALL[@]}" $REQS; then
  PLAIN=$(echo "$REQS" | sed -E "s/\[[^]]*\]//g")
  echo "== retrying without extras: $PLAIN"
  "${INSTALL[@]}" "$PLAIN"
fi

echo "== check"
export PYTHONPATH=$RAY_PYDIR${PYTHONPATH:+:$PYTHONPATH} PATH=$RAY_PYDIR/bin:$PATH
which ray && ray --version
python3 -c "import ray, vllm, torch; print(\"ray\", ray.__version__, \"vllm\", vllm.__version__, \"torch\", torch.__version__)"
'
echo "== backend detection:"
apptainer exec --bind "$PROJECT_DIR" "$SIF" bash -c "$CONTAINER_PRELUDE python3 $PROJECT_DIR/detect_backend.py"
echo "Wrote $LOG"
