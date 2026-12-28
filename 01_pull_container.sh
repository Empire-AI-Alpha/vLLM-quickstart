#!/bin/bash
# Pull the vLLM image as a SIF and pre-download the model into HF_HOME.
# Run it on each cluster you use: Alpha and Beta need different builds, and
# apptainer pulls the one for the machine it runs on.
#   bash 01_pull_container.sh                  # image + default model
#   MODEL=<hf-id> bash 01_pull_container.sh    # another model (keeps the image)
#   SKIP_MODEL=1 bash 01_pull_container.sh     # image only
# The pull and squashfs build use several GB of disk in APPTAINER_TMPDIR and
# APPTAINER_CACHEDIR (see config.env).
set -euo pipefail
cd "$(dirname "$0")"
source ./config.env
load_apptainer
mkdir -p "$(dirname "$SIF")" "$APPTAINER_CACHEDIR" "$HF_HOME" logs
LOG="logs/container-$(date +%Y%m%d-%H%M%S).txt"
exec > >(tee "$LOG") 2>&1
# Unpack scratch: must be local disk (NFS fails on NFSv4 ACL xattrs), unique to
# this run, and removed on any exit. chmod first: the rootless unpack can leave
# read-only directories that rm can't delete.
export APPTAINER_TMPDIR=$(mktemp -d /tmp/apptainer-${USER}-XXXXXX)
cleanup_tmp() {
  chmod -R u+w "$APPTAINER_TMPDIR" 2>/dev/null; rm -rf "$APPTAINER_TMPDIR"
  echo "== removed $APPTAINER_TMPDIR; remaining $USER entries in /tmp: $(find /tmp -maxdepth 1 -user "$USER" 2>/dev/null | tr '\n' ' ')"
}
trap cleanup_tmp EXIT
trap 'exit 130' INT TERM

TMPFS_TYPE=$(stat -f -c %T "$APPTAINER_TMPDIR")
echo "== APPTAINER_TMPDIR=$APPTAINER_TMPDIR ($TMPFS_TYPE)  APPTAINER_CACHEDIR=$APPTAINER_CACHEDIR"
if [[ "$TMPFS_TYPE" == nfs* ]]; then
  echo "ERROR: APPTAINER_TMPDIR is on NFS; point it at local disk (e.g. /tmp)"; exit 1
fi

echo "== host arch: $(uname -m)"
if [[ ! -f "$SIF" ]]; then
  echo "== pulling $VLLM_IMAGE -> $SIF"
  apptainer pull "$SIF" "$VLLM_IMAGE"
else
  echo "== $SIF already exists, skipping pull (delete it to re-pull)"
fi

echo "== image contents"
apptainer exec "$SIF" bash -c '
  uname -m
  python3 - <<EOF
import platform, torch
print("python", platform.python_version(), platform.machine())
print("torch", torch.__version__, "cuda", torch.version.cuda)
try:
    print("nccl", ".".join(map(str, torch.cuda.nccl.version())))
except Exception as e:
    print("nccl version: n/a", e)
import vllm; print("vllm", vllm.__version__)
try:
    import ray; print("ray", ray.__version__)
except ImportError:
    print("ray NOT INSTALLED (needed for the Ray backend)")
EOF
  ls /usr/lib/*/libnccl* /usr/local/lib/python3*/dist-packages/nvidia/nccl/lib/* 2>/dev/null | head
'

if [[ "${SKIP_MODEL:-0}" != 1 ]]; then
  echo "== downloading $MODEL into $HF_HOME"
  mkdir -p "$HF_HOME"
  apptainer exec --bind "$HF_HOME" "$SIF" python3 -c "
from huggingface_hub import snapshot_download
p = snapshot_download('$MODEL')
print('model at', p)"
fi
echo "Wrote $LOG"
