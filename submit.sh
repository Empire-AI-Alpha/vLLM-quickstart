#!/bin/bash
# Submit a job with the right partition, GPU and CPU options for this cluster.
#   ./submit.sh nccl  [sbatch options]    # network test (02_nccl_test.sbatch)
#   ./submit.sh serve [sbatch options]    # vLLM server  (03_vllm_serve.sbatch)
# Options given here are passed to sbatch and override the defaults, e.g.
#   ./submit.sh serve -N 1 -t 04:00:00
#   DRY_RUN=1 ./submit.sh serve           # print the sbatch command, submit nothing
set -euo pipefail
cd "$(dirname "$0")"
usage() { sed -n '2,7s/^# \{0,1\}//p' "$0"; exit 1; }
WHAT="${1:-}"; [[ $# -gt 0 ]] && shift
source ./config.env

case "$WHAT" in
  nccl)  SCRIPT=02_nccl_test.sbatch;  TASKS=$GPUS_PER_NODE ;;   # one task per GPU
  serve) SCRIPT=03_vllm_serve.sbatch; TASKS=1 ;;                # one launcher per node
  *) usage ;;
esac

CMD=(sbatch -p "$PARTITION" --qos="$QOS"
     -N $NNODES
     --gpus-per-node="$GPUS_PER_NODE"
     --ntasks-per-node="$TASKS" --cpus-per-task=$((CPUS_PER_NODE / TASKS)))
[[ -n "$ACCOUNT" ]] && CMD+=(-A "$ACCOUNT")
[[ -n "$EXCLUDE_NODES" ]] && CMD+=(--exclude="$EXCLUDE_NODES")
CMD+=("$@" "$SCRIPT")

echo "cluster: $CLUSTER${GPU_TYPE:+ ($GPU_TYPE)}"
printf '+'; printf ' %q' "${CMD[@]}"; echo
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
require_sif
mkdir -p logs        # Slurm doesn't create the output directory
"${CMD[@]}"
