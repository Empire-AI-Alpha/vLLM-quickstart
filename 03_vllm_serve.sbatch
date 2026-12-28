#!/bin/bash
# vLLM OpenAI-compatible server on one or more nodes. Submit with ./submit.sh:
#   ./submit.sh serve                                  # 2 nodes, default model
#   ./submit.sh serve -N 1                             # one node
#   MODEL=<hf-id> ./submit.sh serve -t 04:00:00        # another model
# The server's host:port is written to logs/vllm-endpoint-<jobid>.txt
#SBATCH -J vllm-serve
#SBATCH -N 2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# --signal: leaves the batch script 2 min before the time limit to clean up
#SBATCH --signal=B:TERM@120

cd "$SLURM_SUBMIT_DIR"
source ./config.env
load_apptainer
require_sif
: "${SLURM_CPUS_PER_TASK:?submit this job with ./submit.sh serve}"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NNODES=${#NODES[@]}
HEAD=${NODES[0]}
HEAD_IP=$(node_ip)          # the batch script runs on the first node
WORKERS=$(IFS=,; echo "${NODES[*]:1}")
NGPUS=$((NNODES * GPUS_PER_NODE))
WORLD=$((TP_SIZE * ${PP_SIZE:-$NNODES}))

echo "job=$SLURM_JOB_ID cluster=$CLUSTER nodes=$NNODES head=$HEAD ($HEAD_IP) workers=${WORKERS:-none}"
echo "model=$MODEL TP=$TP_SIZE PP=${PP_SIZE:-$NNODES} image=$SIF"

if (( WORLD > NGPUS || (NNODES > 1 && WORLD != NGPUS) )); then
  echo "ERROR: TP_SIZE x PP_SIZE = $WORLD, but the job has $NGPUS GPUs"; exit 1
fi

# ---- Pick the multi-node backend -----------------------------------------
if (( NNODES == 1 )); then
  BACKEND=mp
elif [[ "$BACKEND" == auto ]]; then
  DETECT=$(apptainer exec --bind "$PROJECT_DIR" "$SIF" bash -c "$CONTAINER_PRELUDE python3 $PROJECT_DIR/detect_backend.py" 2>/dev/null | tail -1)
  echo "backend detection: ${DETECT:-failed}"
  BACKEND=${DETECT%% *}
fi
case "$BACKEND" in
  mp|ray) echo "using BACKEND=$BACKEND" ;;
  *) echo "ERROR: no usable multi-node backend (got '$BACKEND'). Run 'bash 01b_install_ray.sh' to add Ray, or use an image whose vLLM has --nnodes."; exit 1 ;;
esac

cleanup() {
  trap - EXIT TERM INT
  echo "== cleanup: stopping job steps and removing $JOB_TMP on every node"
  kill ${HEAD_PID:-} ${WORKER_PID:-} 2>/dev/null
  wait 2>/dev/null
  srun --overlap --mpi=none -N "$NNODES" -n "$NNODES" --ntasks-per-node=1 \
    bash -c 'source ./config.env; cleanup_node_tmp'
}
trap cleanup EXIT TERM INT

if (( NNODES > 1 )); then
  srun --mpi=none -N $((NNODES-1)) -n $((NNODES-1)) --ntasks-per-node=1 -w "$WORKERS" \
    --gpus-per-node="$GPUS_PER_NODE" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --output="logs/%x-%j-worker-%N.out" \
    bash vllm_node.sh worker "$HEAD_IP" "$NNODES" "$BACKEND" &
  WORKER_PID=$!
fi

# The head runs as a background step so the TERM trap can fire while we wait.
# If either step exits (vLLM stops, or a worker node crashes, which would
# otherwise leave the head waiting forever), the whole job shuts down.
srun --mpi=none -N1 -n1 -w "$HEAD" --gpus-per-node="$GPUS_PER_NODE" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
  bash vllm_node.sh head "$HEAD_IP" "$NNODES" "$BACKEND" &
HEAD_PID=$!
wait -n $HEAD_PID ${WORKER_PID:-}
rc=$?
if kill -0 $HEAD_PID 2>/dev/null; then
  echo "worker step exited (rc=$rc) while the head was still running; shutting the job down"
else
  echo "head step exited (rc=$rc); shutting the job down"
fi
exit $rc
