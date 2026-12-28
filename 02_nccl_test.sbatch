#!/bin/bash
# Test GPU-to-GPU bandwidth inside the vLLM container (NCCL all-reduce).
# Submit with:  ./submit.sh nccl
#   pass A: NCCL defaults (on Beta, NVLink between nodes in the same rack)
#   pass B: multi-node NVLink off, so traffic between nodes uses InfiniBand
#           (skipped on one node)
#SBATCH -J nccl-test
#SBATCH -N 2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
#SBATCH --signal=B:TERM@60

cd "$SLURM_SUBMIT_DIR"
source ./config.env
load_apptainer
require_sif
: "${SLURM_NTASKS_PER_NODE:?submit this job with ./submit.sh nccl}"

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
# Per-job local scratch on every node, removed at the end
export TMPDIR="$JOB_TMP"
srun --mpi=none -N "$SLURM_NNODES" -n "$SLURM_NNODES" --ntasks-per-node=1 mkdir -p "$JOB_TMP"
cleanup() {
  trap - EXIT TERM INT
  srun --overlap --mpi=none -N "$SLURM_NNODES" -n "$SLURM_NNODES" --ntasks-per-node=1 \
    bash -c 'source ./config.env; cleanup_node_tmp'
}
trap cleanup EXIT TERM INT

echo "cluster=$CLUSTER nodes=$SLURM_JOB_NODELIST NET_IFNAME=$NET_IFNAME NCCL_IB_HCA=${NCCL_IB_HCA:-unset}"

# NCCL's debug output goes to one file per process: 16 processes writing it to
# the job log at once would garble the results table.
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ENV
DEBUG_DIR="logs/nccl-debug-$SLURM_JOB_ID"
mkdir -p "$DEBUG_DIR"

# launch <pass> <port>. Each task sources config.env itself because the
# InfiniBand adapter names can differ between nodes. Every task sees all of its
# node's GPUs (no --gpus-per-task) so that NCCL can detect NVLink.
launch() {
  export MASTER_PORT="$2" NCCL_DEBUG_FILE="$PROJECT_DIR/$DEBUG_DIR/pass$1-%h-%p.log"
  srun --mpi=none --ntasks-per-node="$SLURM_NTASKS_PER_NODE" \
    --gpus-per-node="$GPUS_PER_NODE" --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    bash -c 'source ./config.env
      exec apptainer exec --nv --bind "$PROJECT_DIR" "$SIF" python3 "$PROJECT_DIR/nccl_allreduce.py"'
}

echo; echo "################ PASS A: NCCL defaults ################"
launch A 29500

if (( SLURM_NNODES > 1 )); then
  echo; echo "################ PASS B: InfiniBand between nodes ################"
  export NCCL_MNNVL_ENABLE=0 NCCL_NVLS_ENABLE=0
  launch B 29501
fi
echo; echo "NCCL debug output: $DEBUG_DIR/"
