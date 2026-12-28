#!/bin/bash
# Per-node launcher used by 03_vllm_serve.sbatch.
#   vllm_node.sh <head|worker> <head_ip> <num_nodes> <backend>
# backend=mp : vLLM's own multi-node launcher. Every node runs `vllm serve`;
#              node rank 0 serves the API, the others run --headless.
# backend=ray: Ray head + `vllm serve` on node 0, `ray start --block` on the others.
# Runs on the host: it works out this node's IP and rank, then runs the role
# inside the container.
set -uo pipefail
ROLE="$1"; HEAD_IP="$2"; NNODES="$3"; BACKEND="$4"
cd "$SLURM_SUBMIT_DIR"
source ./config.env
load_apptainer

export VLLM_HOST_IP=$(node_ip)
# This node's rank = its position in the job's node list (head is first)
mapfile -t _NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NODE_RANK=-1
for i in "${!_NODES[@]}"; do [[ "${_NODES[$i]}" == "$(hostname -s)" ]] && NODE_RANK=$i; done

# All scratch (Ray session dir, Python tempfiles, vLLM IPC sockets) goes in the
# job's own local dir, deleted when this script exits. The sbatch script's
# cleanup step catches anything this misses (e.g. on SIGKILL).
mkdir -p "$JOB_TMP" && chmod 700 "$JOB_TMP"
export TMPDIR="$JOB_TMP" RAY_TMPDIR="$JOB_TMP"   # Ray session dir -> $JOB_TMP/ray
export RAY_ADDRESS="$HEAD_IP:$RAY_PORT" RAY_DEDUP_LOGS=0

# Compile caches are local to each node. GPU kernels are compiled while the
# server starts, and nodes writing the same kernel into one cache on NFS break
# each other ("missing CUDA CUBIN", "Stale file handle"). So each node copies
# $SHARED_CACHE to local disk, compiles there, and copies new entries back:
# once when the server answers, and again on exit.
LOCAL_CACHE="$JOB_TMP/cache"
export XDG_CACHE_HOME="$LOCAL_CACHE"
export VLLM_CACHE_ROOT="$LOCAL_CACHE/vllm"
export TRITON_CACHE_DIR="$LOCAL_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_CACHE/torchinductor"
unset DG_JIT_CACHE_DIR                  # vLLM then uses $VLLM_CACHE_ROOT/deep_gemm
mkdir -p "$LOCAL_CACHE" "$SHARED_CACHE"
cache_sync "$SHARED_CACHE/" "$LOCAL_CACHE/" || echo "[$(hostname -s)] warning: could not seed local cache"
cache_save() {
  cache_sync "$LOCAL_CACHE/" "$SHARED_CACHE/" 2>/dev/null \
    && echo "[$(hostname -s)] compile cache saved to $SHARED_CACHE" \
    || echo "[$(hostname -s)] warning: compile cache not fully saved"
}
# Background: save once the API answers (polls every 30 s, gives up after 3 h).
(
  for _ in $(seq 1 360); do
    sleep 30
    if curl -sf -m 5 -o /dev/null "http://$HEAD_IP:$VLLM_PORT/health" 2>/dev/null; then
      cache_save; exit 0
    fi
  done
) &
SAVER_PID=$!
trap 'kill $SAVER_PID 2>/dev/null; cache_save; rm -rf "$JOB_TMP"' EXIT

PP_SIZE=${PP_SIZE:-$NNODES}
EXPECTED_GPUS=$((NNODES * GPUS_PER_NODE))
echo "[$(hostname -s)] role=$ROLE rank=$NODE_RANK backend=$BACKEND ip=$VLLM_HOST_IP head=$HEAD_IP TP=$TP_SIZE PP=$PP_SIZE"

mkdir -p "$HF_HOME"
APPT=(apptainer exec --nv --bind "$PROJECT_DIR" --bind "$HF_HOME" --env "PYTHONNOUSERSITE=1" "$SIF")
# no exec below: the trap above has to run after apptainer exits

SERVE_ARGS="'$MODEL' --tensor-parallel-size $TP_SIZE --pipeline-parallel-size $PP_SIZE $VLLM_NUMA_ARGS $EXTRA_VLLM_ARGS"
ENDPOINT_FILE="$PROJECT_DIR/logs/vllm-endpoint-$SLURM_JOB_ID.txt"

case "$BACKEND" in
# ---------------------------------------------------------------- mp ------
mp)
  if [[ "$ROLE" == head ]]; then
    echo "$(hostname -s):$VLLM_PORT" > "$ENDPOINT_FILE"
    MODE_ARGS="--host 0.0.0.0 --port $VLLM_PORT"
  else
    MODE_ARGS="--headless"
  fi
  if (( NNODES > 1 )); then
    MODE_ARGS+=" --nnodes $NNODES --node-rank $NODE_RANK --master-addr $HEAD_IP --master-port $VLLM_MASTER_PORT"
  fi
  "${APPT[@]}" bash -c "$CONTAINER_PRELUDE
    exec vllm serve $SERVE_ARGS \
      --distributed-executor-backend mp \
      $MODE_ARGS"
  ;;
# ---------------------------------------------------------------- ray -----
ray)
  if [[ "$ROLE" == head ]]; then
    "${APPT[@]}" bash -c "$CONTAINER_PRELUDE
      set -e
      ray start --head --node-ip-address=$VLLM_HOST_IP --port=$RAY_PORT \
        --num-gpus=$GPUS_PER_NODE --disable-usage-stats --include-dashboard=false \
        --temp-dir=$JOB_TMP/ray

      echo 'waiting for $EXPECTED_GPUS GPUs to join the Ray cluster...'
      for i in \$(seq 1 60); do
        n=\$(python3 -c 'import ray; ray.init(logging_level=\"ERROR\"); print(int(ray.cluster_resources().get(\"GPU\",0)))' 2>/dev/null | tail -1)
        echo \"  t=\$((i*10))s GPUs=\$n\"
        [[ \"\$n\" == $EXPECTED_GPUS ]] && break
        sleep 10
      done
      ray status
      [[ \"\$n\" == $EXPECTED_GPUS ]] || { echo 'ERROR: not all workers joined'; exit 1; }

      echo \"$(hostname -s):$VLLM_PORT\" > $ENDPOINT_FILE
      exec vllm serve $SERVE_ARGS \
        --distributed-executor-backend ray \
        --host 0.0.0.0 --port $VLLM_PORT"
  else
    "${APPT[@]}" bash -c "$CONTAINER_PRELUDE
      for i in \$(seq 1 30); do
        ray start --address=$HEAD_IP:$RAY_PORT --node-ip-address=$VLLM_HOST_IP \
          --num-gpus=$GPUS_PER_NODE --disable-usage-stats --block && exit 0
        echo 'ray head not reachable yet, retrying in 10s'; sleep 10
      done
      echo 'ERROR: could not join Ray head'; exit 1"
  fi
  ;;
*)
  echo "unknown backend '$BACKEND'"; exit 2 ;;
esac
