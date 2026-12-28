#!/bin/bash
# Latency/throughput benchmark against a running server.
#   bash 05_benchmark.sh <jobid>
# Settings (environment variables):
#   BENCH_INPUT_LEN=1024  BENCH_OUTPUT_LEN=256  BENCH_CONCURRENCY=1,4,16,64
#   BENCH_PROMPTS=0 (0 = max(16, 4*concurrency) per level)  BENCH_LABEL="free text"
# Runs on the login node with the host python3, no GPU needed. If the login node
# can't reach the compute node, run it inside the job:
#   srun --jobid=<jobid> --overlap -N1 -n1 bash 05_benchmark.sh <jobid>
# Writes bench_output/<jobid>-<timestamp>/ (summary.json, summary.csv,
# requests.jsonl, bench.log).
set -euo pipefail
cd "$(dirname "$0")"
JOB=${1:?usage: 05_benchmark.sh <jobid>}
EP=$(cat "logs/vllm-endpoint-$JOB.txt")
OUT="bench_output/$JOB-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

# Record what was benchmarked
{
  echo "job=$JOB endpoint=$EP"
  grep -m3 -E "^(job=|model=|using BACKEND)" "logs/vllm-serve-$JOB.out" 2>/dev/null | sed 's/^/  /' || true
} | tee "$OUT/job_info.txt"

python3 bench_client.py --endpoint "$EP" --out-dir "$OUT" \
  --input-len "${BENCH_INPUT_LEN:-1024}" --output-len "${BENCH_OUTPUT_LEN:-256}" \
  --concurrency "${BENCH_CONCURRENCY:-1,4,16,64}" \
  --prompts-per-level "${BENCH_PROMPTS:-0}" \
  --label "${BENCH_LABEL:-}" 2>&1 | tee "$OUT/bench.log"
