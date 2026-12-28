#!/bin/bash
# Send one test request to a running server.
#   bash 04_query.sh <jobid>
# If the login node can't reach the compute node, run it inside the job:
#   srun --jobid=<jobid> --overlap -N1 -n1 bash 04_query.sh <jobid>
set -euo pipefail
cd "$(dirname "$0")"
JOB=${1:?usage: 04_query.sh <jobid>}
EP_FILE="logs/vllm-endpoint-$JOB.txt"
[[ -f "$EP_FILE" ]] || { echo "$EP_FILE not found: the job hasn't started its server yet"; exit 1; }
URL="http://$(cat "$EP_FILE")"
echo "endpoint: $URL"

# The key goes to curl on stdin so that it doesn't show up in the process list
api() { printf '%s' "${VLLM_API_KEY:+header = \"Authorization: Bearer $VLLM_API_KEY\"}" | curl -s -K - "$@"; }

MODELS=$(api -f -m 10 "$URL/v1/models") || {
  echo "No answer. The server is probably still starting: look for 'Application startup complete' in logs/vllm-serve-$JOB.out"
  echo "(If the server was started with VLLM_API_KEY, set the same value here.)"
  exit 1; }
MODEL=$(printf '%s' "$MODELS" | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | cut -d'"' -f4)
echo "model: $MODEL"

time api -m 120 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "{
  \"model\": \"$MODEL\",
  \"messages\": [{\"role\": \"user\", \"content\": \"In two sentences, what is pipeline parallelism?\"}],
  \"max_tokens\": 256
}"
echo
