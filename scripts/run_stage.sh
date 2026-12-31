#!/usr/bin/env bash
# Tightly cold-cycle vLLM pods (0 -> delete -> N), verify cold CPU KV offload,
# run a duration-based benchmark stage, scrape post-run metrics, and
# print the SHORT (<=32k) vs. LONG (>32k) SLO breakdown.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 7 ]]; then
  cat >&2 <<'EOF'
Usage:
  run_stage.sh <label-selector> <deployment:replicas,...> <route-path> \
    <duration-s> <rps> <xp> <hardware> [run-name] [namespace]

Environment variables:
  API_BASE_HOST   Ingress base URL without trailing slash (default: https://llm.example.com)
  BENCH_IMAGE     Benchmark Docker image (default: vllm-benchmark:0.36.0)
  KUBE_CONTEXT    Optional kubectl context name

Example:
  API_BASE_HOST=https://llm.example.com ./scripts/run_stage.sh llm-d.ai/pool=qwen3-6-g2 \
    qwen3-6-g2-short:2,qwen3-6-g2-long:1 \
    qwen3-6-g2 600 0.25 G2 2r2xL4-1r4xL4-ctx
EOF
  exit 1
fi

LABEL="$1"
DEPLOY_SPEC="$2"
ROUTE="$3"
DURATION_S="$4"
RPS="$5"
XP="$6"
HARDWARE="$7"
RUN_NAME="${8:-${XP}-prod-${DURATION_S}s-${RPS}rps}"
NAMESPACE="${9:-vllm}"

API_BASE_HOST="${API_BASE_HOST:-https://llm.example.com}"
BENCH_IMAGE="${BENCH_IMAGE:-vllm-benchmark:0.36.0}"
CONTEXT="${KUBE_CONTEXT:-}"

K=(kubectl -n "$NAMESPACE")
if [[ -n "$CONTEXT" ]]; then
  K=(kubectl --context "$CONTEXT" -n "$NAMESPACE")
fi

IFS=',' read -r -a DEPLOY_PAIRS <<< "$DEPLOY_SPEC"
EXPECTED_PODS=0
DEPLOY_NAMES=()
for pair in "${DEPLOY_PAIRS[@]}"; do
  dep="${pair%%:*}"
  reps="${pair##*:}"
  DEPLOY_NAMES+=("$dep")
  EXPECTED_PODS=$((EXPECTED_PODS + reps))
done

echo "=== Tight cold-cycle ($DEPLOY_SPEC -> $EXPECTED_PODS pods) ==="
"${K[@]}" scale deployment "${DEPLOY_NAMES[@]}" --replicas=0
"${K[@]}" wait --for=delete pod -l "$LABEL" --timeout=120s
for pair in "${DEPLOY_PAIRS[@]}"; do
  dep="${pair%%:*}"
  reps="${pair##*:}"
  "${K[@]}" scale deployment "$dep" --replicas="$reps"
done

echo "=== Waiting for $EXPECTED_PODS/$EXPECTED_PODS Ready ==="
for _ in $(seq 1 30); do
  out=$("${K[@]}" get pods -l "$LABEL" --no-headers)
  ready=$(echo "$out" | awk '{split($2, a, "/"); if (a[1] == a[2] && a[1] + 0 > 0 && $3 == "Running") c++} END{print c+0}')
  echo "[$(date -u +%H:%M:%S)] ready=$ready/$EXPECTED_PODS"
  if [[ "$ready" -eq "$EXPECTED_PODS" ]]; then
    break
  fi
  sleep 20
done

echo "=== Pre-run cold-cache check ==="
"$SCRIPT_DIR/pod_metrics.sh" "$LABEL" "$NAMESPACE" --cold-only

echo "=== Launching $RUN_NAME ($RPS RPS, ${DURATION_S}s) ==="
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" "$BENCH_IMAGE" \
  --config /work/production.yaml \
  "target.api_base_url=${API_BASE_HOST}/${ROUTE}/v1" \
  "simulation.duration_seconds=${DURATION_S}" \
  "benchmark.request-rate=${RPS}" \
  "mlflow.run_name=${RUN_NAME}" \
  "mlflow.tags.xp=${XP}" \
  "mlflow.tags.hardware=${HARDWARE}"

echo "=== Post-run per-pod metrics ==="
"$SCRIPT_DIR/pod_metrics.sh" "$LABEL" "$NAMESPACE"

LATEST=$(ls -1dt "$PWD"/results/* | head -n 1)
python3 "$SCRIPT_DIR/summarize_run.py" "$LATEST"
