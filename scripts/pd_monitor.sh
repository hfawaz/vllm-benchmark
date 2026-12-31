#!/usr/bin/env bash
# Monitor an llm-d disaggregated P/D deployment (pods, routes, NIXL & cache metrics).
#
# Usage:
#   ./scripts/pd_monitor.sh <pd-name> [--namespace vllm] [--context <ctx>] [--logs] [--save <file>]
#
# Example:
#   ./scripts/pd_monitor.sh qwen-e2a-pd --save results/e2a-final-metrics.txt
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <pd-name> [--namespace vllm] [--context <ctx>] [--logs] [--save <file>]" >&2
  exit 1
fi

PD_NAME="$1"
shift
NAMESPACE="vllm"
CONTEXT="${KUBE_CONTEXT:-}"
SHOW_LOGS=false
SAVE_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --namespace|-n) NAMESPACE="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    --logs) SHOW_LOGS=true; shift ;;
    --save) SAVE_FILE="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

K=(kubectl -n "$NAMESPACE")
if [[ -n "$CONTEXT" ]]; then
  K=(kubectl --context "$CONTEXT" -n "$NAMESPACE")
fi

run_report() {
  echo "=== PODS (${PD_NAME}) ==="
  "${K[@]}" get pods -o wide | grep -E "NAME|${PD_NAME}" || true

  echo "=== HTTPROUTE CONDITIONS ==="
  "${K[@]}" get httproute -l "llm-d.ai/pool=${PD_NAME}" \
    -o jsonpath='{range .items[*]}{.metadata.name}: {range .status.parents[*].conditions[*]}{.type}={.status} ({.reason}: {.message}) {end}{"\n"}{end}' 2>&1 || true

  echo "=== INFERENCEPOOL CONDITIONS ==="
  "${K[@]}" get inferencepool "${PD_NAME}-gie" \
    -o jsonpath='{range .status.parents[*].conditions[*]}{.type}={.status} ({.reason}: {.message}){"\n"}{end}' 2>&1 || true

  DECODE_POD=$("${K[@]}" get pods -l "llm-d.ai/pool=${PD_NAME},llm-d.ai/role=decode" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
  PREFILL_POD=$("${K[@]}" get pods -l "llm-d.ai/pool=${PD_NAME},llm-d.ai/role=prefill" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)

  METRIC_RE="nixl_xfer_time_seconds_(count|sum)|nixl_bytes_transferred_sum|nixl_num_failed|request_success_total|num_requests_running|num_requests_waiting|external_prefix_cache|prefix_cache_(queries|hits)_total|kv_offload_(store|load)_bytes_total|num_preemptions_total"

  if [[ -n "$DECODE_POD" ]]; then
    echo "=== DECODE METRICS (${DECODE_POD}) ==="
    DECODE_METRICS=$("${K[@]}" exec "$DECODE_POD" -c vllm-container -- curl -sS http://127.0.0.1:8200/metrics 2>/dev/null | grep -E "$METRIC_RE" | grep -v "^# " || true)
    echo "$DECODE_METRICS"
    echo "$DECODE_METRICS" | awk '
      /nixl_xfer_time_seconds_count/ { count=$NF }
      /nixl_xfer_time_seconds_sum/ { secs=$NF }
      /nixl_bytes_transferred_sum/ { bytes=$NF }
      END {
        if (count > 0 && secs > 0) {
          printf "  --> NIXL summary: count=%.0f  bytes=%.2f GB  total=%.2f s  avg=%.3f s/xfer  bw=%.1f MB/s\n", count, bytes/1e9, secs, secs/count, (bytes/1e6)/secs
        }
      }
    '
    if [[ "$SHOW_LOGS" == "true" ]]; then
      echo "=== DECODE vLLM LOGS (TAIL 15) ==="
      "${K[@]}" logs "$DECODE_POD" -c vllm-container --tail=15 2>&1 || true
      echo "=== DECODE ROUTING-PROXY LOGS (TAIL 10) ==="
      "${K[@]}" logs "$DECODE_POD" -c routing-proxy --tail=10 2>&1 || true
    fi
  fi

  if [[ -n "$PREFILL_POD" ]]; then
    echo "=== PREFILL METRICS (${PREFILL_POD}) ==="
    "${K[@]}" exec "$PREFILL_POD" -c vllm-container -- curl -sS http://127.0.0.1:8000/metrics 2>/dev/null | grep -E "$METRIC_RE" | grep -v "^# " || true
    if [[ "$SHOW_LOGS" == "true" ]]; then
      echo "=== PREFILL vLLM LOGS (TAIL 15) ==="
      "${K[@]}" logs "$PREFILL_POD" -c vllm-container --tail=15 2>&1 || true
    fi
  fi
}

if [[ -n "$SAVE_FILE" ]]; then
  mkdir -p "$(dirname "$SAVE_FILE")"
  run_report | tee "$SAVE_FILE"
else
  run_report
fi
