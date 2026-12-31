#!/usr/bin/env bash
# Scrape per-pod vLLM cache, offload, token, preemption, and completion metrics.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <label-selector> [namespace] [--cold-only]" >&2
  echo "Example: $0 llm-d.ai/pool=qwen3-6-g2 vllm" >&2
  exit 1
fi

LABEL="$1"
NAMESPACE="${2:-vllm}"
COLD_ONLY="${3:-}"
CONTEXT="${KUBE_CONTEXT:-}"

K=(kubectl -n "$NAMESPACE")
if [[ -n "$CONTEXT" ]]; then
  K=(kubectl --context "$CONTEXT" -n "$NAMESPACE")
fi

PODS=$("${K[@]}" get pods -l "$LABEL" \
  -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.podIP}{"\n"}{end}')

if [[ -z "$PODS" ]]; then
  echo "No pods found for selector '$LABEL' in namespace '$NAMESPACE'." >&2
  exit 1
fi

while read -r name ip; do
  [[ -z "$name" ]] && continue
  echo "=== POD: $name ($ip) ==="
  out=$("${K[@]}" exec "$name" -- python3 -c "
import urllib.request
txt = urllib.request.urlopen('http://127.0.0.1:8000/metrics', timeout=10).read().decode()
keys = (
    'vllm:prefix_cache_queries_total',
    'vllm:prefix_cache_hits_total',
    'vllm:external_prefix_cache_queries_total',
    'vllm:external_prefix_cache_hits_total',
    'vllm:kv_offload_cpu_cache_resident_perc',
    'vllm:prompt_tokens_total',
    'vllm:generation_tokens_total',
    'vllm:request_success_total',
    'vllm:num_preemptions_total',
)
for line in txt.splitlines():
    if line.startswith('#') or not line.strip():
        continue
    if any(line.startswith(k) for k in keys):
        print(' ', line)
" 2>/dev/null)
  if [[ "$COLD_ONLY" == "--cold-only" ]]; then
    echo "$out" | grep 'kv_offload_cpu_cache_resident_perc' || echo "  (metric missing)"
  else
    echo "$out"
  fi
done <<< "$PODS"
