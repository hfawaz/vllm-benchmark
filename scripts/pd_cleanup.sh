#!/usr/bin/env bash
# Uninstall an isolated temporary llm-d P/D deployment (decode, prefill, EPP)
# and verify zero leftover resources remain.
#
# Usage:
#   ./scripts/pd_cleanup.sh <pd-name> [--namespace vllm] [--context <ctx>]
#
# Example:
#   ./scripts/pd_cleanup.sh qwen-e2h-pd
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <pd-name> [--namespace vllm] [--context <ctx>]" >&2
  exit 1
fi

PD_NAME="$1"
shift
NAMESPACE="vllm"
CONTEXT="${KUBE_CONTEXT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --namespace|-n) NAMESPACE="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

KUBECTL_ARGS=(-n "$NAMESPACE")
HELM_ARGS=(-n "$NAMESPACE")
if [[ -n "$CONTEXT" ]]; then
  KUBECTL_ARGS=(--context "$CONTEXT" "${KUBECTL_ARGS[@]}")
  HELM_ARGS=(--kube-context "$CONTEXT" "${HELM_ARGS[@]}")
fi

echo "=== UNINSTALLING ${PD_NAME} RELEASES ==="
for rel in "${PD_NAME}-decode" "${PD_NAME}-prefill" "${PD_NAME}-gie"; do
  if helm status "$rel" "${HELM_ARGS[@]}" >/dev/null 2>&1; then
    helm uninstall "$rel" "${HELM_ARGS[@]}" --wait
  else
    echo "Release not present (skipping): $rel"
  fi
done

echo "=== VERIFYING CLEANUP ==="
LEFTOVER_RES=$(kubectl "${KUBECTL_ARGS[@]}" \
  get pods,svc,configmap,httproute,inferencepool 2>&1 \
  | grep "$PD_NAME" || true)
LEFTOVER_HELM=$(helm list "${HELM_ARGS[@]}" | grep "$PD_NAME" || true)

if [[ -n "$LEFTOVER_RES" ]]; then
  echo "Remaining resources:"
  echo "$LEFTOVER_RES"
else
  echo "CLEAN: zero ${PD_NAME} resources remaining"
fi

if [[ -n "$LEFTOVER_HELM" ]]; then
  echo "Remaining Helm releases:"
  echo "$LEFTOVER_HELM"
else
  echo "CLEAN: zero ${PD_NAME} Helm releases remaining"
fi
