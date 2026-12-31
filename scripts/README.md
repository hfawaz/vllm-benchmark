# Helper Scripts

Reusable scripts for querying MLflow, scraping per-pod vLLM metrics, summarizing benchmark results, and monitoring or cleaning up temporary Kubernetes / `llm-d` deployments.

| Script | Runs In | Purpose |
| --- | --- | --- |
| [mlflow_status.py](mlflow_status.py) | `vllm-benchmark:0.36.0` (or local Python) | List/filter MLflow runs, inspect metrics/tags/params, download/print configs, and upload evidence artifacts |
| [pd_monitor.sh](pd_monitor.sh) | Host (`kubectl`) | Inspect P/D pods, node placement, restarts, `HTTPRoute`/`InferencePool` conditions, live NIXL bandwidth (`MB/s`, `s/xfer`), queue depth, and cache/offload counters |
| [pd_cleanup.sh](pd_cleanup.sh) | Host (`helm`, `kubectl`) | Safely uninstall `<pd-name>-decode`, `<pd-name>-prefill`, and `<pd-name>-gie` via `helm uninstall --wait` and verify zero leftover resources |
| [pod_metrics.sh](pod_metrics.sh) | Host (`kubectl`) | Scrape per-pod vLLM prefix-cache, CPU KV offload, token, preemption, and completion counters by label selector |
| [summarize_run.py](summarize_run.py) | Host (stdlib Python 3) | Print aggregate metrics plus `SHORT (<=32k)` vs. `LONG (>32k)` strict joint goodput and percentile breakdowns from `benchmark.json` |
| [run_stage.sh](run_stage.sh) | Host (`kubectl` + Docker) | Tightly cold-cycle pods (`0 -> delete -> N` to keep warm GPU nodes), verify cold CPU offload, run a duration-based benchmark stage, scrape post-run metrics, and print tier summary |

The Kubernetes helper scripts use your active `kubectl`/`helm` context by default and accept an optional `KUBE_CONTEXT` environment variable (or `--context <ctx>` where supported).

## Examples

### MLflow (`mlflow_status.py`)

Set `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME` (or pass `--tracking-uri` and `--experiment`).

```bash
# List Track E runs in study qwen3-6-goodput
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  --entrypoint python vllm-benchmark:0.36.0 \
  /work/scripts/mlflow_status.py list --xp-prefix E

# Show tags, key metrics, and artifacts for a run (prefix or full ID)
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  --entrypoint python vllm-benchmark:0.36.0 \
  /work/scripts/mlflow_status.py show e213dd1e

# Download and print a stored vLLM config artifact
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  --entrypoint python vllm-benchmark:0.36.0 \
  /work/scripts/mlflow_status.py download b41d8963 prefill-config.yaml --print

# Upload final P/D metrics snapshot to an MLflow run
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  --entrypoint python vllm-benchmark:0.36.0 \
  /work/scripts/mlflow_status.py upload e213dd1e /work/results/e2a-final-metrics.txt \
  --artifact-path pd-evidence
```

### P/D Monitoring & Cleanup (`pd_monitor.sh`, `pd_cleanup.sh`)

```bash
# Live pod, route, NIXL transfer bandwidth, and cache status (add --logs to tail containers)
./scripts/pd_monitor.sh qwen-e2a-pd
./scripts/pd_monitor.sh qwen-e2a-pd --logs --save results/e2a-final-metrics.txt

# Uninstall all three temporary P/D releases and verify zero leftover resources
./scripts/pd_cleanup.sh qwen-e2a-pd
```

### Staged Execution & Metrics (`pod_metrics.sh`, `summarize_run.py`, `run_stage.sh`)

```bash
# Scrape all cache/offload/token/preemption counters across a pool
./scripts/pod_metrics.sh llm-d.ai/pool=qwen3-6-g2 vllm

# Check only CPU KV offload residency (verify 0.0 before starting a stage)
./scripts/pod_metrics.sh llm-d.ai/pool=qwen3-6-g2 vllm --cold-only

# Compute SHORT (<=32k) vs. LONG (>32k) strict joint goodput from a result directory
python3 ./scripts/summarize_run.py results/20261230T102559Z-9351b3fa

# Tight cold-cycle, verify cold cache, run a 600s stage, scrape metrics, and summarize
API_BASE_HOST=https://llm.example.com ./scripts/run_stage.sh \
  llm-d.ai/pool=qwen3-6-g2 \
  qwen3-6-g2-short:2,qwen3-6-g2-long:1 \
  qwen3-6-g2 600 0.25 G2 2r2xL4-1r4xL4-ctx
```
