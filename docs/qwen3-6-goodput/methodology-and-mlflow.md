# Execution Methodology, Temporary Deployments & MLflow Sync Protocol

Back to [Study Hub](README.md) · See also [Roadmap](roadmap.md) · [Results](results/README.md)

This guide defines the repeatable operating procedure for running experiments over time and keeping this folder strictly synchronized with MLflow experiment `vllm-benchmark`.

---

## 1. Temporary Deployment Checklists (Single-Node & Iso-GPU Multi-Replica)

Every experiment comparing server flags, vLLM versions, or GPU topologies runs on an **isolated temporary Helm release**:

1. **Verify cluster context before any operation**:
   ```bash
   kubectl config current-context
   ```
2. **Isolate the release & pin to a fixed replica count (no autoscaling or scale-to-zero)**:
   - Use a unique Helm release name and `model.name` (e.g., `qwen3-6-b1-latest`) so each release has its own resource identity. Use a unique `model.servedName` per experiment; both role pools in one P/D experiment share that served name. Preserve existing production releases.
   - Reuse existing read-only model storage (e.g., your cluster's shared read-only PVC).
   - **Single-node OFAT tuning (Tracks A & B, and `1× 4xL4` / `1× 8xL4` pods)**: Pin to `1/1` replica:
     ```yaml
     deployment:
       initialReplicas: 1
     keda:
       autoscaling:
         minReplicas: "1"
         maxReplicas: "1"
     ```
   - **Iso-GPU horizontal vs. vertical scaling comparisons (Track C)**: Whenever comparing a **4-GPU pod (`1× [4× L4 TP=4]`)** against a **2-GPU configuration (baseline or Track A/B champion)**, pin the 2-GPU comparator to **2 fixed replicas (`2× [2× L4 TP=2]` = 4 GPUs total)** so both deployments have equal GPU compute:
     ```yaml
     deployment:
       initialReplicas: 2
     keda:
       autoscaling:
         minReplicas: "2"
         maxReplicas: "2"
     ```
     Similarly, pin **`2× (4× L4 TP=4)`** (`2/2` replicas) or **`4× (2× L4 TP=2)`** (`4/4` replicas) when comparing against **`1× (8× L4 TP=8)`** at 8 total GPUs. Verify all `N/N` pods schedule on `N` separate physical GPU nodes, remain `Ready` with `0` restarts/rescheduling throughout the run, and reset prefix caches across all pods (or recreate cleanly) between RPS steps.
   - **Disaggregated prefill/decode (Track E)**: Pin each role to its fixed replica count on dedicated GPU nodes and deploy a temporary proxy following the upstream vLLM connector-specific P/D protocol with one benchmark endpoint. Configure native `kv-transfer-config` on the serving instances and verify connector compatibility against the pinned image. Record role-specific releases, effective engine configurations, transfer connector and network settings, pod identities, and handoff metrics alongside the end-to-end benchmark. Verify both roles and proxy remain healthy throughout each run, reset relevant caches before each RPS step, and clean up both releases and proxy resources after their final use.
   - Configure vLLM flags under `deployment.vllmConfig` using native kebab-case CLI keys. Match `deployment.vllmConfig.tensor-parallel-size` to `deployment.resources.limits."nvidia.com/gpu"` (unless running `PP > 1` where `TP × PP = GPUs`).
   - Remember the `vllm --config` boolean rule: drop inherited default-false flags with `<flag>: null`; disable default-true flags with `<flag>: null` **and** `no-<flag>: true`.
3. **Render, deploy, and verify before starting traffic**:
   - Review `helm template` for naming conflicts and verify rendered ConfigMap `/etc/vllm/config.yaml`.
   - Always use official upstream `vllm/vllm-openai` (or a private registry mirror) serving images — never rebuild custom vLLM serving images.
   - Wait for **exactly `N/N` ready serving pods** (`1/1` for single-node runs, `2/2` for `2r-2xL4` iso-GPU runs) and record every pod name, node name, GPU count, and `num_gpu_blocks` from logs/`--inspect`.
   - **Startup monitoring guardrail**: Do **not** rely solely on a long-timeout `kubectl wait --for=condition=Ready` without periodic status checks — `kubectl wait --for=condition=Ready` keeps blocking even after a pod enters `CrashLoopBackOff`, `ImagePullBackOff`, or `OOMKilled`. Instead, poll `kubectl get pods` + events/logs on short intervals (e.g., 60–90 s) and inspect `--previous` logs immediately on any restart or non-Running state. When updating an existing single-node release in place, cycle replicas (`0 → 1`) so the old pod releases its GPUs and the updated pod reuses the warm node's cached image rather than stalling in `Pending` under `RollingUpdate`.
   - Confirm effective vLLM engine configuration with:
     ```bash
     docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 \
       --config /work/production.yaml \
       target.api_base_url=https://llm.example.com/<temp-model-name>/v1 \
       --inspect
     ```
   - **Prefix-cache reset caveat with CPU KV offload**: `POST /reset_prefix_cache` clears only the GPU prefix cache and does **not** evict `OffloadingConnector`'s CPU RAM pool (`vllm:kv_offload_cpu_cache_resident_perc` remains populated). When running consecutive Stage 2 sweeps on a pod with `kv-offloading-backend: native`, cycle the pod (`0 → 1`) between RPS points and verify `vllm:kv_offload_cpu_cache_resident_perc == 0.0` before starting the next run.
4. **Verify pod stability throughout the benchmark**:
   - Confirm each deployment remains at its configured fixed replica count and the same pods and nodes handle the run with zero restarts.
   - If a pod restarts or reschedules mid-run, mark the MLflow run `run_type=invalid` with the reason in `mlflow.note.content`.
5. **Mandatory cleanup** (including after failed or interrupted runs):
   ```bash
   helm uninstall <release> --namespace vllm --wait
   ```
   Verify that the release, GPU pod, ConfigMap (`<fullname>-vllm-config`), service, ingress route, and KEDA/autoscaling resources are completely removed. Keep local `results/` and MLflow artifacts.

### Disaggregated Prefill/Decode (Track E)

Use native GKE Inference Gateway + `llm-d` v0.9.0 P/D Helm overlays (superseding earlier toy-proxy overlays). The `gie-llm-d/` overlays provide `pd-common.yaml`, `pd-prefill.yaml`, `pd-decode.yaml`, `pd-inferencepool.yaml` (for the upstream GAIE `inferencepool` chart `v1.5.0`), and `post-render.sh`. The baseline P/D overlay uses `v0.36.0`, `TP=2`, `max-model-len=32768`, `gpu-memory-utilization: "0.95"`, `no-enable-extensible-kv-cache: true`, `FLASHINFER`, `NixlConnector` (`kv_load_failure_policy: fail`), `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, `VLLM_NIXL_SIDE_CHANNEL_PORT=5600`, `UCX_NET_DEVICES=all`, and `status.podIP` side-channel discovery.

1. **Isolate the temporary P/D releases** (do not mutate GitOps-managed production releases directly). Layer `pd-common.yaml` + `pd-prefill.yaml` / `pd-decode.yaml` over your model base values and override:
   - unique `deployment.podLabels["llm-d.ai/pool"]` (matching `inferencePool.modelServers.matchLabels` in `pd-inferencepool.yaml`),
   - unique role-specific `model.name` / release names and shared `model.servedName`,
   - unique `gie.poolName` and `gie.routePath` (e.g. `/<pd-name>`) on the decode release,
   - `service.type: ClusterIP` and `service.internalOnly: true` on prefill, `keda.enabled: false`, and fixed `deployment.initialReplicas` per role.
   The decode overlay runs `llm-d-router-disagg-sidecar:v0.9.0` (`routing-proxy`, `--kv-connector=nixlv2`) on port `8000` (container port name `http`) in front of vLLM on `127.0.0.1:8200` (`httpPortName: vllm`).
2. **Install the three Helm releases** (EPP `InferencePool` + prefill + decode) using `post-render.sh` to retain the 600 s gateway timeout and 300 s connection draining on `GCPBackendPolicy`:

   ```bash
   pool=<pd-name>-gie
   chart=/path/to/your/llm-chart
   example=$chart/examples/gie-llm-d
   base=$chart/values/qwen3-6-35b-a3b-fp8.yaml
   upstream=oci://registry.k8s.io/gateway-api-inference-extension/charts/inferencepool

   helm upgrade --install "$pool" "$upstream" --version v1.5.0 -n vllm \
     -f "$example/pd-inferencepool.yaml" --post-renderer "$example/post-render.sh" --wait --timeout 10m
   helm upgrade --install "<pd-name>-prefill" "$chart" -n vllm \
     -f "$base" -f "$example/pd-common.yaml" -f "$example/pd-prefill.yaml" --wait --timeout 30m
   helm upgrade --install "<pd-name>-decode" "$chart" -n vllm \
     -f "$base" -f "$example/pd-common.yaml" -f "$example/pd-decode.yaml" --wait --timeout 30m
   ```

   Pass `--set` overrides (or a temporary values overlay file) for the unique identities above. Wait for the exact ready replica counts on dedicated GPU nodes, check `HTTPRoute` (`Accepted`, `ResolvedRefs`, `Reconciled`), `InferencePool`, `GCPBackendPolicy`, and EPP logs, and verify both engines agree on the model and cache layout (`kv_producer` / `kv_consumer`).
3. **Run the benchmark against the HTTPS Gateway**: the `InferencePool` routes `<routePath>/v1/chat/completions` and `<routePath>/v1/completions` through the EPP and decode `routing-proxy` sidecar while forwarding `Authorization: Bearer <API_KEY>` straight to vLLM; other routes (`/v1/models`, `/health`) continue through the decode Service.

   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 \
     --config /work/production.yaml \
     target.api_base_url=https://llm.example.com/<pd-name>/v1 \
     benchmark.model=<pd-served-name> \
     +mlflow.tags.xp=E1 +mlflow.tags.hardware=4xL4-PD
   ```

   For the single-pool `llm-d` routing pilot (**F4**), use `pilot.yaml` + `inferencepool.yaml` + `post-render.sh` with the same isolation overrides, keeping `keda.enabled: false` and `hpa.enabled: false` for fixed-replica benchmarks.
4. **Capture per-role snapshots and NIXL metrics** directly from each prefill and decode pod before cleanup (`/server_info?config_format=json`, `/v1/models`, `/version`, and `/metrics` redacted into `pd-role-snapshots.json`, `pd-pod-identities.json`, and `pd-validation.json` in the MLflow artifacts). Confirm transfer counts and bytes increase, decode reports external KV tokens, there are zero transfer failures, and deterministic responses match direct serving. The [E1 result](results/track-e/results.md) records the earlier toy-proxy NIXL smoke validation.
5. **Clean up all three Helm releases** (`<pd-name>-prefill`, `<pd-name>-decode`, and `<pd-name>-gie`) after the final run using `helm uninstall --wait`. Wait for pods to terminate and verify that no experiment-specific Deployments, Services, HTTPRoutes, InferencePools, GCPBackendPolicies, ConfigMaps, or autoscaling resources remain.

### Context-Length-Aware Tiered Routing (Track F3)

Use native GKE Inference Gateway + `llm-d` v0.9.0 tiered-routing overlays (`ctx-common.yaml` for frozen `v0.36.0` Track B4 base, `ctx-short.yaml` for internal-only `2× L4 TP=2` labeled `llm-d.ai/context-length-range: "0-32768"`, `ctx-long.yaml` for `4× L4 PP=2, TP=2 + A1a` labeled `llm-d.ai/context-length-range: "32769-1048576"`, and `ctx-inferencepool.yaml` for GAIE `inferencepool` `v1.5.0` configuring `llm-d`'s built-in `context-length-aware` dual Filter + Scorer with `weight: 5` alongside `queue-scorer`, `kv-cache-utilization-scorer`, `prefix-cache-scorer`, and `no-hit-lru-scorer`).

1. **Isolate the temporary tiered releases**: Override `deployment.podLabels["llm-d.ai/pool"]` (matching `inferencePool.modelServers.matchLabels`), tier-specific `model.name` / release names, shared `model.servedName`, unique `gie.poolName` and `gie.routePath` on the long tier, and fixed `deployment.initialReplicas` per tier (`keda.enabled: false`, `hpa.enabled: false`). Keep `max-model-len: 262144` on the short tier unless explicitly testing a capped short tier (in which case leave a conservative margin below `max-model-len` to absorb `estimate` `bytes / 4` token-count variance); set `enableFiltering: false` to benchmark soft tiering / cross-tier spillover.
2. **Install the three Helm releases** (EPP `InferencePool` + short tier + long tier) with `post-render.sh`:

   ```bash
   pool=<ctx-name>-gie
   chart=/path/to/your/llm-chart
   example=$chart/examples/gie-llm-d
   base=$chart/values/qwen3-6-35b-a3b-fp8.yaml
   upstream=oci://registry.k8s.io/gateway-api-inference-extension/charts/inferencepool

   helm upgrade --install "$pool" "$upstream" --version v1.5.0 -n vllm \
     -f "$example/ctx-inferencepool.yaml" --post-renderer "$example/post-render.sh" --wait --timeout 10m
   helm upgrade --install "<ctx-name>-short" "$chart" -n vllm \
     -f "$base" -f "$example/ctx-common.yaml" -f "$example/ctx-short.yaml" --wait --timeout 30m
   helm upgrade --install "<ctx-name>-long" "$chart" -n vllm \
     -f "$base" -f "$example/ctx-common.yaml" -f "$example/ctx-long.yaml" --wait --timeout 30m
   ```

3. **Verify, inspect, and clean up**: Check `HTTPRoute`, `InferencePool`, `GCPBackendPolicy`, EPP logs, and per-tier `/server_info` + `/metrics` (confirming short prompts land on `short` pods and `> 32k` prompts land on `long` pods). Cycle pods (`0 → 1`) between Stage 2 RPS steps because `OffloadingConnector` CPU cache persists across `/reset_prefix_cache`. Uninstall all three releases (`<ctx-name>-long`, `<ctx-name>-short`, `<ctx-name>-gie`) with `helm uninstall --wait` immediately after the final run.

### Running Independent Experiments in Parallel

Independent experiments can run concurrently on separate temporary Helm releases to cut wall-clock time without contaminating measurements, provided every guardrail below holds:

- **What can run in parallel**:
  - **Independent Track A/B levers on the same frozen base** (e.g., **B2** `A3` offload vs. `A9` Mamba `all`, or **B3** sub-variants on latest vLLM).
  - **A/B sub-variants of one XP** (e.g., `C1 TP=4 EP=true` vs. `EP=false`, or iso-GPU `2× (2× L4)` vs. `1× (4× L4)`).
  - **Cross-track hardware scaling** (e.g., `2× L4` alongside `4× L4` or `1× RTX PRO 6000` node pools).
- **What must stay sequential (dependencies)**:
  - **B2/B3** wait for **B1** (latest vLLM image compatibility); **Track C** & **Track D** scaling run on the frozen **Track B** winning engine; **Track E** (disaggregated prefill/decode) follows Track C and D, with E1 compatibility validation before iso-GPU comparisons; **F3/F4** (context-length tiering and prefix-aware routing) follow the Track E verdict. Keep routing fixed during Track E comparisons and tuning.
- **Physical & resource isolation**:
  - Give every concurrent experiment unique release names, `model.name`, served-model identity, and any enabled HTTPRoute path or KEDA metric label. Pin each pool to its planned fixed replica count; P/D role pools share the experiment served-model identity.
  - Because each serving pod requests all GPUs on its node (`2` on `g2-standard-24`, `4` on `g2-standard-48`, `8` on `g2-standard-96`, `1` on `g4-standard-48`), Kubernetes schedules every temporary release onto a dedicated physical GPU node (no shared GPU, PCIe, or host RAM).
  - Cap concurrency at **2–3 active temporary releases** at once to stay comfortably within regional GPU quota and node-pool limits (watch for `FailedScheduling` / quota events).
- **Benchmark client host hygiene**:
  - Each runner invocation writes to its own timestamped `results/<timestamp>-<uuid8>/` directory and creates an independent MLflow run.
  - **Stagger launches by ~60 s** so initial CPU-bound synthetic prompt tokenization (`write_prompts`) does not overlap across containers, and verify client host CPU/RAM stays unsaturated during `stage=prod` runs so client timestamping adds no latency jitter. On a 15 GiB / 0-swap client host, each `vllm-benchmark:0.36.0` Stage 2 (`n=100`) container uses `~2.1–2.3 GiB` RAM; cap concurrent Stage 2 client containers at **≤ 2**, and run **at most 1** Track G (`n=150–596`) client container at a time to avoid host OOM/crashes.
- **Per-release teardown & doc sync**:
  - Uninstall **each** temporary release (`helm uninstall --wait`) immediately when its own final benchmark finishes — do not keep idle GPU nodes alive waiting for slower parallel runs.
  - Update [results/README.md](results/README.md), [results/track-\<x\>/results.md](results/README.md), [README.md](README.md), and [roadmap.md](roadmap.md) from one branch after each run or completed wave to avoid Git doc conflicts.

### Mixed / Combined Experiments (`<XP1>-<XP2>`, e.g., `A4-A6`, `B2-A3-A9`, `C1-A4-A7`)

After screening individual levers independently, combine adopted winners — or test targeted pairs with known physical interactions — using explicit hyphenated IDs (e.g., `A4-A6`, `A4-A6-A10b`, `B2-A3-A9`, `C1-A4-A7`) instead of a single generic `combo` bucket:

- **When to run a mixed XP**:
  - **Champion stacking**: Combine Track A/B winners (e.g., `A4-A6-A10b`) and validate on Stage 2 (`n=100`) to confirm gains compose without hidden regressions.
  - **Coupled-lever pairs**: Test specific pairs where one lever unlocks another (e.g., `B2-A3-A9` CPU KV offload + finer Mamba prefix-cache granularity on latest vLLM, or `C1-A2b-A1a` on `4× L4` where faster prefill and larger KV cache unlock `8192` chunks and `long-prefill-token-threshold`).
- **Naming & MLflow tagging**: Use the explicit hyphenated ID in both `mlflow.tags.xp` (e.g., `xp=A4-A6`, `xp=B2-A3-A9`, `xp=C1-A4-A7`) and `mlflow.run_name` (e.g., `A4-A6-prod-n100-0.05rps`) so every tested combination stays uniquely filterable in MLflow and [results/](results/README.md). Keep the exact delta against the base Helm values explicit in the result entry.

---

## 2. Two-Stage Benchmark Runbooks

### Stage 1: Diagnostic Micro-Sweep (`stage=micro`)

Run synthetic random prompts across `(1k, 8k, 32k, 128k)` input tokens (`output=128`) at `concurrency=1` and `concurrency=4` before committing to 10-minute production runs.

**Anti-contamination rules (learned from `baa9c8cc` and `A4`)**:
- Keep runner-managed `warmup.num_requests=3` enabled on the first run against a freshly started pod (avoiding cold-start spikes like `1c4730c4`).
- Keep `benchmark.num-warmups=0`.
- **Use a distinct `benchmark.seed` for every `(length, concurrency)` cell** (for example `101..108`) so `c4` runs never match earlier `c1` prompts in the server prefix cache (which caused `6bd10763` `ep-on-128k-c4` Req #1 to hit the cache from `128k-c1`).

Example Stage 1 invocation:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 \
  --config /work/benchmark.yaml \
  target.api_base_url=https://llm.example.com/<temp-model-name>/v1 \
  benchmark.request-rate=inf \
  benchmark.max-concurrency=1 \
  benchmark.num-prompts=4 \
  benchmark.random-input-len=32768 \
  benchmark.random-output-len=128 \
  benchmark.seed=105 \
  warmup.num_requests=3 \
  mlflow.run_name=A1-pp2-32k-c1 \
  +mlflow.tags.study=qwen3-6-goodput \
  +mlflow.tags.xp=A1 \
  +mlflow.tags.stage=micro \
  +mlflow.tags.hardware=2xL4
```

Recommended Stage 1 matrix (distinct seeds):

| Cell | `random-input-len` | `max-concurrency` | `num-prompts` | Recommended `seed` |
| --- | ---: | ---: | ---: | ---: |
| `1k-c1` | `1024` | `1` | `8` | `101` |
| `1k-c4` | `1024` | `4` | `16` | `102` |
| `8k-c1` | `8192` | `1` | `6` | `103` |
| `8k-c4` | `8192` | `4` | `12` | `104` |
| `32k-c1` | `32768` | `1` | `4` | `105` |
| `32k-c4` | `32768` | `4` | `8` | `106` |
| `128k-c1` | `131072` | `1` | `2` | `107` |
| `128k-c4` | `131072` | `4` | `4` | `108` |

### Stage 2: Fixed-100 Production Sweep (`stage=prod`)

`production.yaml` already sets `warmup.num_requests: 3`, `benchmark.num-warmups: 0`, `simulation.prefix_cache.num_prefixes: 3`, and default `mlflow.tags` (`study: qwen3-6-goodput`, `xp: baseline`, `stage: prod`, `hardware: 2xL4`). Fix `+benchmark.num-prompts=100` across every RPS point so all load levels evaluate the exact same 100 sampled prompt lengths with clean 1% goodput resolution (`95/100 = 95%`), and override `target.api_base_url`, `mlflow.run_name`, `mlflow.tags.*`, and `benchmark.request-rate`:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 \
  --config /work/production.yaml \
  target.api_base_url=https://llm.example.com/<temp-model-name>/v1 \
  +benchmark.num-prompts=100 \
  benchmark.request-rate=0.1 \
  mlflow.run_name=A1-pp2-prod-0.1rps \
  mlflow.tags.xp=A1 \
  mlflow.tags.hardware=2xL4
```

Sweep `benchmark.request-rate` across the fixed-`100` ladder (`0.025`, `0.05`, `0.1`, `0.25`, `0.5`, `1.0` RPS) to find the **maximum sustainable RPS at ≥ 95% joint goodput attainment** (`TTFT <= 5,000 ms` and `TPOT <= 33.33 ms`):

| `request-rate` | `num-prompts` | Nominal Arrival Window | Notes |
| ---: | ---: | ---: | --- |
| `0.025` | `100` | `66.7 min` | Low-load floor; run only if `0.05 RPS` is `< 95%` |
| `0.05` | `100` | `33.3 min` | Low-load step; run only if `0.1 RPS` is `< 95%` |
| `0.1` | `100` | `16.7 min` | **Default starting point**; step down if `< 95%`, up if `≥ 95%` |
| `0.25` | `100` | `6.7 min` | Mid-range bracket (~45% of historical `0.552 RPS` mean) |
| `0.5` | `100` | `3.3 min` | Near historical production mean (`0.552 RPS`) |
| `1.0` | `100` | `1.7 min` | Peak/burst stress (`~1.8×` prod mean; spans 10 prefix-cache intervals, so check `generated_shared_token_pct` in `workload_stats.json`) |

Start at `0.1 RPS` (or `0.05 RPS` on `2× L4` if already expected `< 95%`) and stop stepping upward once goodput drops clearly below `95%` to avoid wasting GPU time on saturated runs.

### Track G: Duration-Based Production Staged Ramp & Soak (`16× L4`, `stage=prod`)

For Track G (`G1`–`G4`), omit `+benchmark.num-prompts=100` so `production.yaml`'s native `simulation.duration_seconds` controls the prompt count (`round(duration × rate)`) over the full unfiltered `data/data.csv` length distribution. Keep `warmup.num_requests=3`, `benchmark.num-warmups=0`, `simulation.prefix_cache.num_prefixes=3`, `benchmark.seed=42`, and cold-cycle all pods (`0 → N`, verifying `kv_offload_cpu_cache_resident_perc == 0.0`) between stages:

```bash
# 10-minute stage (S1=0.25, S2=0.331 [60% L4 prod], S3=0.45, S4=0.552 [failover])
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 \
  --config /work/production.yaml \
  target.api_base_url=https://llm.example.com/<temp-route>/v1 \
  simulation.duration_seconds=600 \
  benchmark.request-rate=0.331 \
  mlflow.run_name=G2-prod-600s-0.331rps \
  mlflow.tags.xp=G2 \
  mlflow.tags.hardware=2r2xL4-3r4xL4-ctx

# G4 30-minute soak on Track G winner (596 prompts @ 0.331 RPS)
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 \
  --config /work/production.yaml \
  target.api_base_url=https://llm.example.com/<temp-route>/v1 \
  simulation.duration_seconds=1800 \
  benchmark.request-rate=0.331 \
  mlflow.run_name=G4-soak-1800s-0.331rps \
  mlflow.tags.xp=G4 \
  mlflow.tags.hardware=<winner-hardware>
```

Run **one** Track G container at a time on the benchmark host, stop ramping a candidate early on ingress timeouts (`> 0` failed reqs), runaway queueing (`duration >> 600 s` or mean TTFT `> 30 s`), or `< 75%` `SHORT ≤ 32k` goodput, and capture per-pod `/metrics` + `SHORT ≤ 32k` / `LONG > 32k` breakdowns for every completed stage. Helper scripts for this loop live in [scripts/](../../scripts/README.md) (`scripts/pod_metrics.sh`, `scripts/summarize_run.py`, and `scripts/run_stage.sh`). If `16× L4` hits persistent regional `GCE out of resources`, fall back cleanly to **`14× L4`** or **`12× L4`** iso-GPU across compared candidates and update `mlflow.tags.hardware` accordingly.

---

## 3. MLflow Tagging Convention

Keep experiment organization light inside the shared `vllm-benchmark` experiment using four custom tags under `mlflow.tags` alongside the built-in `run_type` tag:

| Tag | Values | Purpose |
| --- | --- | --- |
| `run_type` | `benchmark`, `smoke`, `invalid` | Built-in runner tag (`mlflow.run_type`). Set to `invalid` post-hoc in MLflow if a run is failed, aborted, restarted, or contaminated. |
| `study` | `qwen3-6-goodput` | Isolates this roadmap inside `vllm-benchmark`. |
| `xp` | `baseline`, `A1`..`A10`, `B1`..`B4`, `C1`..`C3`, `D1`..`D3`, `E1`..`E4`, `F1`..`F4`, `G1`..`G4`, or explicit mixed IDs (`A4-A6`, `B2-A3-A9`, `C1-PP2-A1a`, `D2a`, `E2e`, `E3a-P`) | Identifies the roadmap item or explicit multi-lever combination (prefix encodes Track A/B/C/D/E/F/G). |
| `stage` | `micro`, `prod` | Separates Stage 1 diagnostic sweeps from Stage 2 / Track G production sweeps. |
| `hardware` | `2xL4`, `2r-2xL4`, `4xL4`, `2r-4xL4`, `4r-2xL4`, `8xL4`, `1xRTX6000`, `4xL4-PD`, `8xL4-PD-*`, `2r-4xL4-ctx`, `2r2xL4-1r4xL4-ctx`, `2r-8xL4`, `2r2xL4-3r4xL4-ctx`, `4r-4xL4`, `4r-4xL4-ctx` | Groups runs by GPU topology, fixed replica count (`<N>r-<pod-gpus>`), P/D role split, or tiered pool layout. |

### Naming & Invalidation Rules

- Put the specific knob/variant and rate in `mlflow.run_name` (e.g., `A2-batched-2048-prod-0.0833rps` or `B1-tp4-ep-off-0.25rps`). The runner automatically prepends `<served_model_id> - `.
- Keep `run_type` configured via `mlflow.run_type` (never inside `mlflow.tags`).
- For invalidated runs (pod restart, cold-start outlier, aborted run, contamination), update `run_type` to `invalid` in MLflow and record the reason and superseding run ID in `mlflow.note.content`.
- Keep generic runner-feature verification runs tagged `run_type=smoke` without `study=qwen3-6-goodput` so study filters stay clean.

### Useful MLflow Filter Queries

- **All valid study runs**:
  `tags.study = 'qwen3-6-goodput' AND tags.run_type = 'benchmark'`
- **Production sweep comparison**:
  `tags.study = 'qwen3-6-goodput' AND tags.stage = 'prod' AND tags.run_type = 'benchmark'`
- **Single-experiment Stage 1 micro-sweep**:
  `tags.study = 'qwen3-6-goodput' AND tags.xp = 'A4' AND tags.stage = 'micro' AND tags.run_type = 'benchmark'`
- **Hardware scaling comparison (`prod`)**:
  `tags.study = 'qwen3-6-goodput' AND tags.stage = 'prod' AND tags.hardware = '4xL4' AND tags.run_type = 'benchmark'`

---

## 4. Roadmap–MLflow Sync Workflow

Run this checklist at the end of every experiment session so Git docs and MLflow never drift:

1. **Audit MLflow tags**: Confirm every new run has `run_type`, `study`, `xp`, `stage`, and `hardware`. Mark any bad/aborted/superseded run `run_type=invalid` with an explanatory `mlflow.note.content`.
2. **Update [results/](results/README.md)**:
   - Add a row to the Stage 2 Production Comparison Summary in [results/README.md](results/README.md) (if Stage 2 was run).
   - Append a new experiment section to the appropriate track file (`results/track-a/results.md` through `results/track-g/results.md`) using the [Result Entry Template](results/README.md#template-for-new-experiment-entries) with full MLflow run links, exact config delta, key metrics, caveats, and adopt/reject verdict.
3. **Update [README.md](README.md)**:
   - Update the experiment row in the Live Progress Dashboard (`Status`, `Key Result`, `Primary MLflow Runs`).
   - Update `Last Synced with MLflow` and `Current Best Configuration` if the champion config changed.
4. **Update [roadmap.md](roadmap.md)** if results change downstream priorities or reveal new constraints (as **A4** did for Stage 1 seed isolation).
5. **Commit and open a PR into `main`** so the updated roadmap state persists for subsequent runs.
