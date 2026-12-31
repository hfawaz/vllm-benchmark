# Prioritized Benchmark Roadmap (Tracks A, B, C, D, E, F & G)

Back to [Study Hub](README.md) · See also [Baseline Diagnosis](baseline-diagnosis.md) · [Methodology & MLflow](methodology-and-mlflow.md) · [Results](results/README.md)

All candidate vLLM flags below are verified against `vllm 0.21.0` and configured via native kebab-case keys under `deployment.vllmConfig` in the serving Helm chart.

---

## Completed Prerequisites

All major infrastructure blockers identified during initial diagnosis are now resolved:

1. **Helm chart native YAML vLLM config** *(Done)*:
   - Replaces the legacy fixed `deployment.args` allowlist (superseding the earlier `deployment.extraArgs` proposal).
   - Renders `deployment.vllmConfig` into a per-release `<fullname>-vllm-config` ConfigMap mounted at `/etc/vllm/config.yaml` and starts vLLM with `--config /etc/vllm/config.yaml`. Map values (such as `speculative-config`) are serialized with `toJson`, and `null` values drop inherited keys.
   - **Important boolean caveat**: vLLM's `--config` YAML loader omits `false` booleans instead of emitting `--no-<flag>`. To disable a default-true flag (such as `enable-prefix-caching` or `enable-chunked-prefill`), set `<flag>: null` **and** `no-<flag>: true`, then verify with `--inspect`. To disable a default-false flag inherited from base values (such as `enable-expert-parallel`), setting `enable-expert-parallel: null` is sufficient.
   - Use isolated temporary benchmark releases to avoid mutating production deployments.
2. **Isolated runner-managed warmup** *(Done)*:
   - Top-level `warmup` (`num_requests: 3`, `input_tokens: 64`, `output_tokens: 16`) sends fresh random prompts disjoint from the measured dataset before invoking `vllm bench serve --num-warmups 0`.
   - Eliminates the `baa9c8cc` Req #0 warmup prefix-cache contamination artifact; combining `warmup.num_requests > 0` or `simulation.prefix_cache.enabled: true` with `benchmark.num-warmups > 0` is rejected at config validation time.
3. **Configurable MLflow tags & pre-commit linting** *(Done)*:
   - `mlflow.tags` supports `study`, `xp`, `stage`, and `hardware` in YAML and Hydra overrides (`production.yaml` defaults to `study: qwen3-6-goodput`, `xp: baseline`, `stage: prod`, `hardware: 2xL4`, `request-rate: 0.03`).
   - `.githooks/pre-commit` lints staged Python (Ruff) and YAML (`yamllint`) files.

---

## Track A — vLLM Software Tuning on 2× L4 (`g2-standard-24`)

Test one lever at a time against the fixed workload (now on top of **A4 pure `TP=2`** unless testing EP interactions), then combine the winners. Ordered by bottleneck impact from the `0.03 RPS` and `0.0833 RPS` baselines (TTFT head-of-line blocking, decode chunk stalls, prefix-cache retention, and prefill compute ceiling):

| ID | Status | Experiment | `deployment.vllmConfig` Overrides (`vllm 0.21.0`) | Hypothesis & Expected Impact | Watch-outs / Validation |
| :---: | :---: | --- | --- | --- | --- |
| **A1** | **Done** *(Reject standalone)* | Short-request interleaving & lazy KV reservation | `long-prefill-token-threshold: 2112` (A1a); `scheduler-reserve-full-isl: null`, `no-scheduler-reserve-full-isl: true` (A1b). *(Note: `max-num-partial-prefills` / `max-long-partial-prefills` are unsupported in `vllm 0.21.0` V1.)* | **Verified (`0.05 RPS`, `n=100`)**: A1a (`lpt=2112`) lifted TTFT pass **`58% → 64%`** and cut median TTFT **`-40.1%`** (`2.99 → 1.79 s`), but rescued short prompts absorbed `600–1,170 ms` chunk stalls while decoding (`TPOT pass 73% → 65%`, `2` preemptions), netting `44.0%` goodput vs. A4 `47.0%`. A1b (`no-isl`) triggered **`16` preemptions** and `+121%` P95 TTFT (`45.0%` goodput). | Keep `scheduler_reserve_full_isl: true` on `2× L4`; revisit in **B3** (latest vLLM V1 scheduler) and **C1 (`4× L4`)**. See [track-a/results.md](results/track-a/results.md). |
| **A2** | **Done** *(Keep `4096`)* | Chunked prefill budget | `max-num-batched-tokens: 1280` (A2a, 1× Mamba block + decode headroom) and `8192` (A2b, 7× Mamba blocks) vs. `4096` | **Verified (`0.05 RPS`, `n=100`)**: `1280` regressed `-10 pp` (`37.0%` goodput, `48%` TTFT, `62%` TPOT) because `-14.5%` slower prefill stretched overlap windows while 1-block chunks still take `~200–350 ms >> 33.3 ms`. `8192` tied `47.0%` goodput with `-3.5%` faster solo prefill (`5.26 s`), `+2 pp` TPOT pass (`75%`), and **`-94%` P99 ITL** (`36.9 ms`), trading higher tail TPOT/median TTFT. | Keep `4096` on `2× L4`; re-test `8192` on **C1 (`4× L4`)**. See [track-a/results.md](results/track-a/results.md). |
| **A3** | **Done** *(Reject on `0.21.0`)* | Reclaim idle/dead VRAM & CPU KV offload | `max-cudagraph-capture-size: 8`, `max-num-seqs: 8`; `kv-offloading-backend: native`, `kv-offloading-size: 32` | **Verified (`0.05 RPS`, `n=100`)**: `OffloadingConnector` transfers GPU→CPU (`7+ GB`) then **crashes `EngineCore` on the first external hit** (`AssertionError: External KV connector is not verified yet` in `_mamba_block_aligned_split`, `scheduler.py:267`, invalid run `5ca488dd`). Standalone `cg=8, max-num-seqs=8` reclaimed `+6` blocks (`260 → 266`) but regressed **`-5.0 pp`** to `42.0%` (`862051b6`). | Blocked by vLLM `0.21.0` on hybrid Mamba `align`; re-test CPU KV offload on latest vLLM in **B2**. See [track-a/results.md](results/track-a/results.md). |
| **A4** | **Done** *(Adopt)* | Pure `TP=2` vs. Expert Parallel on PCIe | `enable-expert-parallel: null` (pure `TP=2`) vs. `true` | **Verified**: Pure `TP=2` avoids PCIe `allgather_reducescatter` EP dispatch/combine overhead, lifting calibrated `n=100` goodput by **+4–6 pp** (`56.0%` vs `52.0%` @ `0.025 RPS`, `47.0%` vs `41.0%` @ `0.05 RPS`), cutting mean/P95 TPOT by **18–52%**, and raising saturated throughput by **+10.7%** at `0.10 RPS` with identical `260`-block KV capacity. | See [track-a/results.md](results/track-a/results.md) for full Stage 1 & 2 numbers. |
| **A5** | **Done** *(Reject on `2× L4`)* | MoE & Attention backends on SM 8.9 | `moe-backend: marlin` vs. `triton`; `attention-backend: FLASHINFER` vs. `FLASH_ATTN` | **Verified (VRAM infeasible at `262k`)**: `marlin` repacking (`17.45 GiB` load, weight-only SM 8.9 fallback) left `2.36 < 2.57 GiB` KV (est. `240,768`); `FLASHINFER` (`0.61 GiB` CUDA graphs) left `2.20 < 2.57 GiB` (est. `223,872`). | Triton FP8 MoE + FA2 win on `2× L4` (triggered **A6**); revisit `FLASHINFER` in **B3** / **C1 (`4× L4`)**. |
| **A6** | **Done** *(Reject)* | Autotune L4 Triton FP8/MoE kernels (`A4-A6` & `A4-A6-A10b`) | Mounted 6 L4-tuned `fp8_w8a8` `[128,128]` JSONs (archived as MLflow artifacts `l4_triton_configs/` on `308fd3fa` & `778c4364`) via `VLLM_TUNED_CONFIG_FOLDER` + `fp8_utils/configs/` | **Verified (`1.01–2.59×` kernel speedup)**: Cut decode TPOT **-9–10%** (`10.60 ms` / `94.3 tok/s`) and warm `32k` TTFT **-6.2%** (`5.11 s`), with `A4-A6-A10b` (`778c4364`) hitting `49.0 ms` mean TPOT / `14.0 ms` med ITL — but **no goodput gain over A4** (`43.0%` / `45.0%` vs. `47.0%`, JIT compile risk on new `M` buckets). | Rejected for production (not worth custom JSON + Triton cache maintenance for zero goodput gain); keep **A4 pure `TP=2`** as `2× L4` champion. |
| **A7** | **Deferred** *(Move to C1)* | Native MTP speculative decoding | `speculative-config: {method: mtp, num_speculative_tokens: 1}` (and `2`, `3`) | Uses built-in `mtp_num_hidden_layers: 1` weights to lower decode ITL (`~12.1 ms → ~7–9 ms`), creating extra TPOT headroom. Deferred on `2× L4` since uncongested TPOT already passes `89%` and MTP consumes scarce KV VRAM. | Prioritize on **4× L4 (`C1`)** where KV VRAM is abundant; monitor high-concurrency throughput tradeoff. |
| **A8** | **Done** *(Reject on `2× L4`)* | PCIe `PHB` communication (`PP=2` & all-reduce) | `pipeline-parallel-size: 2, tensor-parallel-size: 1`; `disable-custom-all-reduce: true` (`cg=32` and `cg=8/seqs=8`) | **Verified (VRAM infeasible at `262k`)**: `PP=2` loaded `17.60 GiB` leaving `1.92 < 2.57 GiB` (est. `194,304`); `disable-custom-all-reduce` left `2.45 GiB` at `cg=32` (est. `250,272`) and `2.56 < 2.57 GiB` even at `cg=8/seqs=8` (est. `261,888`). | Revisit `disable-custom-all-reduce` and `PP` splits in **B3** / **C1 (`4× L4`)**. |
| **A9** | **Done** *(Unsupported in `0.21.0`)* | Hybrid Mamba prefix-cache granularity | `mamba-cache-mode: all` (vs. `align`) | **Verified (Unsupported in vLLM `0.21.0`)**: `Qwen3_5MoeForConditionalGeneration` does not support `mamba_cache_mode='all'`; vLLM logs warning and silently falls back to `'align'` (`1,056`-token block floor, `260` blocks). | Confirmed via `--inspect` and logs; re-test on latest vLLM in **B2**. |
| **A10** | **Done** *(Adopt A10b)* | Interactivity preset & graph fusion passes | `performance-mode: interactivity` (A10a); `compilation-config: {pass_config: {enable_qk_norm_rope_fusion: true, fuse_allreduce_rms: true}}` (A10b) | **Verified**: A10a dense `1..32` CUDA graphs took `0.75 GiB`, leaving `2.06 < 2.57 GiB` (infeasible on `2× L4` at `262k`). A10b (`enable_qk_norm_rope_fusion`, zero VRAM cost) cut solo TTFT **-4.4–15.1%** and tied **`47.0%`** @ `0.05 RPS` (`e25d5d35`). | Adopt `enable_qk_norm_rope_fusion: true` on `2× L4` & `4× L4`; revisit `interactivity` and `fuse_allreduce_rms` in **B3** / **C1 (`4× L4`)**. |

### Excluded Levers

- **Disabling the vision encoder (`language-model-only: true`)**: excluded because production workloads include image inputs.
- **FP8 KV cache / reduced-precision Mamba SSM cache**: excluded to avoid any accuracy impact.
- **Disabling prefix caching (`mamba-cache-mode: none` / `no-enable-prefix-caching: true`)**: excluded because production relies on high prefix-cache hit rates.

---

## Track B — vLLM Engine Upgrade to `v0.36.0` (`2× L4`, `g2-standard-24`) *(Done)*

Evaluated upgrading the serving image from **`vllm 0.21.0`** to official **`vllm/vllm-openai:v0.36.0`** (CUDA 13.2 / Python 3.14; benchmark client `Dockerfile` upgraded to `vllm/vllm-openai-cpu:v0.36.0-x86_64`) on `2× L4` before hardware scaling in Track C:

| ID | Status | Experiment | Scope / Overrides (`vllm 0.36.0`) | Verified Outcome | Watch-outs / Validation |
| :---: | :---: | --- | --- | --- | --- |
| **B1** | **Done** *(Baseline)* | `v0.36.0` compatibility & A4+A10b parity | `vllm/vllm-openai:v0.36.0`, `enable-expert-parallel: null`, `no-enable-extensible-kv-cache: true`, `enable_qk_norm_rope_fusion: true` | **Verified**: Boots cleanly on GKE driver `580.178.04` (CUDA 13.2), vision/tool/reasoning verified, `264` blocks (`276.8k` KV). Decode `-10.4%` (`10.57 ms`), but `0.05 RPS` regressed to `42.0%` (`-5 pp` vs A4) due to Marlin W8A16 prefill + default breakable CG disabling `torch.compile`. | Default `extensible_kv_cache=True` crashes `262k` startup (`1.41 < 2.59 GiB`); always set `no-enable-extensible-kv-cache: true` on `2× L4`. See [track-b/results.md](results/track-b/results.md). |
| **B2** | **Done** *(Adopt both)* | Hybrid Mamba prefix-cache unlocks (`B2-A3` & `B2-A9`) | **B2a**: `kv-offloading-backend: native, kv-offloading-size: 32`; **B2b**: `prefix-match-unit: 64, enable-mamba-shared-prefix-checkpoint: true` *(replaces removed `mamba-cache-mode`)* | **Verified (`0.05 RPS`, `n=100`)**: **B2a** ran `0` crashes (`1.66M` CPU KV tokens, `5.41%` hits `54×` vs `0.21.0`, `-33%` P95 TPOT vs B1, `42.0%`); **B2b** lifted goodput **`+3 pp` to `45.0%`** (`58%` TTFT / `73%` TPOT, `2.73 s` med TTFT, `13.91 ms` med ITL, `14×` GPU hits). | `/reset_prefix_cache` does not clear CPU KV pool; cycle pod (`0 → 1`) between runs with offload enabled. See [track-b/results.md](results/track-b/results.md). |
| **B3** | **Done** *(Adopt `bcg=0` + `FI`)* | Scheduler, VRAM-margin & kernel re-checks (`B3a`–`B3d`) | `VLLM_USE_BREAKABLE_CUDAGRAPH=0` + **B3a** `VLLM_STRICT_QUANT_SCHEME=1` (W8A8), **B3b** `use-replayssm: true`, **B3c** `disable-custom-all-reduce: true`, **B3d** `attention-backend: FLASHINFER` | **Verified**: `VLLM_USE_BREAKABLE_CUDAGRAPH=0` unlocks `+24–27k` GPU KV tokens (`278–281` blk), fitting both `FLASHINFER` (**B3d**: **`10.40 ms` / `96.2 tok/s`** study-record decode, `291.5k` KV) and NCCL (**B3c**, rejected `+6%` slower); W8A8 (**B3a**) slower decode (`12.43 ms`); ReplaySSM (**B3b**) `10.45 ms` (`1280` blk, hold for C1). | `max-num-partial-prefills` remains absent in V1; new `cache-aware-admission-window` / `prefill-schedule-interval` available for C1. See [track-b/results.md](results/track-b/results.md). |
| **B4** | **Done** *(Adopt & Freeze `v0.36.0`)* | Track B champion validation & engine freeze | **B4**: `A4` + `no-enable-extensible-kv-cache: true` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0` + `FLASHINFER` + `offload32` + `prefix-match-unit: 64` + shared ckpt + `A10b` | **Verified (`0.025 / 0.05 / 0.10 RPS`, `n=100`)**: `55.0% / 47.0% / 6.0%` goodput (matching A4 `56% / 47% / 6%`) while beating A4 on TTFT pass at every RPS (`65% / 59% / 9%`), `0.05` TPOT pass (`77%`), med/mean TTFT (`-5–23%`), P99 ITL (`-39%` @ `0.025`), saturated tok/s (`+5.4%`, `2` vs `4` timeouts), and **`5.53%–10.23%` cache hits (`34–79×`)**. | **Frozen `vllm 0.36.0` for Track C**; mirror `vllm/vllm-openai:v0.36.0` to a private registry prior to production rollout. See [track-b/results.md](results/track-b/results.md). |

---

## Track C — Scaling Across Existing GKE Node Pools (Iso-GPU Compute Comparisons) *(Done)*

GPU node pool tiers evaluated on the cluster:

| Node Pool Tier | Machine Type | GPUs / Total VRAM | `hardware` Tag (1 replica / iso-GPU multi-replica) | Role in Benchmark Plan |
| --- | --- | --- | --- | --- |
| `2× L4` pool | `g2-standard-24` | 2× L4 (48 GB) | `2xL4` (`1×2`), `2r-2xL4` (`2×2 = 4 GPUs`), `4r-2xL4` (`4×2 = 8 GPUs`) | Baseline, Track A/B tuning, & iso-GPU horizontal comparators |
| `4× L4` pool | `g2-standard-48` | 4× L4 (96 GB) | `4xL4` (`1×4 = 4 GPUs`), `2r-4xL4` (`2×4 = 8 GPUs`) | **Primary scaling candidate (`TP=4`)** |
| `8× L4` pool | `g2-standard-96` | 8× L4 (192 GB) | `8xL4` (`1×8 = 8 GPUs`) | Exploratory upper-bound (`TP=8`) |
| `1× RTX PRO 6000` pool | `g4-standard-48` | 1× RTX PRO 6000 (96 GB) | `1xRTX6000` | Optional non-L4 reference frontier |

### Mandatory Fair Iso-GPU Comparison Rule

Whenever comparing a larger-TP deployment against a smaller-TP deployment (e.g., **`4× L4` vs. `2× L4`**), **both sides MUST use identical total GPU compute** via fixed replica counts (autoscaling and scale-to-zero remain prohibited during benchmark runs):

- **4-GPU comparison (`C1`)**: Compare **`1× (4× L4 TP=4)`** (`hardware=4xL4`, 1 pod × 4 GPUs = **4 L4s total**) against **`2× (2× L4 TP=2)`** (`hardware=2r-2xL4`, **2 fixed replicas** × 2 GPUs = **4 L4s total** — pinned via `deployment.initialReplicas: 2`, `keda.autoscaling.minReplicas: "2"`, `maxReplicas: "2"` on 2 dedicated `g2-standard-24` nodes). Run this iso-GPU comparator for both the baseline config and the Track A/B `2× L4` champion.
- **8-GPU comparison (`C2`)**: Compare **`1× (8× L4 TP=8)`** (`hardware=8xL4`, **8 L4s total**) against **`2× (4× L4 TP=4)`** (`hardware=2r-4xL4`, 2 fixed replicas = **8 L4s total**) and/or **`4× (2× L4 TP=2)`** (`hardware=4r-2xL4`, 4 fixed replicas = **8 L4s total**).

### C1. 4× L4 (`PP=2, TP=2` vs. `TP=4`) vs. Iso-GPU `2× (2× L4 TP=2)` *(Done — Adopt `PP=2, TP=2 + A1a`)*

- **Critical PCIe Topology Finding**: On `g2-standard-48` (all-`PHB` PCIe), vLLM disables custom P2P all-reduce on > 2 PCIe GPUs and falls back to `PYNCCL`. Naive **`TP=4`** (`EP=off` and `EP=on`, `1,195k` KV) collapsed to **`30.0%` goodput at `0.10 RPS`** (`-17.0 pp` vs. `2× [2× L4 TP=2]` **`47.0%`**).
- **`PP=2, TP=2` (`A8`) Breakthrough**: Setting `pipeline-parallel-size: 2, tensor-parallel-size: 2` retains 2-GPU custom P2P all-reduce and eliminates `num_key_value_heads=2` KV duplication — nearly doubling GPU KV cache to **`2,280,652` tokens (`8.70×` @ `262k`)**, cutting `32k` TTFT `-35%` (`5.44 → 3.53 s`, `100%` pass), and boosting `32k-c4` throughput `+50%` (`8,470 tok/s`).
- **Track A/B Lever Redo on `4× L4 PP=2, TP=2`**:
  - **Adopt `A1a` (`long-prefill-token-threshold: 4096`)**: Lifted `0.10 RPS` goodput **`+3.0 pp` (`41.0% → 44.0%`, `68%` TTFT / `58%` TPOT, `-24%` P95 ITL to `32.3 ms`)**. Keep `max-num-seqs: 16` (stacking `A10a` `max-num-seqs: 32` diluted goodput back to `41.0%`).
  - **Reject `A7` (MTP-2)** (`70.1%` accept / `2.40` len, `40.0%` @ `0.10 RPS` with `+13.5%` mean TTFT penalty), **`B3a` (W8A8)** (slower decode, no prefill gain), **`A2b` (`8192` on `PP=2`)** (300s engine timeout on `32k-c1`, invalid `f91c41dd`), and **`B3b` (`use-replayssm`)** (incompatible with KV offload connectors).
- **Iso-GPU 4-L4 Verdict**: `4× L4 PP=2, TP=2` matches `2× (2× L4)` on goodput (`57%` vs `58%` @ `0.05 RPS`; `44%` vs `47%` @ `0.10 RPS`) while delivering `+7–12 pp` higher TTFT pass (`68–69%`), `-38–45%` lower mean TTFT, `2.3×` GPU cache hits, and `+20.5%` higher peak throughput (`5,876` vs `4,877 tok/s` @ `0.25 RPS`). See [track-c/results.md](results/track-c/results.md).

### C2. Iso-GPU 8-L4 Comparison (`1× [8× L4 PP=4, TP=2]` vs. `2× [4× L4 PP=2, TP=2]` vs. `4× [2× L4 TP=2]`) *(Done — Adopt `2r-4xL4`)*

- **`TP=8` (`EP=off` and `EP=on`) Structurally Incompatible**: Both failed model load on `g2-standard-96` (`ValueError: Weight input_size_per_partition = 64 is not divisible by weight quantization block_k = 128`, since expert/shared-expert `N=512` gives `512 / 8 = 64 < 128`).
- **`1× (8× L4 PP=4, TP=2 + A1a)` (`g2-standard-96`, dual-NUMA `GPU0–3` / `GPU4–7`)**: Unlocked **`5.14M` GPU KV cache (`19.60×` @ `262k`)**, **`2.27 s` `32k-c1`**, **`4.73 s` `32k-c4` (`14,108 tok/s`)**, **`11.26 s` `128k-c1`**, and the **study's best TTFT (`76%` pass & `4.00 s` mean TTFT @ `0.10 RPS`; `60%` pass & `6.15 s` mean / `7,926 tok/s` @ `0.25 RPS`)**, but single-pipeline decode interference capped joint goodput at `59.0%` (`0.10 RPS`) and `18.0%` (`0.25 RPS`).
- **`2× (4× L4 PP=2, TP=2 + A1a + A10a)` (`2r-4xL4`, 8 L4s)** decisively won joint goodput across all 8-L4 topologies:
  - **`0.10 RPS`**: **`68.0%` study-record goodput** (**`+9 pp`** vs. `1× 8× L4` `59.0%`, **`+10 pp`** vs. `4× 2× L4` `58.0%`), `72%` TTFT / `88%` TPOT, `1.02 s` med / `5.63 s` mean TTFT, `34.9 ms` P99 ITL.
  - **`0.25 RPS`**: **`36.0%`** goodput (`2×` higher than `1× 8× L4` `18.0%`), **`+30.8%` throughput (`7,876` vs `6,019 tok/s`)** & **`5.4×` faster mean TTFT (`7.87 s` vs `42.26 s`)** vs. `4r-2xL4`, and **`8,573 tok/s` peak @ `0.50 RPS`** (`0` timeouts).

### C3. 1× RTX PRO 6000 (`TP=1`) *(Skipped — GCE Stockout)*

- `g4-standard-48` (`1× RTX PRO 6000` pool) hit persistent `GCE out of resources` across 3 scale-up attempts; skipped.

---

## Track D — vLLM-Native Data Parallelism (`--data-parallel-size`) *(Done — Reject on PCIe L4s)*

Track C evaluated **Kubernetes-level data parallelism** (multiple fixed replicas behind GKE Gateway Envoy round-robin), revealing per-pod token-length skew under blind request-count round-robin (`4× [2× L4]` @ `0.25 RPS` sent `1.41M` input tokens to one pod and `0.39M` to another). Track D evaluated **vLLM-native `--data-parallel-size` (`DP > 1`)** on frozen `vllm/vllm-openai:v0.36.0` (single-pod internal load-aware `DPLBAsyncMPClient` routing) directly against the Track C Kubernetes multi-replica baselines at exact equal GPU compute:

- **Critical `vllm 0.36.0` MoE DP Mechanism**: For MoE models (`is_moe=True`), `v0.36.0` **always** runs lockstep `DPEngineCoreProc` waves (`enable_wave_coordination=True`) and flattens MoE sharding across `DP × TP` (`AgRsAll2AllManager` `AllGather+ReduceScatter` across all `DP × TP` GPUs) even with `enable-expert-parallel` disabled. On PCIe L4s (`PHB` / dual-NUMA `SYS`), any DP rank executing a prefill chunk stalls decoding across all peer ranks for `~850–1,528 ms` P99 ITL, **crippling goodput by `-22` to `-46 pp`** vs. independent Kubernetes replicas.

| ID | Status | Experiment | `deployment.vllmConfig` Scope (`vllm 0.36.0`) | Verified Outcome (`0.10 RPS`, `n=100`) | Watch-outs / Validation |
| :---: | :---: | --- | --- | --- | --- |
| **D1** | **Done** *(Reject)* | `DP=2, TP=2` (`EP=off` & `EP=on`) on `4× L4` (`g2-standard-48`) | **D1a**: `data-parallel-size: 2`, `tensor-parallel-size: 2`, `enable-expert-parallel: null`; **D1b**: `enable-expert-parallel: true` + frozen `B4` (`hardware=4xL4`, `2.07–2.09M` total GPU KV) | **`20.0%`** (`D1a`: `49%` TTFT / `26%` TPOT, `1,528 ms` P99 ITL, `1` timeout) & **`22.0%`** (`D1b`: `54%` TTFT / `23%` TPOT, `1,380 ms` P99 ITL, `1` timeout) — **`-25–27 pp` worse** than `2× (2× L4)` (`47.0%`) and `-22–24 pp` worse than `1× (4× L4 PP2+A1a)` (`44.0%`). | `OffloadingConnector` & `--inspect` work across DP ranks; lockstep MoE waves destroy decode isolation. See [track-d/results.md](results/track-d/results.md). |
| **D2** | **Done** *(Reject)* | `DP=2, PP=2, TP=2` (`EP=off`/`on`) & `DP=4, TP=2` (`EP=on`) on `8× L4` (`g2-standard-96`) | **D2a** (`EP=off`/`on`): `DP=2, PP=2, TP=2`, `lpt=4096`, `gpu-mem=0.95` (`5.78–5.80M` GPU KV); **D2b-EP**: `DP=4, TP=2, EP=true`, `gpu-mem=0.95` (`5.39M` GPU KV) | **`D2a` (`EP=off`) `36.0%`** (`68%` TTFT / `47%` TPOT, `1,135 ms` P99 ITL), **`D2a-EP` `26.0%`** (`73%` TTFT / `32%` TPOT, `5.40 s` mean TTFT), **`D2b-EP` `22.0%`** (`60%` TTFT / `27%` TPOT, `1,527 ms` P99 ITL, `1` timeout) — **`-32–46 pp` worse** than Track C champion `2× (4× L4 PP2)` (`68.0%`). | `D2b EP=off` structurally fails (`512/8=64 < block_k=128`); `DP=2, PP=2, TP=2` still crosses NUMA `SYS` for MoE All-to-All. `gpu-memory-utilization: 0.95` needed on 8-GPU pod (`21.59/22.03 GiB` free at init). See [track-d/results.md](results/track-d/results.md). |
| **D3** | **Done** *(Reject)* | `DP + EP` (DP-Attention + EP-MoE) & cache-aware DP routing | Tested `enable-expert-parallel: true` across `D1b` (`4× L4`), `D2a-EP`, and `D2b-EP` (`8× L4`); audited `v0.36.0` `DPLBAsyncMPClient` & `cache-aware-admission-window` | `DP+EP` sped `32k-c4` prefill `+23–43%` (full `N=512` tiles) but slowed solo decode `+40–58%` (`16.5–20.2 ms`) and kept `1,045–1,527 ms` lockstep ITL stalls. `v0.36.0` `DPLBAsyncMPClient` has no cross-rank prefix-cache routing (`data-parallel-hybrid-lb` is multi-node only; `cache-aware-admission-window` is per-engine only). | Keep independent K8s replicas (`2× 4× L4 PP2+A1a`); evaluate an external LLM-aware router (Gateway API Inference Extension / `llm-d`) if smart cross-pod routing is needed later. |

---

## Track E — vLLM-Native Disaggregated Prefilling (P/D) *(Done — Closed as Non-Viable on PCIe L4s)*

Evaluate whether separating compute-heavy prompt prefill from latency-sensitive token generation reduces decode stalls and improves end-to-end goodput on the frozen `v0.36.0` engine. Follow the [official vLLM disaggregated prefilling guide](https://docs.vllm.ai/en/latest/features/disagg_prefill/) using native GKE Inference Gateway + `llm-d` v0.9.0 P/D overlays (which supersede earlier toy-proxy overlays). In this architecture, the `llm-d` Endpoint Picker (`inferencepool` chart `v1.5.0`, `pd-inferencepool.yaml`) routes `/v1/chat/completions` and `/v1/completions` using separate `prefill` / `decode` scheduling profiles to the decode pod's `llm-d-router-disagg-sidecar:v0.9.0` (`routing-proxy`), which coordinates prefill → decode NIXL handoff and forwards the client's `Authorization: Bearer <API_KEY>` header to vLLM. The primary hypothesis is lower tail ITL and higher SLO-qualified goodput; measure throughput independently. Use isolated temporary releases and fixed replica counts on dedicated nodes as described in [the P/D runbook](methodology-and-mlflow.md#disaggregated-prefilldecode-track-e).

### E1 — KV transfer and cache compatibility

Start with one prefill and one decode worker, each on a dedicated 2-L4 node (`TP=2, PP=1`). Use `NixlConnector` with failure policy `fail`, following the [NIXL usage guide](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/) and the [upstream accuracy test](https://github.com/vllm-project/vllm/blob/main/tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh). Verify connector support on the pinned image, matching model, attention backend, cache dtype and compatible hybrid cache layout on both roles. Compare deterministic responses against colocated serving and verify that decode actually consumes transferred state.

| XP | Status | Experiment | Validation |
| :---: | --- | --- | --- |
| **E1a** | **Done** *(Smoke)* | Basic NIXL transfer | [Live result](results/track-e/results.md) (historical MLflow `xp=E1`): 26- and 6,433-token output parity; cross-node hybrid state transfer and 2/2 streaming requests at 100% goodput with `max-model-len=32768`. |
| **E1b** | **Done** *(Smoke)* | Full production context | Verified at `262144` (`11e60ce3`): `3/3` correct & parity passed, `422,393` ext KV tokens, `8.88 GB` transferred. |
| **E1c** | **Done** *(Smoke)* | GPU prefix-cache reuse | Verified at `262144` (`1d63af88`): `4/4` correct & parity passed, `66,453` ext KV tokens, `1.68 GB` transferred. |
| **E1d** | **Done** *(Smoke)* | B4 CPU KV offload compatibility | Verified with `MultiConnector` (`NixlConnector` + 32 GiB `OffloadingConnector`) at `262144` (`b41d8963`): `5/5` correct, `1/1` parity passed, `499,854` ext KV tokens, `10.57 GB` transferred. |
| **E1e** | **Done** *(Smoke)* | B4 hybrid shared-prefix settings | Verified with `prefix-match-unit: 64` + shared checkpoint (`3821040e`): `4/4` correct & parity passed, `244,444` ext KV tokens, `5.32 GB` transferred. |
| **E1f** | **Done** *(Smoke)* | Concurrent transfers | Verified `1024-c2/c4` and `32768-c2/c4` (`cdc17e3f`, `c2151f7c`, `584cd1da`, `900d1062`): `0` failures, up to `9,535 tok/s` @ `32k-c4`. |

Use `MooncakeConnector` as a fallback only if NIXL is incompatible with the required hybrid model/production context and the pinned image supports it. Stop if no compatible connector is available. Retain all feasible B4 optimizations, and record the effective configuration of both roles.

### E2 — Iso-GPU disaggregated topology comparisons

Use fixed replicas on dedicated nodes and one end-to-end proxy endpoint. Two-GPU workers use `TP=2, PP=1`; prefer `PP=2, TP=2` on four-GPU prefill workers. Keep the routing policy fixed within Track E (including its colocated control where possible); evaluate prefix-aware and context-length routing in Track F.

| XP | Prefill pool | Decode pool | Total L4s | Status |
| :---: | --- | --- | :---: | --- |
| **E2a** | 1 × 2 L4 | 1 × 2 L4 | 4 | **Done** (`15.0%` @ `0.10 RPS`, [`e213dd1e`](results/track-e/results.md)) |
| **E2b** | 2 × 2 L4 | 2 × 2 L4 | 8 | **Done** (`54.0%` @ `0.10 RPS`, [`16a8b627`](results/track-e/results.md)) — best NIXL (`252.1 MB/s`), P99 ITL (`35.74 ms`), & P95/P99 TTFT (`54.5/82.5 s`) |
| **E2c** | 1 × 4 L4 | 2 × 2 L4 | 8 | **Done** (`61.0%` @ `0.10 RPS`, `E2c+A1a`: `60.0%` [`76333d42`](results/track-e/results.md); `8.0%` / **`7,968 tok/s`** @ `0.25 RPS` [`87cf5729`](results/track-e/results.md)) — `PP=2, TP=2` producer gate **PASSED**; best Track E TTFT (`8.15–8.69 s` mean), E2EL (`17.35 s`), & P99 ITL (`32.50 ms`!) |
| **E2d** | 2 × 2 L4 | 1 × 4 L4 | 8 | Skipped (closed — `4× L4` decode forces `TP=4` PCIe `PYNCCL`) |
| **E2e** | 1 × 4 L4 | 1 × 4 L4 | 8 | Skipped (closed — `4× L4` decode `TP=4` + single prefill worker) |
| **E2f** | 3 × 2 L4 | 1 × 2 L4 | 8 | **Done** (`61.0%` @ `0.10 RPS`, [`327db6a0`](results/track-e/results.md)) — beats colocated `4× 2L4` (`58%`) & `1× 8L4` (`59%`); aggregate NIXL jumped `2.57×` to `187.2 MB/s` |
| **E2g** | 1 × 2 L4 | 3 × 2 L4 | 8 | Skipped (closed — `1× 2L4` prefill saturates TTFT at `15.0%`) |
| **E2h** | 1 × 2 L4 | 1 × 2 L4 | 4 | **Done** (`15.0%` @ `0.10 RPS`, [`b7d41196`](results/track-e/results.md)) — same-node `veth` TCP matched cross-node `E2a` (`73.3` vs `72.8 MB/s`), proving the bottleneck is UCX TCP/NIXL, not VPC |

### E2 follow-up diagnostics (NIXL cross-node & same-node transport)

- **Cross-node bandwidth diagnosis (`E2a` / `E2f` finding)**: `E2a` (`e213dd1e`, `1P+1D`) averaged `~72.8 MB/s` (`78.22 GB` in `1,075.08 s`). Scaling to `3P+1D` in **`E2f` (`327db6a0`)** lifted aggregate cross-node NIXL **`2.57×` to `~187.2 MB/s`** (`78.13 GB` in `417.38 s`, `61.0%` goodput), proving the `~73 MB/s` ceiling is **per prefill worker / per UCX peer endpoint**, not decode NIC or VPC saturation.
- **Same-node P/D (`E2h`) & transport probes**: `E2h` (`b7d41196`) over standard pod `veth` TCP matched `E2a` (`~73.3 MB/s`). Follow-up probes on `g2-standard-48` (`nvidia-smi topo -p2p r` = `OK`) — `E2h-ipc` (`UCX_TLS=tcp,cuda_copy,cuda_ipc`, `233.8 MB/s` `32k-c4`), `E2h-ipcs` (strict `cuda_ipc,cuda_copy`, crashed `NIXL_ERR_BACKEND`), `E2h-nt4` (`num_threads: 4`, `226.6 MB/s` `32k-c4`), and `E2h-hostid` (shared `/etc/hostid`, `349.4 MB/s` `1k`) — all confirmed UCX still classifies the separate peer pod as `inter-node tcp/eth0` (`cma/memory` only appeared for `self`/`intra-node`). Remaining follow-ups:
  - **Same-node namespace sharing (`E2h-spod` done)**: Using `shareProcessNamespace: true` + `hostIPC: true` in a single pod unlocked UCX **`intra-node cfg#2 rma_am(tcp/eth0) device(cuda_ipc/cuda) am(tcp/eth0 cma/memory cuda_ipc/cuda)`** without `hostNetwork: true` or `EPP` port-8000 collisions. Throughput rose to **`444.3 MB/s`** (`1k`), **`462.3 MB/s`** (`24k` seq), and **`283.0 MB/s`** (`24k-c4` eff_bw, `0` failures) — still **`23×` slower** than same-pod `OffloadingConnector` (`6.49 GB/s`).
  - **`NixlConnector` `kv_connector_extra_config` knobs (`v0.36.0`)**: **`NixlPushConnector` (`E3c-push` done — Reject)**: booted cleanly inside `MultiConnector`, but `llm-d-router-disagg-sidecar:v0.9.0` omits `transfer_id` (double-prefill) and direct `transfer_id` probing hit only `329.4` (`1k`), `251.9` (`24k`), and `202.4 MB/s` (`24k-c4`, `89–99%` `nixl_post_time`) — slower than Pull (`num_threads: 4` also gave no gain). Remaining untested: `kv_recompute_threshold` (default `64`), `mamba_checkpoint_backoff`, and `bidirectional_kv_xfer`.
  - **EPP prefill load-balancing (`E2f-bal` done)**: [`188f6d91`](results/track-e/results.md) tested `prefix-cache-scorer: 1` / `queue-scorer: 4` (vs. `E2f`'s `3` / `2`) → **`62.0%` goodput** (`+1.0 pt`, new Track E best), P99 TTFT `-10.2%` (`116.85 → 104.99 s`), aggregate NIXL **`201.6 MB/s`** (`+7.7%`), max-pod skew `1.72M → 1.48M`.

The [upstream NIXL compatibility matrix](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/) documents hybrid SSM support and restricts pipeline parallelism to the producer. Verify capabilities against the frozen v0.36.0 image. For E2c–E2e, verify heterogeneous TP/PP and hybrid state-layout compatibility before running workloads; keep decode at `PP=1` unless support is established. A four-GPU decode worker can be tested with `TP=4, PP=1` if compatible, accounting for Track C's PCIe and KV-duplication findings. Record unsupported cells as skipped with their reason.

### E3 — Role-specific parameter tuning *(Closed — see [track-e/results.md](results/track-e/results.md))*

Screen one lever on one role at a time against its E2 baseline, using the strongest compatible topology at each GPU budget. Reuse the selected parameters for subsequent screens only after measuring their individual effect. Candidate values below are screening ranges; verify the flags, effective settings, minimum context capacity and connector compatibility on the pinned image before running them.

| XP | Lever | Prefill candidates | Decode candidates |
| :---: | --- | --- | --- |
| **E3a** | `max-num-batched-tokens` | 4096, ~~8192~~ *(OOM @ 262k on 2× L4)*, 16384 | 1280, 4096 |
| **E3b** | `max-num-seqs` | 4, 8, 16, 32 | 8, 16, 32, 64 |
| **E3c** | `long-prefill-token-threshold` | 0, **4096** *(tied `62.0%` @ `0.10`, P90 TTFT `-34%`; `17.0%` @ `0.25`)*, 8192 | Keep baseline |
| **E3d** | `gpu-memory-utilization` | 0.92, 0.95, 0.98 | 0.92, 0.95, 0.98 |
| **E3e** | `max-cudagraph-capture-size` | 8, 16, 32 | 16, 32, 64 |
| **E3f** | `enable-expert-parallel` | Off, on | Off, on |
| **E3g** | `speculative-config` (MTP) | Keep baseline | 1, 2, 3 speculative tokens, if compatible with producer/consumer cache layout |
| **E3h** | CPU KV offload size | 0, 16, 32 GiB | 0, 16, 32 GiB (only if E1d passes) |

For E3h, zero offload means removing the offload backend and size flags. Revisit larger prefill token budgets and decode concurrency because dedicated decode workers may avoid the mixed-batch stalls observed in Tracks A–D. Record startup failures, KV capacity, preemptions, per-role utilization and CPU memory use. Preserve the study's model precision and prefix caching.

### E4 — Final champion validation and fair comparison with Tracks A–D *(Closed — see [track-e/results.md](results/track-e/results.md))*

Combine adopted E1 cache settings and E3 parameters on the best E2 topology at each GPU budget. Rerun the complete diagnostic micro-sweep and fixed-100 production RPS ladder. Historical reference goodput at 0.10 RPS follows.

| Track | Colocated architecture | Total L4s | Goodput |
| --- | --- | :---: | ---: |
| A4 / B4 | 1 × 2 L4 TP=2 | 2 | 6% (both; historical single-worker reference) |
| C1 | 2 × 2 L4 TP=2, B4 | 4 | **47%** |
| C1 | 1 × 4 L4 PP=2, TP=2 + A1a | 4 | 44% |
| D1 | Native DP=2, TP=2, EP=on (D1b) | 4 | 22% |
| C2 | 4 × 2 L4 TP=2, B4 | 8 | 58% |
| C2 | 1 × 8 L4 PP=4, TP=2 + A1a | 8 | 59% |
| C2 | 2 × 4 L4 PP=2, TP=2 + A1a + A10a | 8 | **68%** |
| D2 | Native DP=2, PP=2, TP=2, EP=off (D2a) | 8 | 36% |

See [Track A](results/track-a/results.md), [Track B](results/track-b/results.md), [Track C](results/track-c/results.md) and [Track D](results/track-d/results.md). The A/B single-worker results provide historical context; compare architecture gains at equal GPU budgets against C1/C2 and D1/D2.

- Freeze the serving image, model, precision, production context limit, tokenizer, workload distribution, prefix simulation (three prefixes), measured input/output lengths, seed, burstiness and RPS ladder. Use paired seeds across candidates per cell and distinct seeds between micro-sweep cells.
- Use identical isolated warmup and clean cache state at the start of each RPS step, including CPU offload where enabled. Preserve TTFT ≤ 5 s and TPOT ≤ 33.33 ms. Measure client-visible streaming latency through the proxy, including handoff. Treat timeouts or failed requests as SLO failures.
- Compare with historical tuned champions for the deployment decision. Also run matched colocated controls on the same worker shapes with the same supported cache/engine settings and request routing where feasible, especially if NIXL requires dropping B4 settings. Account for proxy and ingress latency; document any unavoidable differences.
- Run Stage 1 (`1k/8k/32k/128k`, concurrency 1 and 4, output 128) followed by Stage 2 (`n=100`, 0.025/0.05/0.10/0.25/0.50/1.0 RPS, existing early-stop procedure). Profile TTFT, TPOT, ITL, E2EL, joint goodput, throughput, queueing, per-role GPU and cache utilization, KV transfer metrics, and per-node CPU/RAM.
- Select by joint goodput and sustainable RPS at ≥95% attainment. Aim to exceed C1's 47% and C2's 68% at 0.10 RPS while reducing tail ITL. Report the observed ceiling if no candidate meets 95%.

Tag runs with the explicit XP/subvariant, stage, hardware and role configuration. Advance to Track F once the P/D feasibility and performance verdict is recorded. The raw L4 prefill ceiling and state-transfer latency remain part of the end-to-end TTFT assessment.

---

## Track F — Benchmark Methodology & Workload Alignment

1. **F1 — Two-stage evaluation loop** *(Done)*:
   - **Stage 1 (diagnostic micro-sweep)**: Synthetic random prompts at `1k`, `8k`, `32k`, `128k` input tokens (`output=128`) at `concurrency=1` and `concurrency=4`. Quickly isolates raw prefill tok/s, solo ITL, and chunk-interference TPOT before committing to 33-minute runs.
   - **Lesson learned from A4**: Never reuse the same `benchmark.seed` across consecutive `c1` and `c4` micro-sweep runs on the same pod! Assign a unique `benchmark.seed` per `(length, concurrency)` cell (see [methodology-and-mlflow.md](methodology-and-mlflow.md)) and keep `warmup.num_requests=3` enabled on fresh pods to avoid cold-start spikes like `1c4730c4`.
   - **Stage 2 (fixed-100 production RPS sweep)**: Run `+benchmark.num-prompts=100` across **`0.025`, `0.05`, `0.1`, `0.25`, `0.5`, `1.0` RPS** (starting at `0.1 RPS`, stepping down if `< 95%` or up if `≥ 95%`, and stopping once clearly saturated) to find the **maximum sustainable RPS at ≥ 95% goodput attainment**.
2. **F2 — Warmup isolation & low-RPS prefix-cache coverage calibration** *(Done)*:
   - **Warmup isolation (Done)**: Runner-managed isolated warmup (`warmup.num_requests=3`, `benchmark.num-warmups=0`) prevents Req #0 pre-caching.
   - **Low-RPS prefix-cache coverage (Done)**: `production.yaml` defaults to `simulation.prefix_cache.num_prefixes: 3`, and Stage 2 standardizes on fixed `+benchmark.num-prompts=100` across the RPS ladder (`0.025 → 1.0 RPS`) for 1% goodput resolution and consistent shared-prefix coverage.
3. **F3 — Context-length routing / tiering** *(Done — Adopt `F3b` soft spillover)*:
   - Benchmarked `llm-d` v0.9.0 `context-length-aware` (`ctx-*.yaml`) at equal 8-L4 compute across `F3a` (`2× 2L4 + 1× 4L4`, hard), `F3b` (`2× 2L4 + 1× 4L4`, **soft `enableFiltering: false`**), and `F3c` (`1× 4L4 + 1× 4L4`, hard).
   - **`F3b` set all-time study records: `70.0%` @ `0.10 RPS`** (`94.3%` on `≤32k`, `718 ms` med TTFT) and **`62.0%` @ `0.25 RPS`** (**`+26.0 pp`** vs `C2` `36.0%`, `-43.6%` mean TTFT vs `F3a`). See [track-f/results.md](results/track-f/results.md).
4. **F4 — Prefix-aware routing** *(Done — Keep `prefix:3, queue:2`)*:
   - Benchmarked `llm-d` v0.9.0 EPP (`inferencepool.yaml`) on `2× [4× L4 PP=2, TP=2 + B4 + A1a]` comparing `F4a` (`prefix:3, queue:2`) vs `F4b` (`queue:4, prefix:1`).
   - **`F4a` doubled GPU cache hits** (`3.56% → 8.49%` @ `0.10`, `6.23% → 13.09%` @ `0.25`) and beat C2 at `0.25 RPS` (**`38.0%`** vs `36.0%`, **`+12 pp` TTFT pass**). `F4b` edged `0.10` (`63%` vs `62%`) but regressed to `32.0%` @ `0.25`. See [track-f/results.md](results/track-f/results.md).

---

## Track G — Production-Scale Staged Ramp & 8× / 12× L4 Sizing *(Done)*

Tracks A–F evaluated `2–8` L4 GPUs using fixed `n=100` sweeps up to `0.25 RPS` (`0.50 RPS` once on `C2`). Track G validates **full duration-based production workloads** (`simulation.duration_seconds: 600` and `1800`, dropping the `+benchmark.num-prompts=100` cap) at an **`8× L4` iso-GPU budget** on the frozen **`vllm/vllm-openai:v0.36.0`** engine and **`llm-d` v0.9.0** router. *(Originally planned for `16× L4`, adjusted to `8× L4` on `2026-12-30` due to regional GCE L4 stockout.)*

### Workload & L4 Traffic-Share Assumptions

- **L4-only focus (no length offloading to RTX)**: Production routes **`40%`** of total traffic (`0.552 RPS`) to RTX and **`60%`** to L4, giving a full L4 production target of **`0.331 RPS`** (`~11,615 total tok/s` = `~11,371 in` + `~244 out`). At `8× L4` (half of a `16× L4` pool), the proportional target is **`0.165 RPS`** (`~5,808 tok/s`). Track G keeps the **exact unfiltered `data/data.csv` prompt-length distribution** (`max_model_len=262,144`, `burstiness: 0.6`, `simulation.prefix_cache.num_prefixes: 3`) — do **not** filter out long prompts or assume long-to-RTX routing, and make zero changes to `workload.py`.
- **Steady-state prefix-cache validation**: Removing the `n=100` cap generates `60–199` prompts per 10-minute stage (`297–596` prompts in a 30-minute soak), exercising GPU KV caches (`291.5k–5.14M`/pod) and `32 GiB` CPU KV offload under realistic request density.

### Per-Candidate Staged RPS Ramp (`simulation.duration_seconds: 600`)

Run each 8-L4 candidate in ascending stages using `production.yaml` (omitting `+benchmark.num-prompts=100`, keeping `seed=42`, isolated warmup `warmup.num_requests=3`, and cold-cycling pods `0 → N` to `kv_offload_cpu_cache_resident_perc == 0.0` between stages):

| Stage | `benchmark.request-rate` | Role | Prompts (`600 s`) | Arrival Token Load |
| :---: | ---: | --- | ---: | ---: |
| **S1** | **`0.10`** | Direct bridge to 8-L4 Tracks C/E/F | `60` | `~3.5k tok/s` |
| **S2** | **`0.165`** | **8-L4 proportional prod target (`50%` of `0.331 RPS`)** | **`99`** | **`~5.8k tok/s`** |
| **S3** | **`0.25`** | High-load bridge to Tracks C/E/F (`75%` of `0.331 RPS`) | `150` | `~8.8k tok/s` |
| **S4** *(opt.)* | **`0.331`** | Full L4 prod share stress (`100%` of `0.331 RPS`) | `199` | `~11.6k tok/s` |

- **Early-stop guardrail**: Stop ramping a candidate upward if it hits ingress timeouts (`> 0` failed requests), runaway queueing (`duration >> 600 s` or mean TTFT `> 30 s`), or loses `SHORT ≤ 32k` goodput (`< 75%`).
- **Metrics required per stage**: Report strict joint goodput (`TTFT <= 5,000 ms`, `TPOT <= 33.33 ms`), **`SHORT ≤ 32k` vs. `LONG > 32k` per-tier breakdown**, TTFT/TPOT/ITL/E2EL percentiles, delivered tok/s, GPU + CPU prefix-cache hit rates, and per-pod routing skew.

### 8-L4 Iso-GPU Candidates & Final Soak (`G1`–`G4`)

| ID | Status | Topology (`8 L4s` Fixed) | Router / EPP (`llm-d` v0.9.0) | `hardware` Tag | Hypothesis & Key Question |
| :---: | :---: | --- | --- | :---: | --- |
| **G2** | **Done** | **`2× [2× L4 B4]`** short (`0-32768`, `4 L4`) + **`1× [4× L4 PP=2, TP=2 + B4 + A1a]`** long (`32769-1048576`, `4 L4`) | **`F3b` soft tiering** (`enableFiltering: false`, `ctx:5, prefix:3, q:2, kv:2, lru:2`) | `2r2xL4-1r4xL4-ctx` | **Completed**: `71.7% / 68.7% / 63.3% / 55.8%` @ `0.10 / 0.165 / 0.25 / 0.331 RPS` (`10,242 tok/s`, `21.87%` GPU + `74k` CPU hits at `S4`, `1` fail). |
| **G3** | **Done** | **`2× [4× L4 PP=2, TP=2 + B4 + A1a]`** (`2× g2-standard-48`) | Uniform **`F4a`** (`prefix:3, q:2, kv:2, lru:2`) | `2r-4xL4` | **Completed**: `63.3% / 59.6% / 45.3% / 16.1%` @ `0.10 / 0.165 / 0.25 / 0.331 RPS` (`10,546 tok/s`, `22.45%` GPU hits @ `S4`; `0` fail). |
| **G3b** | **Done** | **`1× [4× L4 PP=2, TP=2 + B4 + A1a]`** short (`0-32768`) + **`1× [4× L4 PP=2, TP=2 + B4 + A1a]`** long (`32769-1048576`) | **`F3b` soft/hard** (`32k` & `16k` ablations) | `2r-4xL4-ctx` | **Completed**: Soft `32k` `71.7% / 66.7% / 63.3% / 46.7%`; hard `32k` `64.0% / 44.7%` (`S3/S4`); soft `16k` `60.7%` (`S3`). |
| **G1** | **Skipped** | **`1× [8× L4 PP=4, TP=2 + B4 + A1a]`** (`1× g2-standard-96`) | Single-pod baseline | `8xL4` | `g2-standard-96` unavailable across 12/12 scheduled regional probes. |
| **G4** | **Done** | **`G2` winner** (`8 L4s` soak + **`G2-12L4`** expansion) | **`F3b` soft** (`enableFiltering: false`) | `2r2xL4-1r4xL4-ctx` / `2S2xL4-2L4xL4-ctx` | **Completed**: `G4` 30-min soak (`0.25 RPS`, `n=450`): **`59.1%`** (`84.4%` S / `0.7%` L, `8,270 tok/s`). **`G2-12L4`**: **`70.7%`** @ `0.25` / **`65.8%`** @ `0.331 RPS` (**`11,038 tok/s`**). |

### Cross-Track Champion Comparison (Same `8× L4` Budget & Track G Workload)

To quantify end-to-end progression under the exact same `8× L4` budget and Track G duration-based workload (`simulation.duration_seconds: 600`, unfiltered `data/data.csv`, `seed=42`, `warmup=3`, cold pods between stages), all references completed:

| Reference | Engine | Topology (`8 L4s`) | Router | `hardware` Tag | Status |
| :---: | :---: | --- | --- | :---: | :---: |
| **G-Base** *(Baseline)* | `vllm 0.21.0` | `4× [2× L4 TP=2, EP=true, batched=4096]` | Envoy RR | `4r-2xL4` | **Done** (`58.3% / 51.5% / 36.7% / 20.6%`) |
| **G-A** *(Track A champ)* | `vllm 0.21.0` | `4× [2× L4 A4 pure TP=2 + A10b]` | Envoy RR | `4r-2xL4` | **Done** (`58.3% / 52.5% / 35.3% / 22.1%`) |
| **G-B** *(Track B champ)* | `vllm 0.36.0` | `4× [2× L4 B4]` | Envoy RR | `4r-2xL4` | **Done** (`60.0% / 50.5% / 46.7% / 33.2%`) |
| **G-B-F4a** | `vllm 0.36.0` | `4× [2× L4 B4]` | `llm-d` `F4a` | `4r-2xL4` | **Done** (`58.3% / 59.6% / 57.3% / 38.7%`) |
| **G-F3-3S1L** | `vllm 0.36.0` | `3S + 1L [2× L4 B4]` | `llm-d` `F3b` soft | `3S1L-2xL4-ctx` | **Done** (`63.3% / 63.6% / 60.7% / 40.7%`) |
| **G-C** *(Track C champ)* | `vllm 0.36.0` | `2× [4× L4 PP=2, TP=2 + B4 + A1a + A10a]` | Envoy RR | `2r-4xL4` | **Done** (`60.0% / 57.6% / 52.0% / 22.6%`) |
| **G-F / G2** *(Track F champ)* | `vllm 0.36.0` | `2× [2× L4 B4]` + `1× [4× L4 PP=2, TP=2 + B4 + A1a]` | `llm-d` `F3b` soft tiering | `2r2xL4-1r4xL4-ctx` | **Done** (`71.7% / 68.7% / 63.3% / 55.8%`) |

- **Operational guardrails**: Verify regional GCE L4 capacity/quota before provisioning GPU node pools. **GCE out-of-resources fallback**: Adjusted from `16× L4` to `8× L4` on `2026-12-30` (and fallback to `14×`/`12×` remains documented if capacity expands). Run **at most 1** Track G benchmark container at a time on a 15 GiB / 0-swap client host and monitor RAM during prompt generation. Uninstall all temporary Helm releases immediately after each candidate's final stage. See [results/track-g/results.md](results/track-g/results.md).

---

## Updated Execution Sequence

1. ~~Add flexible vLLM config support to the serving Helm chart and fix warmup prefix-cache contamination.~~ *(Done.)*
2. ~~Validate **A4** (`enable-expert-parallel` off vs. on) on `2× L4`.~~ *(Done: adopt pure `TP=2`.)*
3. ~~Validate **A1** (`long-prefill-token-threshold: 2112` and `no-scheduler-reserve-full-isl: true`) on `2× L4` pure `TP=2`.~~ *(Done: reject standalone on `2× L4`.)*
4. ~~Validate **A2** (`max-num-batched-tokens: 1280` and `8192` vs. `4096`) on `2× L4` pure `TP=2`.~~ *(Done: keep `4096` on `2× L4`; revisit `8192` on `4× L4`.)*
5. ~~Complete remaining Track A levers (**A3**, **A5**, **A6**, **A8**, **A9**, **A10**) and combined champion (**A4-A6-A10b**) on `2× L4` (`v0.21.0`).~~ *(Done: **A4 pure `TP=2`** — optionally + `A10b` `enable_qk_norm_rope_fusion` — remains the `v0.21.0` `2× L4` champion at `47.0%` @ `0.05 RPS` / `56.0%` @ `0.025 RPS`; `A6` rejected for zero goodput gain vs. maintenance cost, `A3` offload blocked by `scheduler.py:267`, `A9` `all` unsupported on `Qwen3_5Moe`, and `A5`/`A8`/`A10a` exceed `2× L4`'s `50 MiB` VRAM margin at `262k`.)*
6. ~~**Track B (`B1`–`B4`, vLLM upgrade to `v0.36.0` on `2× L4`)**~~ *(Done: upgraded client image to `vllm-benchmark:0.36.0` and froze official **`vllm/vllm-openai:v0.36.0`** with **B4** (`A4` + `no-enable-extensible-kv-cache: true` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0` + `FLASHINFER` + `offload32` + `prefix-match-unit: 64` + shared checkpoint + `A10b`): `55% / 47% / 6%` goodput @ `0.025 / 0.05 / 0.10 RPS`, beating `v0.21.0` A4 on TTFT/TPOT/ITL/throughput and lifting server prefix-cache hits `34–79×` to `5.53%–10.23%` with `0` crashes.)*
7. ~~**Track C (`C1`–`C3`, Iso-GPU scaling waves on frozen `v0.36.0` engine)**~~ *(Done: discovered PCIe `PHB` `PYNCCL` bottleneck crippling naive `TP=4` to `30%`, unlocked **`4× L4 PP=2, TP=2 + A1a`** (`2.28M` KV, `3.53 s` `32k`, `44%` @ `0.10 RPS`), proved `TP=8` (`EP=off`/`on`) invalid (`512/8=64 < block_k=128`), measured **`1× [8× L4 PP=4, TP=2]`** (`5.14M` KV, `11.26 s` `128k`, `76%` TTFT / `4.00 s` mean TTFT, `59%` goodput @ `0.10 RPS`), and confirmed **`2× [4× L4 PP=2, TP=2]`** wins overall 8-L4 goodput (**`68.0%` study record** @ `0.10`, `36%` @ `0.25`, `8,573 tok/s` @ `0.50`); `RTX PRO 6000` skipped for GCE stockout.)*
8. ~~**Track D (`D1`–`D3`, vLLM-native Data Parallelism on frozen `v0.36.0`)**~~ *(Done — Reject on PCIe L4s: proved `v0.36.0` forces lockstep `DPEngineCoreProc` waves + `AllGather+ReduceScatter` across `DP × TP` even with `EP=off`, causing `852–1,528 ms` P99 ITL decode stalls and capping `0.10 RPS` goodput at `20%` (`D1a`), `22%` (`D1b`), `36%` (`D2a`), `26%` (`D2a-EP`), and `22%` (`D2b-EP`) — `-22` to `-46 pp` below Track C independent Kubernetes replicas (`2× 2× L4` `47%` and `2× 4× L4 PP2+A1a` `68%`). Confirmed `v0.36.0` `DPLBAsyncMPClient` lacks cross-rank prefix-cache routing.)*
9. ~~**Track E (`E1`–`E4`, Disaggregated prefill & decode)**~~ *(Done — Closed as **non-viable on PCIe L4s** without RDMA/NVLink: decode isolation excelled (`E2c` **`32.50 ms`** P99 ITL, **`7,968 tok/s`** @ `0.25 RPS`), but `NixlConnector` / UCX overhead capped even single-pod `cuda_ipc` at `283.0 MB/s` concurrent (`23×` slower than `OffloadingConnector`'s `6.49 GB/s`) and `NixlPushConnector` at `202.4 MB/s` (`89–99%` `post_time`), leaving Track E at **`62.0%`** vs. `C2` **`68.0%`** @ `0.10 RPS` and **`8–17%`** vs. **`36.0%`** @ `0.25 RPS`. See [track-e/results.md](results/track-e/results.md).)*
10. ~~**Track F (`F1`–`F4`, Context-length tiering & prefix-aware routing)**~~ *(Done — Adopt **`F3b`**: `2× [2× L4 B4]` short + `1× [4× L4 PP2+A1a]` long with `enableFiltering: false`, `context-length-aware: 5, prefix:3, queue:2, kv:2, lru:2` → **`70.0%` @ `0.10 RPS` & `62.0%` @ `0.25 RPS`, `+26.0 pp` vs. `C2`**. See [track-f/results.md](results/track-f/results.md).)*
11. **Track G (`G1`–`G4`, `16× L4` staged production ramp & 30-minute soak)** *(Next)*: Benchmark `G1` (`2× 8L4`), `G2` (`2× 2L4 + 3× 4L4` soft tiering), and `G3` (`4× 4L4`) using full 10-minute production windows (`simulation.duration_seconds: 600`, unfiltered distribution, ramping `0.25 → 0.331 [60% L4 prod] → 0.45 → 0.552 RPS [failover]`), followed by a 30-minute soak (`G4`, `596` prompts at `0.331 RPS`) on the winner.
12. **Production promotion**: Mirror `vllm/vllm-openai:v0.36.0` to a private container registry (if required), configure `enableFiltering: false` in `ctx-inferencepool.yaml` (if `G2`/`F3b` wins), verify vision/tool/reasoning parity, and promote the winning Track G configuration (re-testing higher-FLOP GPUs once available to clear the uncached `>32k` prefill wall).
13. **Mandatory per-release cleanup & sync**: Uninstall *each* temporary Helm release immediately after its own final benchmark (`helm uninstall --wait`), verify zero leftover resources, and record all MLflow run IDs and verdicts in [results/README.md](results/README.md), [results/track-\<x\>/results.md](results/README.md), and [README.md](README.md).
