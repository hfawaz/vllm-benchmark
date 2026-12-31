# Track A Results — vLLM `0.21.0` Software Tuning on `2× L4`

Back to [Results Index](../README.md) · [Study Hub](../../README.md) · [Roadmap](../../roadmap.md) · [Methodology & MLflow](../../methodology-and-mlflow.md)

- **Scope**: Single-node `2× L4` (`g2-standard-24`) software levers `A1`–`A10` (plus Baseline and combined `A4-A6` / `A4-A6-A10b`) on vLLM `0.21.0`.
- **Track Artifacts**: The 6 offline-tuned `NVIDIA_L4` Triton FP8/MoE JSON configs from **A6** are archived in MLflow under artifact path `l4_triton_configs/` on runs `308fd3fa` and `778c4364` (not tracked in Git).
- **Track A Conclusion**: **Pure `TP=2` (`A4`)** remains the adopted `2× L4` champion (`56.0%` @ `0.025 RPS`, `47.0%` @ `0.05 RPS`, `6.0%` @ `0.10 RPS`), with optional 1-line **A10b** (`enable_qk_norm_rope_fusion: true`) for free `-4.4–15.1%` solo TTFT at zero VRAM cost. **A6** cut decode TPOT `-9–10%` (`94.3 tok/s`) and lowered mean TPOT by `~2 ms`, but produced no goodput gain (`43.0%` / `45.0%` vs `47.0%`) and is rejected as not worth custom JSON / Triton cache maintenance. Further progress requires testing latest vLLM (**Track B**) and scaling GPU count with fair iso-GPU comparisons (**Track C**).

---

## Baseline — Dev `2× L4` (`xp=baseline`, `hardware=2xL4`)

- **Date**: `2026-12-24` (initial diagnosis) & `2026-12-25` (calibrated fixed-`100`, `num_prefixes=3` sweep)
- **Deployment**: `qwen3-6-35b-a3b-fp8` (`TP=2`, `EP=true`, `max-num-batched-tokens=4096`, `gpu-memory-utilization=0.98`, `260` blocks / `267,284` KV tokens; single `2× L4` pod, `1/1`, `0` restarts across all calibrated runs)
- **Calibrated Stage 2 Runs (`num_prefixes=3`, `n=100`, isolated warmup, prefix cache reset between runs)**:
  - `48934d83` (`baseline-prod-n100-0.025rps`, `0.025 RPS`, `n=100`): **`52.0%`** goodput (`62%` TTFT pass, `83%` TPOT pass), `23.41%` client-side shared tokens → only **`0.3%`** server prefix-cache hit rate.
  - `44b078c0` (`baseline-prod-n100-0.05rps`, `0.05 RPS`, `n=100`): **`41.0%`** goodput (`56%` TTFT pass, `63%` TPOT pass), `12.78%` client-side shared tokens → **`0.1%`** server prefix-cache hit rate.
  - `6dbab2a4` (`baseline-prod-n100-0.1rps`, `0.10 RPS`, `n=100`): **`5.0%`** goodput (`93/100` completed, `7` hit the `600 s` ingress timeout; `8%` TTFT pass, `16%` TPOT pass), saturated (`1,243.4 s` duration, peak concurrency `29`), **`0.0%`** server prefix-cache hit rate despite `20.59%` client-side shared tokens.
- **Historical Pre-Calibration Runs (`num_prefixes=10`, 10-min window)**:
  - `4fd7a240` (`production-10min`, `0.0833 RPS`, `n=50`): `12.0%` goodput (`6/50`), saturated (`707.2 s` duration, peak concurrency `16`), KV cache `98.5%–99.6%`, `0.0%` prefix-cache hit rate.
  - `baa9c8cc` (`production-10min-lower-reqRate`, `0.03 RPS`, `n=18`): `50.0%` raw (`44.4%` excl. Req #0 warmup cache hit), `94.4%` TPOT pass, `55.6%` TTFT pass.
- **Full forensic breakdown**: [baseline-diagnosis.md](../../baseline-diagnosis.md).

---

## A4 — Pure `TP=2` vs. Expert Parallel (`2× L4`)

- **Date**: `2026-12-24` (Stage 1 + initial Stage 2) & `2026-12-25` (calibrated fixed-`100`, `num_prefixes=3` Stage 2 sweep)
- **Tags**: `study=qwen3-6-goodput`, `xp=A4`, `hardware=2xL4`, `stage=micro` (16 valid + 1 invalid) & `stage=prod` (3 calibrated + 2 historical)
- **Temporary Release / Pod (2026-12-25 calibrated sweep)**: `qwen3-6-a4-tp2` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `260` blocks / `267,284` KV tokens, `enable-expert-parallel: null`), verified completely removed via `helm uninstall --wait`.
- **Config Delta**: `enable-expert-parallel: null` (pure `TP=2`) vs. control `qwen3-6-35b-a3b-fp8` (`enable-expert-parallel: true`). Both reported identical KV capacity (`260` blocks / `267,284` tokens) and near-zero server prefix-cache hit rate (`0.0%–0.2%`).
- **Calibrated Stage 2 Runs (`num_prefixes=3`, `n=100`, prefix cache reset between runs)**:
  - `e9066515` (`A4-tp2-prod-n100-0.025rps`, `0.025 RPS`): **`56.0%`** goodput (**+4.0 pp** vs. Baseline `52.0%`), `64%` TTFT pass, `89%` TPOT pass (+6 pp), median TTFT `-28.6%` (`1.77` vs. `2.48 s`), P95 TPOT `-44.9%` (`117.1` vs. `212.5 ms`), P99 ITL `-70.4%` (`151.9` vs. `513.0 ms`).
  - `075ce5e6` (`A4-tp2-prod-n100-0.05rps`, `0.05 RPS`): **`47.0%`** goodput (**+6.0 pp** vs. Baseline `41.0%`), `58%` TTFT pass, `73%` TPOT pass (+10 pp), median TTFT `-23.7%` (`2.99` vs. `3.92 s`), mean TPOT `-28.4%` (`51.2` vs. `71.5 ms`), P95 TPOT **`-52.0%`** (`226.8` vs. `472.4 ms`).
  - `d7bcc0ff` (`A4-tp2-prod-n100-0.1rps`, `0.10 RPS`): **`6.0%`** goodput (`96/100` completed, `4` timed out vs. `7` on Baseline), median TTFT **`-43.3%`** (`107.6` vs. `189.7 s`), total throughput **`+10.7%`** (`3,033` vs. `2,740 tok/s`).
- **Verdict**: **Adopt pure `TP=2` (`enable-expert-parallel: null`) on `2× L4`**. Disabling EP over PCIe `PHB` delivers **+4–6 percentage points higher production goodput** at `0.025–0.05 RPS`, **-18–52% lower mean/P95 TPOT**, **-24–43% lower median TTFT**, and **+10.7% higher saturated throughput** at `0.10 RPS` with zero downside.

### A4 Stage 1 Micro-Sweep (`EP=true` Control vs. `EP=false` Pure `TP=2`)

| Cell | `EP=true` Run | `EP=true` TTFT Med / Mean | `EP=true` TPOT Med | `EP=true` Total tok/s | `EP=false` Run | `EP=false` TTFT Med / Mean | `EP=false` TPOT Med | `EP=false` Total tok/s | TPOT Delta (`EP=false`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1k-c1` | `8d4f1a80` | `231` / `232 ms` | `12.33 ms` | `648` | `cbf69eb5` *(warm)* | `221` / `229 ms` | **`11.80 ms`** | **`675`** | **-4.3%** |
| `1k-c4` | `61c001a6` | `716` / `605 ms` | `19.96 ms` | `1,444` | `8eceabe7` | `696` / `659 ms` | **`18.51 ms`** | **`1,481`** | **-7.3%** |
| `8k-c1` | `2ac92660` | `1.49` / `1.49 s` | `12.60 ms` | `2,694` | `551f7af4` | `1.45` / `1.55 s` | **`12.05 ms`** | **`2,708`** | **-4.4%** |
| `8k-c4`† | `2ca3f3c4` | `1.59` / `2.01 s` | `26.04 ms` | `5,814` | `b529af6b` | `2.05` / `1.95 s` | `26.92 ms` (`mean 27.79` vs `29.16`) | **`6,060`** | **-4.7%** *(mean)* |
| `32k-c1` | `96313b32` | `5.61` / `5.61 s` | `13.38 ms` | `4,500` | `173a2e0d` | **`5.45`** / `5.68 s` | **`12.86 ms`** | `4,501` | **-3.9%** |
| `32k-c4`† | `e689db88` | `3.83` / `6.32 s` | `70.39 ms` | `8,244` | `a7c61973` | **`3.69`** / **`6.09 s`** | **`68.20 ms`** | **`8,525`** | **-3.1%** |
| `128k-c1` | `7bb2e583` | `34.27` / `34.27 s` | `16.63 ms` | `3,606` | `bb898d05` | **`33.80`** / **`33.80 s`** | **`16.04 ms`** | **`3,662`** | **-3.5%** |
| `128k-c4`‡ | `6bd10763` | `56.06` / `56.77 s`‡ | `254.9 ms`‡ | `4,649`‡ | `7a278ade` | `88.37` / `88.35 s` | `284.1 ms` | `3,629` | *Not directly comparable‡* |

#### A4 Caveats & Methodology Learnings

- **Cold-start invalidation**: Initial `1k-c1` run `1c4730c4` ran with `num-warmups=0` on a freshly deployed pod and hit a `3,006 ms` Req #0 cold-start spike; marked `run_type=invalid` in MLflow and superseded by warmed rerun `cbf69eb5`.
- **†/‡ Cross-run `seed=42` prefix-cache reuse**: Both `c1` and `c4` invocations used `benchmark.seed=42`, causing initial `c4` requests to hit prefixes cached by the preceding `c1` run. Future Stage 1 runs use unique seeds per cell (see [methodology-and-mlflow.md](../../methodology-and-mlflow.md)).

---

## A1 — Short-Request Interleaving & Lazy KV Reservation (`2× L4`)

- **Date**: `2026-12-25`
- **Tags**: `study=qwen3-6-goodput`, `xp=A1`, `hardware=2xL4`, `stage=micro` (2 valid) & `stage=prod` (2 valid)
- **Temporary Release / Pods**: `qwen3-6-a1-tp2` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `260` blocks / `267,284` KV tokens; separate clean pod per variant `A1a` and `A1b`)
  - Verified completely removed via `helm uninstall --wait` and post-uninstall resource audit.
- **vLLM `0.21.0` V1 Scheduler Findings**:
  - `max-num-partial-prefills` and `max-long-partial-prefills` are **unsupported in vLLM `0.21.0` V1** (`vllm/engine/arg_utils.py:2193` raises an unsupported-feature error at startup).
  - Under `max-num-batched-tokens=4096` with Mamba `align` (`block_size=1056`), setting **`long-prefill-token-threshold: 2112`** (`2 × 1,056`) leaves `1,984` tokens/step so waiting prompts interleave immediately.
- **Config Deltas (on top of A4 `enable-expert-parallel: null`)**:
  - **A1a**: `long-prefill-token-threshold: 2112` (`scheduler_reserve_full_isl: true` kept)
  - **A1b**: `scheduler-reserve-full-isl: null`, `no-scheduler-reserve-full-isl: true`
- **Stage 1 Micro-Sweep (A1a, distinct seeds)**:
  - `82180795` (`32k-c1`, `seed=105`): `5.50 s` med TTFT (`12.92 ms` TPOT, `4,282 tok/s`).
  - `aea22a37` (`32k-c4`, `seed=106`): `12.22 s` med TTFT, `89.25 ms` med TPOT, `533.3 ms` P99 ITL, `5,550 tok/s`.
- **Calibrated Stage 2 Runs (`num_prefixes=3`, `n=100`, `0.05 RPS`, prefix cache reset before run)**:
  - **A1a** `328f7d6a`: **`44.0%`** goodput (**-3.0 pp** vs. A4 `47.0%`), **`64%`** TTFT pass (**+6 pp**), **`65%`** TPOT pass (**-8 pp**), median TTFT **`1.79 s`** (**-40.1%**), `2` preemptions. Rescued short prompts absorbed `600–1,170 ms` chunk stalls while decoding.
  - **A1b** `09c13c63`: **`45.0%`** goodput (**-2.0 pp**), `56%` TTFT pass, `60%` TPOT pass, mean/P95 TTFT `26.57 s` / `139.65 s` (`+65%` / `+121%`), **`16` preemptions**.
- **Verdict**: **Reject standalone on `2× L4`**. Revisit `long-prefill-token-threshold` on **`4× L4` (`C1`)** and check V1 partial-prefill support in **Track B** (latest vLLM).

---

## A2 — Chunked Prefill Budget (`max-num-batched-tokens`) (`2× L4`)

- **Date**: `2026-12-25`
- **Tags**: `study=qwen3-6-goodput`, `xp=A2`, `hardware=2xL4`, `stage=micro` (4 valid) & `stage=prod` (2 valid)
- **Temporary Release / Pods**: `qwen3-6-a2-tp2` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `259` blocks / `266,256` KV tokens); verified completely removed via `helm uninstall --wait`.
- **Stage 1 Micro-Sweep (`32k-c1` `seed=105`, `32k-c4` `seed=106`)**:
  - **A2a (`1280`)**: `bb0ae993` (`32k-c1`: `6.24 s` med TTFT `+14.5%` slower) & `03c6e050` (`32k-c4`: `4,785 tok/s`, `142.8 ms` med TPOT).
  - **A2b (`8192`)**: `945c1fff` (`32k-c1`: **`5.26 s`** `-3.5%` faster) & `bcde44f7` (`32k-c4`: **`5,741 tok/s`**, **`69.8 ms`** med TPOT).
- **Calibrated Stage 2 Runs (`num_prefixes=3`, `n=100`, `0.05 RPS`, prefix cache reset before run)**:
  - **A2a (`1280`)** `cf5731dd`: **`37.0%`** goodput (**`-10.0 pp`** vs. A4 `47.0%`), `48%` TTFT, `62%` TPOT, `1` preemption.
  - **A2b (`8192`)** `901f9f1f`: **`47.0%`** goodput (tied), `57%` TTFT, **`75%`** TPOT (`+2 pp`), **`36.89 ms`** P99 ITL (`-93.9%`), `0` preemptions, trading higher tail TPOT/median TTFT.
- **Verdict**: **Keep `max-num-batched-tokens: 4096` on `2× L4`**; re-evaluate **`8192`** on **`4× L4` (`C1`)**.

---

## A3 — CUDA-Graph VRAM Reclamation & Native CPU KV Offload (`2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=A3`, `hardware=2xL4`, `stage=prod`
- **Temporary Releases / Pods**:
  - `qwen3-6-a3-offload` (`2× L4` `g2-standard-24`, `263` blocks / `270,368` tokens, `max-cudagraph-capture-size: 16`, `kv-offloading-backend: native`, `kv-offloading-size: 32`) — crashed mid-run; verified removed via `helm uninstall --wait`.
  - `qwen3-6-a3-cg8` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, **`266` blocks / `273,452` tokens** (`+6` blocks), `max-cudagraph-capture-size: 8`, `max-num-seqs: 8`) — verified removed via `helm uninstall --wait`.
- **Key Findings**:
  - **Hard vLLM `0.21.0` blocker on CPU KV offload (`5ca488dd`, invalid)**: `OffloadingConnector` initialized (`263` GPU blocks + `32 GiB` CPU pool) and actively transferred `7+ GB` GPU→CPU at `~4.2 GB/s`, then **crashed `EngineCore` immediately on the very first external prefix-cache hit** with `AssertionError: External KV connector is not verified yet` at `vllm/v1/core/sched/scheduler.py:267` (`_mamba_block_aligned_split`). Explains prior paused run `33b91583` restart too.
  - **VRAM reclamation without offload (`862051b6`, `0.05 RPS`, `n=100`)**: Trimming `max-cudagraph-capture-size: 8` and `max-num-seqs: 8` cut CUDA graph memory `0.20 → 0.13 GiB` and reclaimed `+6` KV blocks (`260 → 266`), but **regressed goodput `-5.0 pp` to `42.0%`** (`56%` TTFT, `66%` TPOT; `3.97 s` med TTFT, `462.2 ms` P95 TPOT).
- **Verdict**: **Reject on vLLM `0.21.0` (`2× L4`)**. **Follow-up**: Re-test native CPU KV offload in **Track B (`B2`)** on the latest vLLM release to see if `_mamba_block_aligned_split` now supports external KV connectors.

---

## A5 — MoE & Attention Backends on SM 8.9 (`marlin`, `FLASHINFER`) (`2× L4`)

- **Date**: `2026-12-26`
- **Temporary Releases**: `qwen3-6-a5a-marlin` (`moe-backend: marlin`) and `qwen3-6-a5b-flashinfer` (`attention-backend: FLASHINFER`), both on `A4` pure `TP=2` (`2× L4`); verified completely removed via `helm uninstall --wait`.
- **Startup VRAM Findings (`max-model-len: 262144` requires `2.57 GiB` KV cache; baseline `2× L4` has `2.62 GiB`, i.e., `~50 MiB` margin)**:
  - **A5a (`moe-backend: marlin`)**: Failed startup KV check (`Available KV cache memory: 2.36 GiB < 2.57 GiB`, est. max len `240,768`). Weight repacking raised model memory `17.21 → 17.45 GiB` (`+0.24 GiB/GPU`) and fell back to weight-only dequantization (`BF16×FP8`) on SM 8.9.
  - **A5b (`attention-backend: FLASHINFER`)**: Failed startup KV check (`Available KV cache memory: 2.20 GiB < 2.57 GiB`, est. max len `223,872`) due to `0.61 GiB` CUDA graph/workspace memory (`+0.41 GiB/GPU`).
- **Verdict**: **Reject on `2× L4` at `262k`** (Triton FP8 MoE + FA2 win, triggering **A6**). **Follow-up**: Re-test `FLASHINFER` in **Track B (`B3`)** if latest vLLM lowers workspace VRAM, and on **`4× L4` (`C1`)**.

---

## A8 — PCIe `PHB` Communication (`PP=2` & `disable-custom-all-reduce`) (`2× L4`)

- **Date**: `2026-12-26`
- **Temporary Releases**: `qwen3-6-a8a-pp2` (`PP=2, TP=1`), `qwen3-6-a8b-nccl` (`disable-custom-all-reduce: true`), and `qwen3-6-a8b-cg8` (`disable-custom-all-reduce: true, cg=8, max-num-seqs=8`), all on `2× L4`; verified completely removed via `helm uninstall --wait`.
- **Startup VRAM Findings (`2.57 GiB` KV minimum for `262,144`)**:
  - **A8a (`PP=2, TP=1`)**: `PP0` loaded **`17.60 GiB`** (`+0.39 GiB` over `TP=2`), leaving **`1.92 GiB`** KV cache (est. max len `194,304`).
  - **A8b (`disable-custom-all-reduce: true` on `TP=2`)**: Pure NCCL CUDA graphs consumed **`0.32 GiB`** (vs. `0.20 GiB`), leaving **`2.45 GiB`** at `cg=32` (est. `250,272`), and **`2.56 GiB`** even at `cg=8, max-num-seqs=8` (est. `261,888` — `0.01 GiB` short).
- **Verdict**: **Reject on `2× L4` at `262k`** (VRAM-infeasible). **Follow-up**: Re-test on **`4× L4` (`C1`)** (and in **Track B (`B3`)** if latest vLLM trims CUDA-graph overhead).

---

## A9 — Hybrid Mamba Prefix-Cache Granularity (`mamba-cache-mode: all`) (`2× L4`)

- **Date**: `2026-12-26`
- **Temporary Release**: `qwen3-6-a9-mamba-all` (`mamba-cache-mode: all` on `A4` pure `TP=2`, `2× L4`); verified removed via `helm uninstall --wait`.
- **Verification Finding (`--inspect` & startup logs)**:
  - vLLM `0.21.0` logged: `WARNING [config.py:378] Hybrid or mamba-based model detected without support for prefix caching with Mamba cache 'all' mode: falling back to 'align' mode.`
  - `--inspect` confirmed `mamba_cache_mode: "align"`, `1,056`-token block floor, and `num_gpu_blocks: 260`.
- **Verdict**: **Unsupported in vLLM `0.21.0`** for `Qwen3_5MoeForConditionalGeneration`. **Follow-up**: Re-test in **Track B (`B2`)** on latest vLLM.

---

## A10 — Interactivity Preset & Graph Fusion Passes (`2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=A10`, `hardware=2xL4`, `stage=micro` (3 valid) & `stage=prod` (1 valid)
- **Temporary Releases / Pods**:
  - **A10a**: `qwen3-6-a10a-interact` (`performance-mode: interactivity` on `A4`) — failed startup VRAM check (`0.75 GiB` dense `1..32` CUDA graphs → `2.06 < 2.57 GiB` KV, est. `209,088`); verified removed via `helm uninstall --wait`.
  - **A10b**: `qwen3-6-a10b-fusions` (`enable_qk_norm_rope_fusion: true`, `fuse_allreduce_rms: true`, `fuse_rope_kvcache: true` on `A4`; `1/1`, `0` restarts, `260` blocks); verified removed via `helm uninstall --wait`.
- **A10b Results** (`fuse_rope_kvcache` is ROCm-only and `fuse_allreduce_rms` unsupported for `world_size=2`; `enable_qk_norm_rope_fusion` active at zero VRAM cost):
  - Stage 1: `767dbef2` (`1k-c1`: **`187.6 ms`** TTFT **`-15.1%`**, `11.55 ms` TPOT `-2.1%`), `eff90926` (`32k-c1`: **`5.21 s`** TTFT **`-4.4%`**, `12.66 ms` TPOT), `202d2c55` (`32k-c4`: `5,722 tok/s`, `95.7 ms` TPOT).
  - Stage 2 (`0.05 RPS`, `n=100`): `e25d5d35` achieved **`47.0%` goodput** (`58%` TTFT, `73%` TPOT — tied A4, `2.98 s` med TTFT, `602.2 ms` P99 ITL).
- **Verdict**: **Reject A10a on `2× L4`** (revisit on `4× L4` `C1` / Track B); **Adopt A10b (`enable_qk_norm_rope_fusion: true`)** as a free, zero-VRAM latency win.

---

## A6 (`A4-A6`) & Combined Track A (`A4-A6-A10b`) — Offline L4 Triton FP8/MoE Autotuning (`2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=A4-A6` & `xp=A4-A6-A10b`, `hardware=2xL4`, `stage=micro` (6 valid) & `stage=prod` (2 valid)
- **Tuned L4 Kernel Artifacts**: Generated all 6 `NVIDIA_L4` `fp8_w8a8` `block_shape=[128,128]` JSON configs via temporary 2-GPU tuning pod `a6-triton-tuner` (deleted after tuning) and archived them as MLflow artifacts under `l4_triton_configs/` on runs `308fd3fa` and `778c4364`. Standalone L4 kernel speedups over vLLM defaults across `M=1..4096`:
  - Fused MoE `E=256, N=256` (`K=2048, topk=8`): **`1.01–1.05×`**
  - W8A8 Block FP8 `N=6144, K=2048`: **`1.05–1.21×`** (peak `1.21×` at `M=512`)
  - W8A8 Block FP8 `N=4608, K=2048`: **`1.09–1.13×`** (small/mid `M`)
  - W8A8 Block FP8 `N=512, K=2048`: **`1.30–2.59×`** (peak `2.59×` at `M=256`, `1.30×` at `M=4096`)
  - W8A8 Block FP8 `N=2048, K=256`: **`1.09–1.29×`** (`1.29×` at `M=2048`, `1.22×` at `M=4096`)
  - W8A8 Block FP8 `N=2048, K=2048`: tuned across `M=1..4096`
- **Temporary Releases / Pods** (mounted via temporary ConfigMap `qwen3-6-a6-triton-configs`, verified all 6 configs loaded on both GPUs with zero fallback warnings, and verified all releases + ConfigMap removed):
  - **`A4-A6`**: `qwen3-6-a6-triton` (`1/1`, `0` restarts, `259` blocks / `266,256` tokens)
  - **`A4-A6-A10b`**: `qwen3-6-a4-a6-a10b` (`1/1`, `0` restarts, `260` blocks / `267,284` tokens, plus `enable_qk_norm_rope_fusion: true`)
- **Stage 1 Micro-Sweep Runs (distinct seeds)**:
  - **`A4-A6`**: `54c31bdf` (`1k-c1`: **`10.73 ms`** med TPOT **`-9.1%`**, `225.3 ms` med TTFT), `8868867d` (`32k-c1`: **`11.81 ms`** med TPOT **`-8.2%`**, `6.00 s` warm TTFT), `cbe1e7ba` (`32k-c4`: `4,880 tok/s`, `107.3 ms` TPOT).
  - **`A4-A6-A10b`**: `2c0b5fd8` (`1k-c1`: **`10.60 ms`** med TPOT **`-10.2%` / `94.3 tok/s`**, **`186.6 ms`** med TTFT **`-15.6%`**), `f2fd59fe` (`32k-c1`: **`11.68 ms`** med TPOT **`-9.2%`**, warm Reqs #1/#3 **`5.11–5.18 s`** TTFT **`-6.2%`**), `9a671be5` (`32k-c4`: `5,499 tok/s`, `94.6 ms` TPOT, `557.5 ms` P99 ITL).
- **Calibrated Stage 2 Runs (`num_prefixes=3`, `n=100`, `0.05 RPS`, prefix cache reset before run)**:
  - **`A4-A6`** `308fd3fa`: `43.0%` goodput (`56%` TTFT, `67%` TPOT; `14.34 ms` med ITL, `18.57 s` mean TTFT).
  - **`A4-A6-A10b`** `778c4364`: **`45.0%` goodput** (`57%` TTFT, `72%` TPOT) with the **best aggregate latency of all Track A runs**: **`16.06 s`** mean TTFT, **`62.63 s`** P95 TTFT, **`18.86 / 49.04 / 225.24 ms`** med/mean/P95 TPOT (`-4.2%` mean TPOT vs. A4), **`14.01 / 32.19 ms`** med/P95 ITL (`-3.4%` med ITL), **`36.00 s`** mean E2EL, and `93.9 tok/s` solo decode. Only Reqs #2–#3 flipped vs. `A10b` (`98/100` identical outcomes) due to one-time Triton JIT compilation pauses (`2–5 s`) for newly hit `M` buckets.
- **Verdict**: **Reject A6 for production on `2× L4` (keep `A4` pure `TP=2`, optionally + `A10b`)** — although L4 Triton tuning delivered `+9–10%` solo decode speed (`94 tok/s`) and `-2.1 ms` mean TPOT (`49.0` vs. `51.2 ms`), it produced **zero goodput gain** over A4 (`43.0%` / `45.0%` vs. `47.0%`, with early JIT compile pauses on new `M` buckets) and does not justify maintaining 6 custom JSONs + a baked Triton cache. The 6 JSONs remain archived in MLflow (`l4_triton_configs/`) for reference. **Proceed to Track B (vLLM upgrade to latest) before Track C scaling.**
