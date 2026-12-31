# 2× NVIDIA L4 Baseline Profile, Forensic Diagnosis & Workload Physics

Back to [Study Hub](README.md) · See also [Roadmap](roadmap.md) · [Results](results/README.md)

- **Diagnosis Date**: 2026-12-24 (initial diagnosis) · updated 2026-12-25 with calibrated `n=100`, `num_prefixes=3` sweep
- **Target Environment**: GKE GPU cluster, namespace `vllm`
- **Baseline Deployment**: `qwen3-6-35b-a3b-fp8` (`2× NVIDIA L4`, `vllm 0.21.0`)
- **Calibrated Baseline MLflow Runs (`n=100`, `num_prefixes=3`)**: `48934d83` (`0.025 RPS`), `44b078c0` (`0.05 RPS`), and `6dbab2a4` (`0.10 RPS`) — superseding initial `num_prefixes=10` 10-min runs `4fd7a240` (`0.0833 RPS`, `n=50`) and `baa9c8cc` (`0.03 RPS`, `n=18`) in experiment `vllm-benchmark`
- **Target SLOs**: `TTFT <= 5,000 ms`, `TPOT <= 33.33 ms` (≥ 30 output tokens/s), joint goodput attainment **≥ 95%**

---

## Executive Summary

Across the calibrated fixed-`100` (`num_prefixes=3`) production sweep, the baseline 2× NVIDIA L4 deployment of `Qwen3.6-35B-A3B-FP8` achieved only **`5.0%` goodput at `0.10 RPS`** (`18%` of the historical `0.552 RPS` production mean, with `7/100` requests hitting the `600 s` ingress timeout), **`41.0%` at `0.05 RPS`** (`9.1%` of prod mean), and **`52.0%` at `0.025 RPS`** (`4.5%` of prod mean: `62%` passed TTFT, `83%` passed TPOT). Increasing client-side prefix sharing from `num_prefixes=10` to `num_prefixes=3` (`12.8%–23.4%` generated shared tokens) lifted server-side prefix-cache hit rate to only **`0.0%–0.3%`**, confirming the initial `4fd7a240` / `baa9c8cc` forensic diagnosis.

Forensic inspection of the live pod logs, model `config.json`, hardware topology, and per-request latency trace reveals **four compounding bottlenecks**:

1. **Severe KV-cache starvation (`2.62 GiB/GPU`, `1.02×` concurrency at 262k)**: Model weights occupy `17.21 GiB/GPU` on 24 GB L4s, leaving only `260` hybrid blocks (`267,284` total tokens). A single 200k-token prompt consumes ~80% of the entire cache, driving KV usage to `98.5%–99.6%` and stalling even tiny prompts behind 96–268 s queues (and triggering `600 s` ingress timeouts at `0.10 RPS`).
2. **Prefill chunk stalls destroy TPOT (`max_itl` = `1.0–1.6 s` vs. solo `ITL` = `12–16 ms`)**: Uncongested decoding easily beats the SLO at 65–82 tok/s, but each 4,096-token prefill chunk on 2× L4 takes ~700–1,350 ms and freezes all concurrent decode streams.
3. **Near-zero (`0.0%–0.3%`) effective prefix-cache hit rate**: Hybrid Mamba `align` mode forces the attention block size up to `1,056` tokens (preventing any hits on prefixes `< 1,056` tokens), and the tiny `267k`-token cache evicts warm histories before reuse — even at `0.025 RPS` with `23.4%` client-side shared tokens.
4. **Raw prefill compute ceiling on 2× L4 (72W TDP, PCIe `PHB`, untuned Triton L4 configs)**: Uncongested prefill runs at **~3,000–5,150 tok/s**. Because **35.3%** of production prompts exceed 20k tokens and **21.1%** exceed 65k tokens, uncached prompts above ~17–25k tokens cannot meet `TTFT <= 5 s` on 2× L4 even with zero queueing, and full `0.552 RPS` traffic (~19,000 input tok/s) is ~6× above a single 2× L4 pod's raw prefill capacity.

Improving goodput requires combining **vLLM software optimizations on 2× L4** (Track A), **vLLM engine upgrade evaluation** (Track B), and **iso-GPU scaling benchmarks on 4× L4 (`g2-standard-48`) and 8× L4 (`g2-standard-96`) nodes** (Track C).

---

## 1. Current 2× L4 Deployment Profile

### Hardware & Serving Configuration

| Setting | Current Dev Value | Notes / Observations |
| --- | --- | --- |
| Machine type | `g2-standard-24` | 2× NVIDIA L4 (24 GB, 72W TDP), 24 vCPU, ~85 GiB free host RAM |
| GPU interconnect | PCIe `PHB` (Host Bridge) | No NVLink; `SymmMemCommunicator` unsupported on SM 8.9 |
| Serving engine | vLLM `0.21.0` (`torch 2.11.0+cu130`, `nccl 2.28.9`) | `async_scheduling: true`, `cudagraph_capture_sizes: [1..32]` |
| Model architecture | `Qwen3_5MoeForConditionalGeneration` | 40 layers: 30 GDN linear-attention + 10 full-attention (`num_key_value_heads=2`, `head_dim=256`); 256 experts (top-8 active); block FP8 `[128,128]` |
| Vision tower | Loaded (`language_model_only: false`) | 27-layer **BF16** ViT (`modules_to_not_convert`) + 16,384-token encoder cache warmup (required for image inputs) |
| Native MTP weights | Present (`mtp_num_hidden_layers: 1`) | Currently unused (`speculative_config: null`) |
| Parallelism | `tensor_parallel_size: 2`, `enable_expert_parallel: true` | `allgather_reducescatter`, 128/256 experts per GPU |
| Context & scheduler | `max_model_len: 262144`, `max_num_seqs: 16`, `max_num_batched_tokens: 4096` | `enable_chunked_prefill: true`, `scheduler_reserve_full_isl: true` |
| Memory & cache | `gpu_memory_utilization: 0.98`, `cache_dtype: auto` (BF16) | `mamba_cache_mode: align`, `mamba_ssm_cache_dtype: float32`, `enable_prefix_caching: true` |
| Backends | MoE: `TRITON` FP8, Attention: `FLASH_ATTN` v2, GDN: `Triton/FLA` | Startup logs warn of missing L4 Triton configs (`fp8_utils.py`, `fused_moe.py`) |

### GPU Memory & Hybrid KV Cache Breakdown (Startup Logs + `nvidia-smi`)

- **Checkpoint size**: `34.89 GiB` total → **`17.21 GiB/GPU`** after loading (out of `23,034 MiB` total per L4).
- **Idle memory usage**: `21,791 MiB / 23,034 MiB` (94.6% allocated; `1.24 GiB/GPU` unused). vLLM `0.21.0` logs that CUDA graph memory profiling makes `--gpu-memory-utilization=0.98` equivalent to `0.9711` prior to `0.21.0`.
- **Available KV cache**: **`2.62 GiB/GPU`**.
- **Hybrid page alignment**: With `TP=2` (1 KV head/GPU in BF16 = `10 KiB/token` across 10 full-attention layers) and FP32 Mamba/GDN states across 30 linear-attention layers, vLLM promotes the attention block size to **`1,056` tokens** so attention page size matches Mamba page size.
- **Total cache capacity**: **`260` blocks → `267,284` tokens (`1.02×` max concurrency at 262,144 tokens)**.

### Startup Kernel Warnings on NVIDIA L4

vLLM logs missing pre-tuned Triton kernel configurations for `NVIDIA_L4` (`block_shape=[128,128]`):
- W8A8 Block FP8 linear shapes: `(N=6144, K=2048)`, `(N=4608, K=2048)`, `(N=2048, K=2048)`, `(N=512, K=2048)`, `(N=2048, K=256)`
- Fused MoE shape: `E=128, N=512, device_name=NVIDIA_L4, dtype=fp8_w8a8, block_shape=[128,128]`

---

## 2. Forensic Analysis of Baseline Production Runs

### Calibrated Fixed-100 Production Sweep (`num_prefixes=3`, `n=100`, 2026-12-25)

All three runs executed on the same single-node `2× L4` pod (`1/1`, `0` restarts) with isolated warmup (`warmup.num_requests=3`, `benchmark.num-warmups=0`) and `/reset_prefix_cache` between runs:

| Metric | `48934d83` (`0.025 RPS`, `4.5%` prod) | `44b078c0` (`0.05 RPS`, `9.1%` prod) | `6dbab2a4` (`0.10 RPS`, `18.1%` prod) | SLO / Reference |
| --- | ---: | ---: | ---: | --- |
| Completed / Failed (`n=100`) | `100` / `0` | `100` / `0` | `93` / `7`* | — |
| Benchmark duration (nominal window) | `4,030.0 s` (`4,000 s`) | `2,035.5 s` (`2,000 s`) | `1,243.4 s` (`1,000 s`) | Saturated at `0.10 RPS` |
| Peak concurrent requests | `6` | `8` | `29` | — |
| Total / Output throughput | `865.4` / `17.8 tok/s` | `1,713.4` / `35.3 tok/s` | `2,740.4` / `41.8 tok/s` | — |
| **Goodput attainment** | **`52.0%`** (`52/100`) | **`41.0%`** (`41/100`) | **`5.0%`** (`5/100`) | **Target: ≥ 95%** |
| TTFT pass (`≤ 5 s`) / TPOT pass (`≤ 33.33 ms`) | `62.0%` / `83.0%` | `56.0%` / `63.0%` | `8.0%` / `16.0%` | — |
| TTFT (Median / Mean / P95 / P99) | `2.48` / `13.40` / `61.59` / `102.42 s` | `3.92` / `19.65` / `72.22` / `172.79 s` | `189.68` / `172.17` / `268.24` / `296.34 s` | **Target: ≤ 5.0 s** |
| TPOT (Median / Mean / P95 / P99) | `16.36` / `44.68` / `212.50` / `486.30 ms` | `23.19` / `71.45` / `472.35` / `579.80 ms` | `96.16` / `196.71` / `580.61` / `646.79 ms` | **Target: ≤ 33.33 ms** |
| ITL (Median / P95 / P99) | `12.70` / `27.31` / `512.98 ms` | `16.37` / `34.91` / `710.59 ms` | `36.25` / `669.56` / `1,006.93 ms` | — |
| Client shared tokens (`target` → `generated`) | `31.30%` → `23.41%` | `19.15%` → `12.78%` | `21.50%` → `20.59%` | `num_prefixes=3` |
| Observed server prefix-cache hit rate | **`0.3%`** | **`0.1%`** | **`0.0%`** | `1,056`-tok blocks + `267k` KV |

*\*The `7` failures at `0.10 RPS` hit the `600 s` `GCPBackendPolicy` ingress timeout under deep queueing (`P99 E2EL = 549.9 s`).*

Key takeaways from the calibrated `n=100` sweep:
- **Prefix-cache confirmation**: Even with `num_prefixes=3` raising client-side shared tokens to **`23.41%`** at `0.025 RPS`, vLLM's observed server hit rate reached only **`0.3%`**, confirming that the `1,056`-token hybrid block floor and `267k`-token KV cache evictions effectively nullify prefix caching on `2× L4`.
- **Both TTFT and TPOT still fail at `0.025 RPS`**: Even at `4.5%` of production load, `38%` of requests fail TTFT (uncached prompts `>22k` tokens plus head-of-line queueing behind `138k–217k` prompts, e.g., Req #21 `2,567` tokens waited `92.6 s` behind Reqs #19–#20) and `17%` fail TPOT due to `768–1,341 ms` prefill chunk stalls (e.g., Req #17 `14.4k` in / `125` out passed TTFT in `2.65 s` but hit `415.6 ms` TPOT).
- **Hard saturation wall between `0.05` and `0.10 RPS`**: Goodput collapses from `41.0%` at `0.05 RPS` (`1,713 tok/s`) to `5.0%` at `0.10 RPS` (`2,740 tok/s`, with `7` ingress timeouts) as arrival input tokens (`~3,415 tok/s`) overtake the `2× L4` prefill ceiling.

### Initial Pre-Calibration Forensic Runs (`4fd7a240` at `0.0833 RPS` & `baa9c8cc` at `0.03 RPS`, `num_prefixes=10`)

Retained below for the per-request bottleneck trace that established the four failure modes:

| Metric | Value | SLO / Reference |
| --- | --- | --- |
| Configured rate / prompts | `0.0833 RPS` / `50` prompts (`burstiness=0.6`) | 15% of historical `0.552 RPS` |
| Completed / Failed | `50` / `0` | — |
| Benchmark duration | `707.16 s` (vs. `600 s` arrival window) | Saturated (>100% load) |
| Total / Output throughput | `2,501.67 tok/s` / `55.24 tok/s` | Peak concurrency: `16` |
| **Goodput attainment** | **`12.0%`** (`0.008 req/s`, 6 / 50) | **Target: ≥ 95%** |
| TTFT (Median / Mean / P95 / P99) | `54.0 s` / `67.0 s` / `168.4 s` / `177.8 s` | **Target: ≤ 5.0 s** |
| TPOT (Median / Mean / P95 / P99) | `65.7 ms` / `130.2 ms` / `589.3 ms` / `864.9 ms` | **Target: ≤ 33.33 ms** |
| ITL (Median / P90 / P95 / P99) | `27.4 ms` / `49.6 ms` / `51.2 ms` / `876.0 ms` | — |

### Per-Request SLO Failure Decomposition (`4fd7a240`)

| Outcome | Count | Share |
| --- | ---: | ---: |
| Passed **both** (`TTFT ≤ 5 s` and `TPOT ≤ 33.33 ms`) | `6` | `12.0%` |
| Passed TTFT only (failed TPOT) | `2` | `4.0%` |
| Passed TPOT only (failed TTFT) | `8` | `16.0%` |
| Failed **both** | `34` | `68.0%` |
| **Total passing TTFT ≤ 5 s** | **`8`** | **`16.0%`** |
| **Total passing TPOT ≤ 33.33 ms** | **`14`** | **`28.0%`** |

### Illustrative Requests Explaining the Bottlenecks (`4fd7a240`)

| Req # | Input Tokens | Output Tokens | TTFT (ms) | TPOT (ms) | Median ITL (ms) | Max ITL (ms) | What Happened |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 189 | 1,364 | 184 | 13.3 | 12.2 | 508 | Uncongested baseline: **82 tok/s** decode, passes both SLOs |
| 1 | 4,752 | 215 | 923 | **613.6** | 655.9 | 1,580 | Passed TTFT (~5,150 tok/s prefill), stalled by Req #3's prefill chunks |
| 3 | 219,253 | 1 | **72,784** | 0.0 | 0.0 | 0 | Pure prefill speed **~3,012 tok/s**; consumed ~82% of KV cache |
| 15 | 355 | 1,079 | **167,166** | 54.1 | 31.2 | 830 | Tiny prompt trapped behind KV-starved queue; prefill spikes pushed TPOT over 33.3ms |
| 16 | 164 | 2,047 | **96,396** | 83.9 | 31.7 | 1,095 | Tiny prompt waited 96 s in queue |
| 43 | 179,901 | 297 | **54,797** | 84.4 | 38.5 | 761 | Pure prefill speed **~3,283 tok/s**; pushed KV usage to `99.6%` |
| 44 | 51 | 43 | 1,601 | **992.0** | 1,004.0 | 1,351 | Passed TTFT, then suffered ~1 s stall per token during Req #43's 4,096-token chunks |

Live vLLM engine logs during the run confirmed `GPU KV cache usage` peaking at **`98.5%–99.6%`** with `Waiting: 3–4 reqs` and **`Prefix cache hit rate: 0.0%`** across the entire run.

### Low-Rate Isolation Check (`baa9c8cc`, `0.03 RPS`, Same Deployment)

A follow-up 10-minute run on the exact same 2× L4 pod at **`0.03 RPS`** (`n=18`, `5.4%` of historical `0.552 RPS`, `peak concurrency=5`, duration `617.87 s`) eliminated sustained saturation and cleanly separated TPOT from TTFT:

| Metric | `4fd7a240` (`0.0833 RPS`, `n=50`) | `baa9c8cc` (`0.03 RPS`, `n=18`) | SLO |
| --- | ---: | ---: | --- |
| **Goodput attainment** | `12.0%` (`6/50`) | **`50.0%`** (`9/18`; `44.4%` excl. warmup hit) | **≥ 95%** |
| TTFT pass (`≤ 5 s`) | `16.0%` (`8/50`) | **`55.6%`** (`10/18`) | — |
| TPOT pass (`≤ 33.33 ms`) | `28.0%` (`14/50`) | **`94.4%`** (`17/18`) | — |
| TTFT (Median / Mean / P95) | `54.0 s` / `67.0 s` / `168.4 s` | `2.75 s` / `14.10 s` / `51.57 s` | **≤ 5.0 s** |
| TPOT (Median / Mean / P95) | `65.7 ms` / `130.2 ms` / `589.3 ms` | `16.41 ms` / `21.07 ms` / `42.20 ms` | **≤ 33.33 ms** |
| ITL (Median / P95 / P99) | `27.4 ms` / `51.2 ms` / `876.0 ms` | `13.45 ms` / `21.10 ms` / `24.25 ms` | — |

Per-request failure breakdown (`9` failures out of `18`):
- **4 uncached long-prompt compute failures (zero queueing)**: Req #16 (`53.8k` in → `11.00 s` at `4,891 tok/s`), Req #9 (`85.1k` → `19.41 s` at `4,385 tok/s`), Req #14 (`87.1k` → `20.07 s` at `4,341 tok/s`), and Req #1 (`168.2k` → `49.75 s` at `3,382 tok/s`). Req #11 (`21.7k` → `4.03 s` at `5,386 tok/s`) passed, pinning the empirical uncached 5 s TTFT ceiling on 2× L4 to **~22–25k tokens**.
- **4 head-of-line blocking failures (`Reqs #2–#5`)**: While Req #1 (`168.2k` tokens, ~63% of KV cache) prefilled, short/medium prompts piled behind it — Req #3 (`2,464` tokens) waited **`51.57 s`** and Reqs #4–#5 (`6.1–7.1k` tokens) waited **`20.3–20.5 s`**.
- **1 TPOT interference failure (`Req #15`)**: `73` in / `224` out passed TTFT (`1.47 s`) but hit `100.1 ms` TPOT (`max_itl = 892.3 ms`) while decoding across Req #14's 4,096-token chunks.
- **Prefix-cache proof & warmup contamination (`Req #0`)**: Req #0 (`143,969` input tokens) completed TTFT in **`1.34 s`** (`107.7k tok/s` effective) because legacy `benchmark.num-warmups: 3` with `disable-shuffle: true` pre-cached its prompt right before the timed run. This proves that **prefix-cache hits bypass the 2× L4 prefill ceiling even at 144k tokens**, while Req #1 (`168k`) immediately overflowed the `267k`-token cache (`144k + 168k > 267k`) and forced full recomputation. (Warmup contamination has since been fixed via runner-managed isolated warmup.)

---

## 3. Production Workload Physics vs. 2× L4 Capacity

Pooled statistics from `data/data.csv` (30-day working-hour production profile):

| Statistic | Input Tokens | Output Tokens |
| --- | ---: | ---: |
| Mean | `34,357` | `735` |
| Std Dev | `52,329` | `1,160` |
| P50 / P95 / P99 | `4,693` / `154,185` / `217,490` | `220` / `2,719` / `5,014` |
| Input–Output Correlation | `-0.179` | — |

**Input length tail share (fitted distribution)**:
- `> 4,096` tokens: **53.2%**
- `> 16,384` tokens: **37.2%**
- `> 20,000` tokens: **35.3%**
- `> 32,768` tokens: **30.2%**
- `> 65,536` tokens: **21.1%**
- `> 131,072` tokens: **8.6%**
- `> 200,000` tokens: **1.6%**

**Capacity gap**:
- **At `0.0833 RPS`** (initial stress test): expected arrival rate is `2,862 in tok/s` + `61 out tok/s` — already exceeding 2× L4's delivered `2,502 total tok/s`.
- **At `0.552 RPS`** (historical mean): expected arrival rate is **`18,958 in tok/s` + `405 out tok/s`** (~6–7× above a single 2× L4 pod's raw prefill throughput).
- **Single-request TTFT ceiling on 2× L4**: at ~3,000–5,150 tok/s prefill, **any uncached prompt longer than ~17k–25k tokens exceeds the 5 s TTFT SLO even at zero concurrency**. Reaching high goodput therefore depends on **(a)** maximizing prefix-cache hit rates (requires enough KV capacity to retain warm histories), **(b)** boosting per-GPU prefill speed, and/or **(c)** scaling to 4× L4 or separating long-context traffic.
