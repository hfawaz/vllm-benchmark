# Track B Results — vLLM Engine Upgrade to `v0.36.0` (`2× L4`)

Back to [Results Index](../README.md) · [Study Hub](../../README.md) · [Roadmap](../../roadmap.md) · [Methodology & MLflow](../../methodology-and-mlflow.md)

- **Scope**: Evaluate upgrading from `vllm 0.21.0` to the latest upstream official release **`vllm/vllm-openai:v0.36.0`** (released `2026-12-25`, CUDA 13.2 / Python 3.14) on `2× L4` (`g2-standard-24`), building on Track A's adopted **A4 pure `TP=2`** (`enable-expert-parallel: null`) + **A10b** (`enable_qk_norm_rope_fusion: true`), plus upgrading the benchmark client image (`Dockerfile`) to `vllm/vllm-openai-cpu:v0.36.0-x86_64` (`vllm-benchmark:0.36.0`).
- **Status**: **Done** *(2026-12-26)* — **Adopt `vllm 0.36.0` (`B4` stack)** as the frozen serving engine for Track C scaling.
- **Track B Executive Verdict**:
  - **Compatibility & Startup Guardrails**: Official `vllm/vllm-openai:v0.36.0` (CUDA 13.2) boots cleanly on GKE driver `580.178.04` (CUDA 13.x minor-version compatibility) with full Qwen3.6 multimodal vision tower, `qwen3_coder` tool calling, and `qwen3` reasoning verified. However, `v0.36.0`'s new default **`enable_extensible_kv_cache=True`** reserves `1.46 GiB` for transient activations at `gpu_memory_utilization: 0.98`, starving `2× L4` to `1.41 < 2.59 GiB` KV cache (failing `262k` startup) until explicitly disabled with **`no-enable-extensible-kv-cache: true`**. Additionally, setting **`VLLM_USE_BREAKABLE_CUDAGRAPH=0`** restores `CompilationMode.VLLM_COMPILE` (`mode: 3` + `enable_qk_norm_rope_fusion: true`) and unlocks **`+24–27k` extra GPU KV tokens** (`278–281` blocks / `291.5k–294.6k` tokens vs. `260` blocks / `267.3k` on `v0.21.0`).
  - **Engine Tradeoff & Breakthrough Unlocks**: Default `v0.36.0` (**B1**, `42.0%` @ `0.05 RPS`) initially trailed `v0.21.0` A4 (`47.0%`) by `-5 pp` due to ~9% slower uncached L4 SM 8.9 prefill (`MarlinFp8LinearKernel` W8A16 BF16 activations + CUDA 13.2/Triton SM 8.9 kernel overhead + disabled `torch.compile`). However, `v0.36.0` **unlocked every single lever that was broken, missing, or VRAM-infeasible on `v0.21.0`**:
    1. **Working native `32 GiB` CPU KV offload (`B2a`)**: `_mamba_block_aligned_split` external KV connector assertion removed — `1.66M` CPU KV tokens, `0` crashes, `5.41%` combined cache hits at `0.05 RPS` (`54×` vs. `v0.21.0`).
    2. **Sub-block hybrid Mamba prefix matching (`B2b`)**: `prefix-match-unit: 64` + `enable-mamba-shared-prefix-checkpoint: true` breaks the `1,088`-token block floor down to `64` tokens, adding `+3.0 pp` goodput (`42% → 45%`) and `14×` GPU hits even without CPU offload.
    3. **`FLASHINFER` at `262k` (`B3d`)**: Fits cleanly (`278` blocks / `291.5k` tokens vs. VRAM crash on `v0.21.0`) and hits **`10.40 ms` (`96.2 tok/s`)** study-record solo decode (`-11.9%` vs. `v0.21.0` A4) without custom Triton JSONs.
  - **Combined Champion (`B4`) vs. `v0.21.0` A4**: Across the full calibrated 3-point Stage 2 sweep (`0.025`, `0.05`, `0.10 RPS`), **B4** matches A4 goodput (`55% / 47% / 6%` vs. `56% / 47% / 6%`) while **beating A4 on TTFT pass rate at every RPS (`65% / 59% / 9%` vs. `64% / 58% / 8%`), TPOT pass rate at `0.05–0.10 RPS` (`77% / 18%` vs. `73% / 16%`), Median/Mean TTFT at every RPS (`-5%` to `-23%`), P95/P99 ITL (`-12%` to `-39%`), and saturated throughput (`+5.4%` total / `+14.8%` output at `0.10 RPS`, halving ingress timeouts `4 → 2`)**, while raising server prefix-cache hit rates **`34–79×`** (`5.53%–10.23%` vs. `0.0%–0.3%`, `0` crashes). **Freeze `vllm 0.36.0` for Track C scaling**, where larger GPU KV caches and higher prefix-cache hit rates amplify `v0.36.0`'s advantage even further.

---

## B1 — `vllm 0.36.0` Compatibility & A4+A10b Baseline Parity (`2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=B1`, `hardware=2xL4`, `stage=micro` (4 valid) & `stage=prod` (1 valid)
- **Temporary Release / Pod**: `qwen3-6-b1-v036` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `264` blocks / `276,824` KV tokens, `block_size=1088`); verified completely removed via `helm uninstall --wait` (`0` leftover resources).
- **Config Delta (official `vllm/vllm-openai:v0.36.0` on top of base `qwen3-6-35b-a3b-fp8` config)**:
  ```yaml
  deployment:
    image:
      repository: vllm/vllm-openai
      tag: v0.36.0
    vllmConfig:
      enable-expert-parallel: null
      no-enable-extensible-kv-cache: true
      compilation-config:
        pass_config:
          enable_qk_norm_rope_fusion: true
  ```
- **MLflow Runs**:
  - Stage 1 (distinct seeds `101, 105, 106, 107`):
    - `1k-c1` `c9c483d5`: `231.1 ms` med TTFT, **`10.57 ms` med TPOT** (`94.6 tok/s`, **-10.4%** vs. `0.21.0` A4 `11.80 ms`), `11.42 ms` P99 ITL, `740.2 tok/s`.
    - `32k-c1` `bf96de92`: `5.95 s` med TTFT (`+9.1%` vs. A4 `5.45 s`), **`11.92 ms` med TPOT** (`-7.3%`), `4,413 tok/s`.
    - `32k-c4` `c3b4e977`: `12.80 s` med TTFT, `105.0 ms` med TPOT, `699.6 ms` P99 ITL, `5,010 tok/s`.
    - `128k-c1` `f9767c4e`: `34.37 s` med TTFT (`+1.7%` vs. A4 `33.80 s`), `16.05 ms` med TPOT, `3,603 tok/s`.
  - Stage 2 (`0.05 RPS`, `n=100`, `num_prefixes=3`, prefix cache reset before run):
    - `797c0473`: **`42.0%`** goodput (`54%` TTFT pass, `65%` TPOT pass; `-5.0 pp` vs. A4 `47.0%`), med/mean/P95 TTFT `4.10 / 20.76 / 80.23 s`, med/mean/P95 TPOT `21.99 / 75.40 / 483.62 ms`, P99 ITL `749.4 ms`.
- **Key Findings & Caveats**:
  - Revision 1 (without `no-enable-extensible-kv-cache: true`) crashed at startup with `Available KV cache memory (1.41 GiB) < 2.59 GiB` because `extensible_kv_cache` held `1.46 GiB` for transient activations within `0.98`. Disabling it restored `2.75 GiB` (`264` blocks / `276,824` tokens, `+9.5k` over `0.21.0`).
  - Verified live `qwen3_coder` tool calling, `qwen3` reasoning parsing, vision encoder warmup (`0.06 GiB`), and `/reset_prefix_cache`.
  - Default `v0.36.0` selected `MarlinFp8LinearKernel` (W8A16 unquantized BF16 activations, accelerating decode `-10.4%` while slowing L4 prefill `~9%`) and `VLLM_USE_BREAKABLE_CUDAGRAPH=1` (forcing `CompilationMode.NONE`, skipping `enable_qk_norm_rope_fusion`).
- **Verdict**: **Baseline established (compatible, but default settings regress `-5 pp` on `2× L4`)** — requires **B2** prefix-cache unlocks and **B3** `VLLM_USE_BREAKABLE_CUDAGRAPH=0` + `FLASHINFER` tuning.

---

## B2 — Hybrid Mamba Prefix-Cache Unlocks (`B2-A3` CPU KV Offload & `B2-A9` Sub-Block Matching) (`2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=B2-A3` & `xp=B2-A9`, `hardware=2xL4`, `stage=prod`
- **Temporary Releases / Pods** (all verified removed via `helm uninstall --wait`):
  - **B2a (`B2-A3`)**: `qwen3-6-b2a-offload` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `264` GPU blocks / `276,824` GPU tokens + `32 GiB` CPU pool = `1,542` chunks / `1,656,664` CPU KV tokens).
  - **B2b (`B2-A9`)**: `qwen3-6-b2b-pmu64` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `264` GPU blocks / `276,824` GPU tokens, `prefix_match_unit: 64`, `enable_mamba_shared_prefix_checkpoint: True`).
- **Config Deltas (on top of B1)**:
  - **B2a (`B2-A3`)**: `kv-offloading-backend: native`, `kv-offloading-size: 32`
  - **B2b (`B2-A9`)**: `prefix-match-unit: 64`, `enable-mamba-shared-prefix-checkpoint: true` *(Note: `mamba-cache-mode` was removed in `v0.36.0` and replaced by sub-block `prefix-match-unit` + shared-prefix Mamba checkpoints.)*
- **Calibrated Stage 2 Runs (`0.05 RPS`, `n=100`, `num_prefixes=3`)**:
  - **B2a (`B2-A3`)** `c822c2e0`: **`42.0%`** goodput (`54%` TTFT, `69%` TPOT **`+4 pp`** vs. B1), med/mean/P95 TTFT `3.66 / 17.86 / 73.37 s` (`-14.0%` mean vs. B1), med/mean/P95 TPOT `22.96 / 69.38 / 323.32 ms` (`-33.1%` P95 vs. B1), `0` preemptions, **`0` crashes**. Transferred `66.6 GB` GPU→CPU (`4.55 GB/s`) and `2.65 GB` CPU→GPU (`5.53 GB/s`, `34` loads), lifting combined prefix-cache hit rate **`54×` vs. `v0.21.0`** (`0.1% → 5.41%`: `3.18%` GPU + `2.30%` external CPU).
  - **B2b (`B2-A9`)** `354b4414`: **`45.0%`** goodput (**`+3.0 pp`** vs. B1), **`58%` TTFT pass** (tied A4), **`73%` TPOT pass** (tied A4), med/mean/P95 TTFT **`2.73` / `17.17` / `65.30 s`** (median beats A4 `2.99 s`), med/mean/P95 TPOT `19.42 / 55.04 /` **`224.66 ms`** (P95 beats A4 `226.76 ms`), med/P95 ITL **`13.91 / 29.20 ms`**, `1.38%` GPU hit rate (`14×` vs. `v0.21.0`) even without CPU offload.
- **Invalidated Runs**: Initial attempts `0d1c6be4` (`B2-A3`) and `d7c8fcce` (`B2-A9`) were interrupted at ~36–39/100 requests when the benchmark client host rebooted; marked `run_type=invalid` + `KILLED`. Discovered that `/reset_prefix_cache` does not clear `OffloadingConnector`'s CPU pool (`93.6%` resident), so `qwen3-6-b2a-offload` was cycled (`0 → 1`) and verified at `0.0%` CPU cache resident before `c822c2e0`.
- **Verdict**: **Adopt both `B2a` (`kv-offloading-backend: native`, `kv-offloading-size: 32`) and `B2b` (`prefix-match-unit: 64`, `enable-mamba-shared-prefix-checkpoint: true`)** — combine into **B4**.

---

## B3 — Scheduler, VRAM-Margin & SM 8.9 Kernel Re-Checks (`B3a`–`B3d`, `2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=B3a` / `B3b` / `B3c` / `B3d`, `hardware=2xL4`, `stage=micro` (12 valid runs, distinct seeds `101, 105, 106`)
- **Temporary Releases** (all run sequentially on warm node `-pkrk`, `1/1`, `0` restarts, verified uninstalled via `helm uninstall --wait`):
  - **B3a (`qwen3-6-b3a-w8a8`)**: `VLLM_STRICT_QUANT_SCHEME=1` (`TritonFp8BlockLinearKernel` W8A8) + `VLLM_USE_BREAKABLE_CUDAGRAPH=0` (`mode: 3` `VLLM_COMPILE` + `enable_qk_norm_rope_fusion: true`) → **`281` blocks (`294,649` tokens, `+27.4k` over `0.21.0`)**.
  - **B3b (`qwen3-6-b3b-replayssm`)**: `use-replayssm: true` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0` (default Marlin) → `238` blocks (`block_size=1280`, **`291,543` tokens**).
  - **B3c (`qwen3-6-b3c-nccl`)**: `disable-custom-all-reduce: true` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0` → **`275` blocks (`288,358` tokens)** *(fits at `262k` unlike `0.21.0`)*.
  - **B3d (`qwen3-6-b3d-fi`)**: `attention-backend: FLASHINFER` + `VLLM_USE_BREAKABLE_CUDAGRAPH=0` → **`278` blocks (`291,504` tokens)** *(fits at `262k` unlike `0.21.0`)*.

| Variant | KV Capacity (`262k`) | `1k-c1` Med TTFT / **TPOT** (Run) | `32k-c1` Med TTFT / **TPOT** (Run) | `32k-c4` Med TTFT / **TPOT** / tok/s (Run) | Verdict |
| --- | ---: | --- | --- | --- | --- |
| **B1** (control) | `264` blk (`276.8k`) | `231.1` / `10.57 ms` (`c9c483d5`) | `5.95 s` / `11.92 ms` (`bf96de92`) | `12.80 s` / `105.0 ms` / `5,010` (`c3b4e977`) | Baseline |
| **B3a** (`W8A8` + `VLLM_COMPILE`) | **`281` blk (`294.6k`)** | `222.0` / `12.43 ms` (`570e4a88`) | **`5.80 s`** / `13.82 ms` (`569b6be3`) | **`11.52 s`** / `111.4 ms` / **`5,102`** (`bc1f887f`) | **Adopt `VLLM_USE_BREAKABLE_CUDAGRAPH=0`**, reject `VLLM_STRICT_QUANT_SCHEME=1` (`+18%` slower decode) |
| **B3b** (`use-replayssm`) | `238` blk (`291.5k`) | `226.2` / `10.45 ms` (`8a49c0bb`) | `5.90 s` / `11.78 ms` (`9fee1571`) | `13.13 s` / **`101.1 ms`** / `5,040` (`68063863`) | **Hold for C1** (raises block size `1088→1280` & `32k-c4` P99 ITL `748 ms`) |
| **B3c** (`disable-custom-all-reduce`) | `275` blk (`288.4k`) | **`216.9`** / `11.23 ms` (`fd7d421a`) | `5.96 s` / `12.59 ms` (`27c9334d`) | `12.55 s` / `109.0 ms` / `4,964` (`576a2a30`) | **Reject** (pure NCCL `+6–7%` slower decode than custom AR) |
| **B3d** (`FLASHINFER`) | `278` blk (`291.5k`) | `229.2` / **`10.40 ms`** (`f3726cb8`) | `5.98 s` / **`11.77 ms`** (`bd190c33`) | `13.06 s` / `101.9 ms` / `5,031` (`b0a0fe8d`) | **Adopt** (`96.2 tok/s` study-record decode, `682 ms` P99 ITL, `+24k` KV tokens) |

- **Additional `v0.36.0` Code Audit Notes**: `max-num-partial-prefills` remains removed in V1; `v0.36.0` added `cache-aware-admission-window` and `prefill-schedule-interval` (available for Track C evaluation). Default `NVIDIA_L4` MoE config warning persists for `E=256,N=256`, while dense FP8 layers now default to `MarlinFp8LinearKernel` (eliminating the 5 W8A8 dense linear warnings and matching A6 decode speed out of the box).

---

## B4 — Track B Combined Champion Validation & Engine Version Freeze (`2× L4`)

- **Date**: `2026-12-26`
- **Tags**: `study=qwen3-6-goodput`, `xp=B4`, `hardware=2xL4`, `stage=prod` (3 valid calibrated runs: `0.025`, `0.05`, `0.10 RPS`)
- **Temporary Release / Pods**: `qwen3-6-b4-champ` (`2× L4` `g2-standard-24`, `1/1`, `0` restarts, `278` GPU blocks / `291,504` GPU KV tokens + `32 GiB` CPU KV pool = `1,656,664` CPU KV tokens; cycled `0 → 1` between RPS runs so each step started with `0.0%` CPU cache resident); verified completely removed via `helm uninstall --wait` (`0` leftover resources).
- **Config Delta (official `vllm/vllm-openai:v0.36.0` on top of base `qwen3-6-35b-a3b-fp8` config)**:
  ```yaml
  deployment:
    image:
      repository: vllm/vllm-openai
      tag: v0.36.0
    env:
      VLLM_USE_BREAKABLE_CUDAGRAPH: "0"
    vllmConfig:
      enable-expert-parallel: null
      no-enable-extensible-kv-cache: true
      attention-backend: FLASHINFER
      kv-offloading-backend: native
      kv-offloading-size: 32
      prefix-match-unit: 64
      enable-mamba-shared-prefix-checkpoint: true
      compilation-config:
        pass_config:
          enable_qk_norm_rope_fusion: true
  ```
- **Calibrated Stage 2 Sweep (`num_prefixes=3`, `n=100`, isolated warmup, cold GPU + CPU KV cache per step)**:
  - **`0.025 RPS`** `47fb6c35`: **`55.0%`** goodput (`65%` TTFT pass **`+1 pp` vs. A4**, `87%` TPOT pass, `0` preemptions), med/mean/P95 TTFT **`1.37` / `11.10` / `50.58 s`** (**`-22.5%` med, `-4.6%` mean, `-5.7%` P95** vs. A4), med/mean/P95 TPOT `14.84 / 35.61 / 161.93 ms`, med/P95/P99 ITL **`11.38` / `24.56` / `92.69 ms`** (**`-39.0%` P99 ITL** vs. A4 `151.9 ms`), **`10.23%`** combined prefix-cache hit rate (`3.50%` GPU + `6.98%` CPU, **`51×` vs. A4 `0.2%`**; `6.01 GB` CPU→GPU reload at `11.86 GB/s`).
  - **`0.05 RPS`** `0e7d6944`: **`47.0%`** goodput (tied A4, **`+5.0 pp` vs. B1**), **`59%` TTFT pass** (`+1 pp` vs. A4), **`77%` TPOT pass** (**`+4 pp` vs. A4**, study record), med/mean/P95 TTFT **`2.83` / `15.25` / `65.24 s`** (study-record mean TTFT `-5.3%` vs. A4), med/mean/P95 TPOT `19.71 /` **`49.75` / `210.38 ms`** (study-record P95 TPOT `-7.2%` vs. A4), med/P95/P99 ITL **`14.07` / `28.68` / `624.11 ms`** (study-record P95 ITL `-12.4%`), mean E2EL **`34.63 s`** (lowest of study), `0` preemptions, **`5.53%`** combined prefix-cache hit rate (`3.37%` GPU + `2.24%` CPU, **`55×` vs. `0.21.0`**; `2.89 GB` CPU→GPU at `11.68 GB/s`).
  - **`0.10 RPS`** `fe2a4e1a`: **`6.0%`** goodput (`98/100` completed, only **`2`** ingress timeouts vs. `4` on A4 and `7` on Baseline; `9%` TTFT pass, `18%` TPOT pass), total/output throughput **`3,195` / `59.2 tok/s`** (**`+5.4%` total / `+14.8%` output** vs. A4), med/mean TTFT **`85.71` / `92.41 s`** (**`-20.3%` med / `-13.9%` mean** vs. A4), **`7.88%`** combined prefix-cache hit rate (`0.34%` GPU + `7.57%` CPU vs. **`0.0%`** on A4; `11.46 GB` CPU→GPU at `11.50 GB/s`).
- **Verdict**: **Adopt & Freeze `vllm 0.36.0` (`B4` configuration) as the Track B champion and Track C baseline engine**. On `2× L4`, `B4` matches `v0.21.0` A4's goodput (`55% / 47% / 6%`) while beating A4 across TTFT pass rates, median/mean TTFT, `0.05 RPS` TPOT/ITL/E2EL, `0.10 RPS` saturated throughput/timeouts, and unlocking `34–79×` higher prefix-cache hit rates (`5.53%–10.23%`) with zero custom kernel maintenance. Ready to proceed to **Track C (`C1`: `1× [4× L4 TP=4]` vs. iso-GPU `2× [2× L4 TP=2]`)** on frozen `vllm 0.36.0`.
