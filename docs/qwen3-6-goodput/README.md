# Qwen3.6-35B-A3B-FP8 Goodput Optimization Study

Long-running benchmark roadmap and progress hub for bringing `Qwen3.6-35B-A3B-FP8` serving goodput to **≥ 95%** under production traffic (`TTFT <= 5,000 ms`, `TPOT <= 33.33 ms` / ≥ 30 output tok/s).

- **MLflow Study Tag**: `tags.study = 'qwen3-6-goodput'` in experiment `vllm-benchmark`
- **Target Namespace**: `vllm` (GKE GPU cluster)
- **Baseline Config**: `qwen3-6-35b-a3b-fp8` vLLM serving deployment (`2× L4`, `v0.21.0`)
- **Target SLOs**: `TTFT <= 5,000 ms`, `TPOT <= 33.33 ms`, joint goodput attainment **≥ 95%** toward historical mean `0.552 RPS`
- **Last Synced with MLflow**: `2026-12-31`

---

## Documents in This Folder

| Document | Purpose | Update Cadence |
| --- | --- | --- |
| [README.md](README.md) | Study hub, live progress dashboard, current best config, sync workflow | After every experiment / milestone |
| [baseline-diagnosis.md](baseline-diagnosis.md) | 2× L4 deployment profile, forensic analysis of baseline runs, production workload physics | Static reference (update only if baseline deployment or prod profile changes) |
| [roadmap.md](roadmap.md) | Prerequisites and detailed experiment plan across Tracks A, B, C, D, E, F, and G | When priorities, vLLM flags, or experiment designs change |
| [methodology-and-mlflow.md](methodology-and-mlflow.md) | Single-node & iso-GPU multi-replica Helm checklists, Stage 1/2 & Track G runbooks, MLflow tagging & sync rules | When runner workflows, CLI flags, or tagging conventions change |
| [results/](results/README.md) | Cross-track Stage 2 summary & MLflow registry ([results/README.md](results/README.md)) plus per-track subfolders ([track-a/](results/track-a/results.md), [track-b/](results/track-b/results.md), [track-c/](results/track-c/results.md), [track-d/](results/track-d/results.md), [track-e/](results/track-e/results.md), [track-f/](results/track-f/results.md), [track-g/](results/track-g/results.md)) | Append after every completed or invalidated experiment |

---

## Live Progress Dashboard

### Infrastructure & Benchmark Prerequisites

| Item | Status | Where / Reference | Notes |
| --- | --- | --- | --- |
| Helm chart `deployment.vllmConfig` ConfigMap | **Done** | Helm chart (`--config /etc/vllm/config.yaml`) | Replaces fixed `deployment.args` allowlist with native kebab-case vLLM YAML config. |
| GKE Inference Gateway (`llm-d`) & native P/D / tiered routing Helm support | **Done** *(Tracks E & F validated)* | GAIE `inferencepool` `v1.5.0` + `llm-d` `v0.9.0` | Adds `llm-d` EPP overlays (`context-length-aware`, prefix/load scorers, and P/D `routing-proxy` sidecar); supersedes legacy toy-proxy overlays. |
| Isolated runner-managed warmup | **Done** | `vllm-benchmark` | Top-level `warmup` sends fresh random prompts disjoint from measured datasets (`benchmark.num-warmups: 0`), preventing Req #0 prefix-cache contamination. |
| Configurable MLflow tags | **Done** | `vllm-benchmark` | `mlflow.tags` supported in YAML and Hydra overrides; `production.yaml` pre-populates `study`, `xp`, `stage`, `hardware`. |
| Pre-commit Python & YAML linting | **Done** | `vllm-benchmark` | `.githooks/pre-commit` runs Ruff and minimal yamllint on staged files. |
| Backfill MLflow tags on historical runs | **Done** | Experiment `vllm-benchmark` | All 36 baseline/early runs tagged with `run_type` (`benchmark` / `smoke` / `invalid`); study runs tagged with `study`, `xp`, `stage`, `hardware`, and caveat notes. |

### Experiment Tracker (Tracks A, B, C, D, E, F, G)

| ID | Experiment | Hardware | Status | Key Result (Prod Goodput / Speed) | Primary MLflow Runs |
| :---: | --- | :---: | :---: | --- | --- |
| **Base** | Initial baseline (`TP=2`, `EP=true`, `batched=4096`) | `2xL4` | **Done** | `n=100, num_prefixes=3`: `52.0%` @ `0.025`, `41.0%` @ `0.05`, `5.0%` @ `0.10 RPS` (`0.0–0.3%` server cache hit) | `48934d83`, `44b078c0`, `6dbab2a4` |
| **A1** | Short-request interleaving & lazy KV reservation (`long-prefill-token-threshold`, `no-scheduler-reserve-full-isl`) | `2xL4` | **Done** *(Reject standalone)* | `0.05 RPS`: A1a (`lpt=2112`) `44.0%` (**+6 pp TTFT**, **-40% med TTFT**, but `-8 pp TPOT` from chunk stalls); A1b (`no-isl`) `45.0%` (`16` preemptions, `+121%` P95 TTFT); `max-num-partial-prefills` unsupported in V1 | `328f7d6a`, `09c13c63` + 2 micro |
| **A2** | Chunked prefill budget (`max-num-batched-tokens: 1280` vs `4096` vs `8192`) | `2xL4` | **Done** *(Keep `4096`)* | `0.05 RPS`: `1280` regressed to `37.0%` (`-10 pp`, `-14.5%` prefill); `8192` tied `47.0%` (`75%` TPOT pass, `36.9 ms` P99 ITL, `-3.5%` solo TTFT) | `cf5731dd`, `901f9f1f` + 4 micro |
| **A3** | Reclaim CUDA-graph VRAM & native CPU KV offload (`32 GiB`) | `2xL4` | **Done** *(Reject on `0.21.0`)* | `OffloadingConnector` crashes on first external hit (`AssertionError: External KV connector is not verified yet` under Mamba `align`, `5ca488dd`); `cg=8, max-num-seqs=8` (`+6` blocks → `266`) regressed `-5 pp` to `42.0%` @ `0.05 RPS` | `862051b6` (`5ca488dd` invalid) |
| **A4** | Pure `TP=2` (`EP=false`) vs. Expert Parallel (`EP=true`) | `2xL4` | **Done** *(Adopt)* | `56.0%` @ `0.025` (**+4 pp**), `47.0%` @ `0.05` (**+6 pp**), `6.0%` @ `0.10 RPS`; **-18–52% TPOT**, **-24–43% TTFT** | `e9066515`, `075ce5e6`, `d7bcc0ff` + 16 micro |
| **A5** | MoE & Attention backends (`marlin`, `FLASHINFER`) | `2xL4` | **Done** *(Reject on `2xL4`)* | Both fail `max_model_len=262144` KV fit (`2.57 GiB` req): Marlin `2.36 GiB` (`17.45 GiB` load, weight-only SM 8.9); FlashInfer `2.20 GiB` (`0.61 GiB` CUDA graph). Triton + FA2 win on `2xL4` (revisit FlashInfer on `B3` / `C1`) | — *(startup VRAM audit)* |
| **A6** | Autotune L4 Triton FP8/MoE kernels (`A4-A6` & `A4-A6-A10b`) | `2xL4` | **Done** *(Reject)* | Tuned 6 `NVIDIA_L4` JSONs (`1.01–2.59×` kernel speedup; archived as MLflow artifacts `l4_triton_configs/`); **-9–10% decode TPOT** (`10.60 ms` / `94.3 tok/s`), but no goodput gain over A4 (`43.0%` / `45.0%` vs `47.0%`, JIT compile risk on new `M` buckets) — not worth custom config maintenance | `308fd3fa`, `778c4364` + 6 micro |
| **A7** | Native MTP speculative decoding (`mtp`, 1–3 tokens) | `4xL4` | **Deferred** | Deferred from `2xL4` (VRAM scarce, uncongested TPOT already passes); test on **C1 (`4xL4`)** | — |
| **A8** | PCIe `PHB` communication (`PP=2` & `disable-custom-all-reduce`) | `2xL4` | **Done** *(Reject on `2xL4`)* | Both fail `262144` KV fit (`2.57 GiB` req): `PP=2` `1.92 GiB` (`17.60 GiB` load); `disable-custom-all-reduce` `2.45 GiB` at `cg=32` and `2.56 GiB` even at `cg=8/seqs=8`. Revisit on **B3** / **C1 (`4xL4`)** | — *(startup VRAM audit)* |
| **A9** | Hybrid Mamba prefix-cache granularity (`mamba-cache-mode: all`) | `2xL4` | **Done** *(Unsupported in `0.21.0`)* | vLLM `0.21.0` logs `Qwen3_5Moe` unsupported for `mamba_cache_mode='all'`, silently falling back to `'align'` (`1,056`-token block floor, `260` blocks); re-test on latest vLLM in **B2** | — *(`--inspect` verified)* |
| **A10** | Interactivity preset & graph fusion passes | `2xL4` | **Done** *(Adopt A10b)* | A10a (`interactivity`) fails `262k` KV fit (`0.75 GiB` graphs → `2.06 < 2.57 GiB`); A10b (`enable_qk_norm_rope_fusion`) cuts solo TTFT **-4.4–15.1%**, ties **`47.0%`** @ `0.05 RPS` with zero VRAM cost | `e25d5d35` + 3 micro |
| **B1** | Upgrade vLLM (`0.21.0` → `0.36.0`) & A4+A10b baseline parity | `2xL4` | **Done** | Boots cleanly on CUDA 13.2 / driver `580.178.04` with `no-enable-extensible-kv-cache: true` (`264` blk / `276.8k`); `-10.4%` solo decode (`10.57 ms`), but `42.0%` @ `0.05 RPS` (`-5 pp` vs A4 due to Marlin W8A16 prefill + breakable CG) | `797c0473` + 4 micro |
| **B2** | `v0.36.0` hybrid Mamba prefix-cache unlock (`B2a` CPU KV offload & `B2b` `prefix-match-unit: 64`) | `2xL4` | **Done** *(Adopt both)* | **B2a** (`32 GiB` CPU offload): `0` crashes, `1.66M` CPU tokens, **`5.41%` hits (`54×` vs `0.21.0`)**, `42.0%` (`-33%` P95 TPOT vs B1); **B2b** (`pmu=64` + shared ckpt): **`45.0%` (`+3 pp`)**, `58%` TTFT / `73%` TPOT, `2.73 s` med TTFT, `13.91 ms` med ITL | `c822c2e0`, `354b4414` |
| **B3** | `v0.36.0` VRAM margin & kernel re-check (`B3a` W8A8, `B3b` ReplaySSM, `B3c` NCCL, `B3d` `FLASHINFER`) | `2xL4` | **Done** *(Adopt `bcg=0` + `FI`)* | `VLLM_USE_BREAKABLE_CUDAGRAPH=0` unlocks `+24–27k` GPU KV tokens (`278–281` blk), fitting `FLASHINFER` (**B3d**: **`10.40 ms` / `96.2 tok/s`** record decode, `291.5k` KV) and NCCL (**B3c**, rejected `+6%` slower); W8A8 (**B3a**) slower decode (`12.43 ms`); ReplaySSM (**B3b**) `10.45 ms` (`1280` blk, hold for C1) | 12 micro runs ([track-b/results.md](results/track-b/results.md)) |
| **B4** | Track B combined champion validation & engine freeze (`v0.36.0`) | `2xL4` | **Done** *(Adopt & Freeze `v0.36.0`)* | `55.0%` @ `0.025` (**`10.23%` hits**, `1.37 s` med TTFT, `92.7 ms` P99 ITL), **`47.0%`** @ `0.05` (**`59%` TTFT / `77%` TPOT**, `15.25 s` mean TTFT, `210 ms` P95 TPOT, `5.53%` hits), `6.0%` @ `0.10` (**`3,195 tok/s` `+5.4%`**, `98/100` ok, `7.88%` hits) | `47fb6c35`, `0e7d6944`, `fe2a4e1a` |
| **C1** | Scale to `4× L4` (`PP=2, TP=2` vs. `TP=4`) vs. **iso-GPU `2× (2xL4 TP=2)`** + Track A/B redo | `4xL4` vs `2r-2xL4` | **Done** *(Adopt `PP=2, TP=2` + `A1a`)* | Naive `TP=4` collapsed to `30%` @ `0.10 RPS` (PCIe `PYNCCL`); **`PP=2, TP=2`** doubled KV (`2.28M`), cut `32k` TTFT `-35%` (`3.53 s`), & **`+A1a` (`lpt=4096`)** hit **`44%`** @ `0.10` (`68%` TTFT, `6.96 s` mean) vs. `2r-2xL4` `47%` (`56%` TTFT, `12.72 s` mean); `57%` vs `58%` @ `0.05 RPS`; `+20.5%` peak tok/s @ `0.25 RPS` | `4632780a`, `c8f05e06`, `3cfd75d9`, `fb90af1e` + 31 micro/prod |
| **C2** | Iso-GPU 8-L4: **`1× (8xL4 PP4TP2)`** vs. **`2× (4xL4 PP2)`** vs. **`4× (2xL4 B4)`** | `8xL4` vs `2r-4xL4` vs `4r-2xL4` | **Done** *(Adopt `2r-4xL4`)* | **`2r-4xL4` hit study-record `68.0%`** @ `0.10 RPS` (**`+9 pp`** vs `1× 8xL4` `59%`, **`+10 pp`** vs `4r-2xL4` `58%`) & `36%` vs `18%` @ `0.25` (`8,573 tok/s` @ `0.50`). **`1× 8xL4 PP=4, TP=2`** (`5.14M` KV, `2.27 s` `32k`, `11.26 s` `128k`) won TTFT (`76%` pass, **`4.00 s` mean** @ `0.10`) but lost TPOT (`24%` @ `0.25`). `TP=8` (`EP=off`/`on`) invalid (`512/8=64` vs FP8 `block_k=128`) | `e1d532ef`, `cde4d754`, `507ed8c1`, `2b2915e5`, `550a8a41` + 6 runs |
| **C3** | Reference `1× RTX PRO 6000` (`TP=1`, 96 GB) | `1xRTX6000` | **Skipped** *(GCE stockout)* | `g4-standard-48` (`1× RTX PRO 6000` pool) hit persistent `GCE out of resources` across 3 attempts; skipped | — |
| **D1** | vLLM-native `DP=2, TP=2` (`EP=off` & `EP=on`) on `4× L4` vs. K8s `2× (2xL4)` | `4xL4` | **Done** *(Reject)* | `0.10 RPS`: `D1a` (`EP=off`) **`20.0%`** (`49%` TTFT / `26%` TPOT, `1,528 ms` P99 ITL, `1` timeout); `D1b` (`EP=on`) **`22.0%`** (`54%` TTFT / `23%` TPOT, `1,380 ms` P99 ITL, `1` timeout) — **`-25–27 pp` behind** `2r-2xL4` (`47%`) due to lockstep MoE DP waves + PCIe `AllGather+ReduceScatter` | `68eea46f`, `39301f6d` + 8 micro |
| **D2** | vLLM-native `DP=2, PP=2, TP=2` (`EP=off`/`on`) & `DP=4, TP=2` (`EP=on`) on `8× L4` vs. `2× (4xL4)` / `4× (2xL4)` | `8xL4` | **Done** *(Reject)* | `0.10 RPS`: `D2a` (`EP=off`) **`36.0%`** (`68%` TTFT / `47%` TPOT, `1,135 ms` P99 ITL); `D2a-EP` **`26.0%`** (`73%` TTFT / `32%` TPOT, `5.40 s` mean TTFT); `D2b-EP` (`DP=4, TP=2, EP=on`, `5.39M` KV) **`22.0%`** (`1,527 ms` P99 ITL, `1` timeout) — **`-32–46 pp` behind** `2r-4xL4` (`68.0%`). (`D2b EP=off` structurally invalid: `512/8=64 < block_k=128`) | `b47c2be1`, `e8e92ece`, `c5bd0995` + 12 micro |
| **D3** | `DP + EP` (DP-Attention + EP-MoE) & cache-aware DP routing | `4xL4` / `8xL4` | **Done** *(Reject)* | `DP+EP` (`D1b`/`D2a-EP`/`D2b-EP`) sped prefill `+23–43%` (`N=512`) but slowed solo decode `+40–58%` and kept `1,045–1,527 ms` lockstep ITL stalls (`22–26%` @ `0.10 RPS`). `v0.36.0` `DPLBAsyncMPClient` has no cross-rank prefix-cache router (`cache-aware-admission-window` is per-engine only); use external LLM-aware router for independent replicas | Covered by `D1b`, `D2a-EP`, `D2b-EP` ([track-d/results.md](results/track-d/results.md)) |
| **E1** | Native vLLM P/D compatibility and hybrid KV/Mamba state transfer | `2xL4 P + 2xL4 D` | **Done** *(All passed)* | E1a–E1f passed at `262k` with `MultiConnector` (NIXL + 32 GiB CPU offload) + `llm-d` v0.9.0 Gateway smoke (`49614299`: `2/2`, `100%` goodput, `10.14 ms` TPOT) | `98931e71`, `11e60ce3`, `b41d8963`, `49614299` |
| **E2** | Disaggregated vs. colocated iso-GPU comparison (`E2a`–`E2c`, `E2f`, `E2h`) | `4xL4` / `8xL4` | **Done** *(Closed — Non-viable on PCIe L4s)* | **`E2f-bal`** (`3P+1D`) hit Track E best **`62.0%`** @ `0.10 RPS` (`201.6 MB/s` NIXL); **`E2c`** (`1×4L4 PP2 P + 2×2L4 D`) hit **`61.0%`** (`32.5 ms` P99 ITL) & **`7,968 tok/s`** (`8%` goodput) @ `0.25`; **`E2b`** (`2P+2D`) `54.0%` (`252.1 MB/s`); **`E2a`/`E2h`** `15.0%` (`73 MB/s`, even `E2h-spod` `cuda_ipc` capped at `283 MB/s` = `23×` slower than `OffloadingConnector`). `E2d/E2e/E2g` closed | `188f6d91`, `76333d42`, `87cf5729`, `16a8b627`, `e213dd1e` |
| **E3** | Role-specific vLLM parameter tuning (`E3a`, `E3c`, `E3f`, `NixlPushConnector`) | `4xL4` / `8xL4` | **Done** *(Closed)* | **`E3c`** (`lpt=4096` on `E2f-bal`) tied **`62.0%`** @ `0.10` (`-34%` P90 TTFT) & hit `17.0%` @ `0.25`; **`E3a`** (`batched=8192`) OOMed on `2× L4`; **`E2f-q0-ep`** (`EP=true`, no prefix) regressed to `57.0%`; **`E3c-push`** (`NixlPushConnector`) rejected (`202 MB/s`, unsupported by `llm-d` sidecar). Remaining knobs closed | `abbc3ce9`, `bcd3ed7c`, `a2e53cf6` |
| **E4** | Final P/D champion validation & verdict | `4xL4` / `8xL4` | **Done** *(Closed — Non-viable on PCIe L4s)* | Best Track E (`62.0%` @ `0.10`, `8–17%` @ `0.25`) trails colocated `C2` (`68.0%` / `36.0%`) and `F3b` (`70.0%` / `62.0%`) due to the `23×` `NixlConnector`/UCX transfer bottleneck; revisit P/D only on RDMA / NVLink hardware | [track-e/results.md](results/track-e/results.md) |
| **F1** | Two-stage evaluation loop (micro + prod RPS sweep) | All | **Done** | Validated in **A4** and used across Tracks A–F (distinct-seed Stage 1 + fixed `n=100` Stage 2 ladder) | See [methodology-and-mlflow.md](methodology-and-mlflow.md) |
| **F2** | Warmup isolation & low-RPS prefix-cache calibration | All | **Done** | Isolated runner warmup; `num_prefixes` lowered `10 → 3` & fixed `n=100` Stage 2 ladder (`0.025→1.0 RPS`) | — |
| **F3** | Context-length routing / tiering (`F3a`/`F3b` `2×2L4+1×4L4`, `F3c` `2×4L4`) | `8 L4` iso-GPU | **Done** *(Adopt `F3b`)* | **`F3b` (soft `enableFiltering: false`) hit study-record `70.0%` @ `0.10 RPS`** (`94.3%` on `≤32k`, `718 ms` med TTFT) & **`62.0%` @ `0.25 RPS`** (`+26 pp` vs `C2` `36%`, `-44%` mean TTFT vs `F3a`). `F3a` hard `69% / 62%`; `F3c` hard `67% / 60%` | `6728f989`, `b8cd9258`, `b03c3093`, `631003cf` ([track-f](results/track-f/results.md)) |
| **F4** | Prefix-aware and load-aware routing (`F4a` `prefix:3, q:2` vs `F4b` `q:4, prefix:1`) | `2r-4xL4` | **Done** *(Keep `prefix:3, q:2`)* | **`F4a` doubled GPU cache hits** (`3.56% → 8.49%` @ `0.10`, `6.23% → 13.09%` @ `0.25`) and hit **`38.0%` @ `0.25 RPS`** (`+12 pp` TTFT pass vs `C2`, `8,070 tok/s`). `F4b` edged `0.10` (`63%` vs `62%`) but regressed to `32.0%` @ `0.25` | `09597588`, `99190b7e`, `153795f2`, `76e5dfba` |
| **G1** | `8 L4` staged prod ramp: `1× [8× L4 PP=4, TP=2]` (`llm-d` / single pod) | `8xL4` | **Skipped** *(GCE stockout)* | `g2-standard-96` unavailable across 12/12 regional probes | [track-g/results.md](results/track-g/results.md) |
| **G2** | `8 L4` staged prod ramp: `2× [2× L4]` short + `1× [4× L4 PP2]` long (`F3b` soft) | `2r2xL4-1r4xL4-ctx` | **Done** *(8× L4 Champ)* | **`71.7% / 68.7% / 63.3% / 55.8%`** @ `0.10 / 0.165 / 0.25 / 0.331 RPS` (**`+13.4–35.2 pp`** vs `G-Base` `58.3% / 51.5% / 36.7% / 20.6%`) | `03f6b14e`, `77fe3b13`, `8f4409f7`, `b9b3f2bd` |
| **G3** | `8 L4` staged prod ramp: `2× [4× L4 PP=2, TP=2]` (`F4a`) | `2r-4xL4` | **Done** | **`63.3% / 59.6% / 45.3% / 16.1%`** @ `0.10 / 0.165 / 0.25 / 0.331 RPS` (`10,546 tok/s`, `22.45%` GPU hits @ `S4`; `G2` leads by `+39.7 pp` @ `S4`) | `9edee8ca`, `39a20413`, `0a977a07`, `71bac877` |
| **G3b** | `8 L4` `1S+1L 4× L4 PP2` (`F3b` soft/hard, `32k`/`16k`) | `2r-4xL4-ctx` | **Done** | Soft `32k`: **`71.7% / 66.7% / 63.3% / 46.7%`**; hard `32k`: **`64.0%`** / `44.7%` @ `S3/S4`; soft `16k`: `60.7%` @ `S3` | `579c9e8d`, `fe873435`, `65f8a088`, `a49f76c3`, `f1c43237` |
| **G4** | `8 L4` 30-min soak (`G2`), cross-track waterfall (`G-Base`, `G-A`, `G-B`, `G-C`, `G-B-F4a`, `G-F3-3S1L`), & `G2-12L4` | `8xL4` / `12xL4` | **Done** | **`G4` soak**: **`59.1%`** (`84.4%` S / `0.7%` L, `8,270 tok/s`); **`G2-12L4`**: **`70.7%`** (`0.25`) / **`65.8%`** (`0.331`, **`11,038 tok/s`**); **`G-Base→G-B-F4a→G-F3-3S1L`** complete | `638239de`, `3fd4204b`, `d0587b50` ([track-g/results.md](results/track-g/results.md)) |

---

## Current Best Configuration

- **Overall `8× L4` study champion (Tracks A–F complete) — `F3b` Soft Context-Length-Aware Tiering (`llm-d` v0.9.0 + frozen `vllm/vllm-openai:v0.36.0`)**:
  - **Router / EPP**: GAIE `inferencepool` v1.5.0 + `llm-d` v0.9.0 (`examples/gie-llm-d/ctx-inferencepool.yaml` with **`enableFiltering: false`**, `context-length-aware: 5`, `prefix-cache-scorer: 3`, `queue-scorer: 2`, `kv-cache-utilization-scorer: 2`, `no-hit-lru-scorer: 2`).
  - **Short tier (`llm-d.ai/context-length-range: "0-32768"`)**: **`2× [2× L4 TP=2, B4]`** (`g2-standard-24`) — low-latency `PP=1` decode (`11.4 ms` med ITL) isolated from long-prompt prefill stalls.
  - **Long tier (`llm-d.ai/context-length-range: "32769-1048576"`)**: **`1× [4× L4 PP=2, TP=2 + B4 + A1a]`** (`g2-standard-48`) — `2.28M` GPU KV cache (`8.70×` @ `262k`), `3.53 s` `32k` TTFT.
  - **Measured Stage 2 performance (`n=100, num_prefixes=3`)**:
    - **`0.10 RPS` (all-time record)**: **`70.0%` goodput** (**`94.3%`** on `SHORT ≤ 32k`, `100%` short TTFT, **`718 ms`** med TTFT, **`11.36 ms`** med ITL, `3,416 tok/s`).
    - **`0.25 RPS` (all-time record)**: **`62.0%` goodput** (**`+26.0 pp`** vs. `C2` `36.0%`, **`+24.0 pp`** vs. `F4a` `38.0%`, **`88.6%`** on `SHORT ≤ 32k`, `9.13 s` mean TTFT `-43.6%` vs. hard tiering `F3a`, `38.96 ms` P95 ITL, `7,312 tok/s`).
- **Frozen serving engine & `4× L4` single-node unit (`C1-PP2TP2-A1a`)**: Official **`vllm/vllm-openai:v0.36.0`** (with client `vllm-benchmark:0.36.0`) on **`4× L4` (`g2-standard-48`)**:
  - `nvidia.com/gpu: 4` on a `4× L4` GPU node (`g2-standard-48`)
  - `deployment.env.VLLM_USE_BREAKABLE_CUDAGRAPH: "0"` (restores `CompilationMode.VLLM_COMPILE`)
  - **`tensor-parallel-size: 2`, `pipeline-parallel-size: 2`** (**C1-A8 breakthrough** — avoids PCIe `PHB` `PYNCCL` `TP=4` bottleneck, eliminates `num_key_value_heads=2` duplication to **`2,280,652` GPU KV tokens / `8.70×` @ `262k`**, cuts `32k` TTFT `-35%` to `3.53 s`, and lifts `32k-c4` throughput `+50%` to `8,470 tok/s`)
  - `enable-expert-parallel: null` (**A4**), `no-enable-extensible-kv-cache: true`, `attention-backend: FLASHINFER` (**B3d**)
  - **`long-prefill-token-threshold: 4096`** (**A1a**, `+3.0 pp` goodput on `4× L4 PP=2, TP=2`, `-24%` P95 ITL; keep `max-num-seqs: 16`)
  - `kv-offloading-backend: native`, `kv-offloading-size: 32` (**B2a**), `prefix-match-unit: 64`, `enable-mamba-shared-prefix-checkpoint: true` (**B2b**), `compilation-config: {pass_config: {enable_qk_norm_rope_fusion: true}}` (**A10b**)
  - **Reference uniform-pool & smaller-budget numbers**:
    - **1× `4× L4` (`4` L4s)**: **`57.0%`** @ `0.05 RPS`, **`44.0%`** @ `0.10 RPS` (`+14 pp` over naive `TP=4` `30.0%`), **`5,876 tok/s`** peak @ `0.25 RPS`.
    - **2× `4× L4` (`8` L4s, uniform pool)**: **`68.0%`** @ `0.10 RPS` (`C2` Envoy RR), **`38.0%`** / **`8,070 tok/s`** / **`13.09%`** GPU cache hits @ `0.25 RPS` (`F4a` `llm-d` `prefix:3, q:2`), and **`8,573 tok/s`** (`0` timeouts) @ `0.50 RPS` (`C2`).
    - **1× `2× L4` (`2` L4s, constrained fallback)**: **B4** (`TP=2, EP=null, FLASHINFER, bcg=0, offload32, pmu=64, A10b`) at `55% / 47% / 6%` @ `0.025 / 0.05 / 0.10 RPS`.

---

## Recommendations (Post-Tracks A–F)

### 1. Recommended Topology by GPU Budget (Frozen `vllm/vllm-openai:v0.36.0`)

| Budget / Priority | Recommended Deployment | Why |
| --- | --- | --- |
| **`8 L4` (Best overall goodput)** | **`F3b`: `2× [2× L4 B4]` short + `1× [4× L4 PP=2, TP=2 + B4 + A1a]` long** with `llm-d` soft tiering (`enableFiltering: false`) | **All-time study records: `70.0%` @ `0.10 RPS` (`94.3%` on `≤32k`) & `62.0%` @ `0.25 RPS` (`+26.0 pp` vs. `C2`, `88.6%` on `≤32k`, `9.13 s` mean TTFT, `7,312 tok/s`)**. Isolates short-request decoding from long-prompt prefill stalls while allowing overflow spillover. |
| **`8 L4` (Uniform pool / peak throughput)** | **`2× [4× L4 PP=2, TP=2 + B4 + A1a]`** with `llm-d` `F4a` (`prefix:3, q:2`) or Envoy RR | **`68.0%`** @ `0.10 RPS` (RR), **`38.0%` & `8,070 tok/s` (`13.09%` GPU cache hits)** @ `0.25 RPS` (`F4a`), and **`8,573 tok/s`** (`0` timeouts) @ `0.50 RPS` — simpler single-tier pool when max raw throughput matters more than short-prompt isolation. |
| **`8 L4` (Single-request TTFT specialist)** | `1× [8× L4 PP=4, TP=2 + B4 + A1a]` (`1` × `g2-standard-96`) | Only if lowest solo/long-context TTFT is the sole goal (`5.14M` KV, `2.27 s` `32k`, `11.26 s` `128k`, `76%` TTFT pass / `4.00 s` mean @ `0.10 RPS`); single pipeline stalls decode under load (`59%` @ `0.10`, `18%` @ `0.25`). |
| **`4 L4` (Best single-node unit)** | **`1× [4× L4 PP=2, TP=2 + B4 + A1a]`** (`1` × `g2-standard-48`) | **`2.28M` GPU KV (`8.70×` @ `262k`)**, `3.53 s` `32k-c1` (`-35%`), **`44.0%` @ `0.10 RPS`** (`+14 pp` over naive `TP=4` `30.0%`), `57.0%` @ `0.05 RPS`, and `+20.5%` peak throughput over `2× (2× L4)`. |
| **`2 L4` (Constrained fallback)** | **`1× [2× L4 TP=2 + B4]`** (`1` × `g2-standard-24`) | Best 2-GPU baseline (`55% / 47% / 6%` @ `0.025 / 0.05 / 0.10 RPS`, `34–79×` higher prefix-cache hits vs. `v0.21.0`). |

### 2. Explicitly Avoid

- **`TP=4` on `4× L4`** (`30.0%` @ `0.10 RPS` — loses custom 2-GPU P2P all-reduce over `PHB` PCIe and duplicates KV heads).
- **`TP=8` on `8× L4` (`EP=off` or `EP=true`)** and **`DP=4, TP=2, EP=off`** (structurally fail weight load: expert `intermediate_size / 8 = 512 / 8 = 64 < FP8 block_k = 128`).
- **vLLM-native `--data-parallel-size > 1` (`DP=2` or `DP=4`, `EP=off` or `EP=true`) on PCIe L4s** (`20%–36%` @ `0.10 RPS`, **`-22` to `-46 pp` below** independent Kubernetes replicas — `v0.36.0` forces lockstep `DPEngineCoreProc` waves and MoE `AllGather+ReduceScatter` across `DP × TP` / cross-NUMA `SYS`, freezing peer ranks for `~850–1,528 ms` P99 ITL).
- **Disaggregated P/D (`NixlConnector` / `NixlPushConnector`) on PCIe L4s without RDMA/NVLink** (`62.0%` @ `0.10`, `8–17%` @ `0.25` — `73–283 MB/s` UCX bottleneck is `23×` slower than `OffloadingConnector` and loses to colocated `C2` & `F3b`).
- **Hard context-length filtering (`enableFiltering: true`) when short pods can fit long prompts** (`F3a` loses `-43.6%` mean TTFT and `-9.3%` throughput at `0.25 RPS` vs. soft spillover `F3b`), and **over-weighting `queue-scorer` (`queue:4, prefix:1`)** (`F4b` regressed to `32.0%` @ `0.25 RPS` vs. `F4a` `38.0%`).
- **`enable-expert-parallel: true` on pure TP**, **`A7` MTP-2** (`40%` @ `0.10 RPS`), **`B3a` W8A8** (`VLLM_STRICT_QUANT_SCHEME=1`), **`max-num-batched-tokens: 8192` on `PP=2`** (engine timeout/restart) or `2× L4` P/D prefill (OOM), **`use-replayssm`** (incompatible with KV offload), and **`max-num-seqs: 32`** (`A10a`, dilutes `A1a` `44% → 41%`).

### 3. Next Steps & Promotion Prerequisites

1. **Promote `vllm/vllm-openai:v0.36.0`**: Mirror the frozen `v0.36.0` image to a private container registry (if required) and adopt the native vLLM YAML `--config` deployment setup.
2. **Adopt `F3b` soft tiering as the default `llm-d` config**: Configure `ctx-inferencepool.yaml` with `enableFiltering: false` (retaining `context-length-aware: 5, prefix-cache-scorer: 3, queue-scorer: 2, kv-cache-utilization-scorer: 2, no-hit-lru-scorer: 2`) and verify vision, tool-calling, and reasoning parity before rolling out to production.
3. **Execute Track G (`16× L4` staged production-scale ramp & soak) before final sizing**: Validate `16× L4` topologies (`G1` `2× 8L4`, `G2` `2× 2L4 + 3× 4L4` soft tiering, `G3` `4× 4L4`) under full 10-minute production windows (`simulation.duration_seconds: 600`, no `n=100` cap, unfiltered prompt-length distribution) ramping `0.25 → 0.331` (L4's `60%` share of `0.552 RPS`, assuming `40%` goes to RTX) `→ 0.45 → 0.552 RPS` (failover), followed by a 30-minute soak (`G4`, `596` prompts at `0.331 RPS`). Because `LONG > 32k` (`30%` of traffic, `94%` of input tokens) remains physically capped by uncached L4 prefill FLOPs, Track G will also measure how much steady-state prefix caching lifts `> 32k` TTFT and guide any length-tiered TTFT SLOs or higher-FLOP GPU adoption (`RTX PRO 6000` / `H100` / `H200` when available).

---

## Keeping Roadmap Docs in Sync with MLflow

After finishing any experiment (or invalidating a run), update both MLflow and this folder before opening/merging the PR:

1. **Tag every MLflow run** via `production.yaml` / Hydra (`mlflow.tags.study`, `xp`, `stage`, `hardware`) and set `run_type=invalid` + a clear `mlflow.note.content` for any failed, restarted, or contaminated run.
2. **Append results to [results/track-\<x\>/results.md](results/README.md)** (and add Stage 2 rows / invalidated entries to [results/README.md](results/README.md)) with exact MLflow Run IDs, links, metrics, and verdict.
3. **Update this [README.md](README.md)** progress table, `Last Synced with MLflow` date, and Current Best Configuration.
4. **Update [roadmap.md](roadmap.md)** only if learnings change priorities, flags, or future experiment designs.

See [methodology-and-mlflow.md](methodology-and-mlflow.md) for exact MLflow filter strings and runbooks.
