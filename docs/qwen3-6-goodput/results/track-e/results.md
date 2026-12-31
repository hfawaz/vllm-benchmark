# Track E — vLLM-Native Disaggregated Prefilling

Back to [Results Index](../README.md) · [Study Hub](../../README.md) · [Roadmap](../../roadmap.md)

## Final Verdict — Closed as Non-Viable on PCIe L4s (`2026-12-29`)

> **Verdict: Close Track E as non-viable for production on PCIe L4s (no RDMA / NVLink).** Retain colocated Track C2 champion **`2× (4× L4 PP=2, TP=2 + A1a + A10a)`** (`68.0%` @ `0.10 RPS`, `36.0%` @ `0.25 RPS`).

### Key Conclusions

1. **Joint goodput loses to colocated `C2` at equal `8× L4` compute**:
   - Best Track E goodput (`E2f-bal` / `E3c`, `3P+1D`) reached **`62.0%`** @ `0.10 RPS` (**`-6.0 pp`** vs. `C2` `68.0%`) and **`17.0%`** @ `0.25 RPS` (**`-19.0 pp`** vs. `C2` `36.0%`).
   - Best-latency Track E topology (`E2c`, `1× 4L4 PP=2, TP=2 P + 2× 2L4 D`) reached **`61.0%`** @ `0.10 RPS` (**`-7.0 pp`**) and **`8.0%`** @ `0.25 RPS` (**`-28.0 pp`**).
2. **Decode isolation works massively — and proves the concept**:
   - `E2c` beat `C2` on **mean TPOT (`2.5–3.8×`)**, **P95 TPOT (`3.6–7.1×`)**, **P99 ITL (`32.50 ms` vs. `34.89 ms` @ `0.10 RPS`; `68.55 ms` vs. `963.38 ms` @ `0.25 RPS`)**, and **total throughput (`7,968` vs. `7,876 tok/s` @ `0.25 RPS`)**.
   - Producer `PP=2, TP=2` → consumer `TP=2, PP=1` passed the hybrid-model compatibility gate with `MultiConnector` (`NixlConnector` + 32 GiB `OffloadingConnector`).
3. **Why it still lost — `NixlConnector` / UCX transfer ceiling, NOT VPC bandwidth**:
   - Same-node `veth` TCP (`E2h`: `73.3 MB/s`) matched cross-node (`E2a`: `72.8 MB/s`).
   - Scaling `1P→3P` (`E2f-bal`: `201.6 MB/s`) or `2P→2D` (`E2b`: `252.1 MB/s`) lifted aggregate cross-node NIXL `2.8–3.5×`, but per-prompt handoff overhead kept TTFT **`+54%` to `+145%` worse** @ `0.10 RPS` and **`4.0–8.6×` worse** @ `0.25 RPS` vs. `C2`.
   - Separate same-node pods never used `cuda_ipc` or `shm` (UCX always logged `inter-node tcp/eth0`, even with shared `/etc/hostid`).
   - Even single-pod multi-container (`E2h-spod`, `shareProcessNamespace: true` + `hostIPC: true`) unlocked UCX `intra-node` + `device(cuda_ipc/cuda)` + `cma/memory` but only reached **`444.3 MB/s` (`1k`), `462.3 MB/s` (`24k` seq), and `283.0 MB/s` (`24k-c4`)** — still **`23×` slower** than same-pod `OffloadingConnector` (`6.49 GB/s`), because UCX still listed `rma_am(tcp/eth0)` alongside `device(cuda_ipc/cuda)` and `NixlPullConnector` emitted `80–130` descriptors per `508.8 MB` transfer.
   - `NixlPushConnector` (`E3c-push`) is unsupported by `llm-d-router-disagg-sidecar:v0.9.0` (missing `transfer_id`) and slower even when driven directly (`202.4 MB/s` `24k-c4`, `89–99%` in `nixl_post_time`).
4. **Why remaining `E2`/`E3`/`E4` items are closed without running**:
   - `E2g` (`1P+3D`) repeats the `1× 2L4` prefill TTFT wall (`15.0%` in `E2a`/`E2h`); `E2d`/`E2e` force `4× L4` decode into `TP=4` PCIe `PYNCCL` (decode `PP>1` is unsupported by NIXL).
   - `E3a` `max-num-batched-tokens: 8192` OOMs on `2× L4` @ `262k`; `E2f-q0-ep` regressed to `57.0%`; `E3c` `lpt=4096` tied `62.0%`. Remaining `E3` knobs cannot overcome the `23×` `NixlConnector` transfer penalty.
5. **When to revisit P/D**: Only on hardware with **RDMA (InfiniBand / RoCE) or NVLink** where NIXL transfers run at multi-GB/s rather than `73–283 MB/s`.

---

## E3c — `E2f-bal` + `long-prefill-token-threshold: 4096` on prefill (`8xL4-PD-3P1D`, `2026-12-29`)

- **Date**: `2026-12-29`
- **Tags**: `study=qwen3-6-goodput`, `xp=E3c-lpt4096`, `hardware=8xL4-PD-3P1D`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e3c-lpt-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e3c-lpt-pd-prefill` (`3/3` replicas on separate `2× L4` nodes), `qwen-e3c-lpt-pd-decode` (`1/1` replica on a `2× L4` node). All 4 serving pods stayed `Ready` with `0` restarts; cycled `0 → N` cleanly between `0.10` and `0.25 RPS` for cold GPU + CPU caches; all three releases uninstalled and verified cleaned up.
- **Config Delta vs `E2f-bal`**: Added `long-prefill-token-threshold: 4096` on prefill.
- **MLflow Runs**:
  - Smoke: `b680870b` (`2/2` ok, `0` failed, `100%` goodput, `mean_tpot=9.94 ms`, `p99_itl=15.29 ms`).
  - **`0.10 RPS` (`n=100`, `num_prefixes=3`)**: `abbc3ce9` (`100/100` ok, `0` failed, **`62.0%` goodput**, `TTFT`: **`2.23 s`** med / **`13.78 s`** mean / **`31.89 s`** P90 / **`69.74 s`** P95 / `136.79 s` P99, `TPOT`: `16.18 ms` med / `22.19 ms` mean / `38.79 ms` P95, `ITL`: `15.84 ms` med / **`31.90 ms`** P95 / `54.68 ms` P99, **`24.97 s`** mean E2EL, **`7.00`** peak concurrent, `3,393.01 tok/s` total / `69.89 tok/s` output).
    - Decode NIXL: `210` xfers, `78.13 GB` in `471.57 s` (`~165.7 MB/s`), `0` failures, `0` preemptions.
    - Prefill cache & balance: `zgr7w` `1.43M` (`15,232` GPU + `142,528` ext), `vskxg` `1.03M` (`30,464` GPU + `13,056` ext), `79v4t` `950k` (`64,768` GPU + `22,848` ext) — **`8.45%` total hit rate** (`288,896` hits).
  - **`0.25 RPS` (`n=100`, `num_prefixes=3`)**: `bcd3ed7c` (`100/100` ok, `0` failed, **`17.0%` goodput**, `TTFT`: `62.48 s` med / `68.01 s` mean / `181.16 s` P95, `TPOT`: `27.76 ms` med / `34.73 ms` mean / `59.60 ms` P95, `ITL`: `22.83 ms` med / `51.17 ms` P95 / `84.39 ms` P99, `peak concurrent: 30.00`, **`6,387.81 tok/s`** total / `131.59 tok/s` output, peak `349.68 tok/s`).
    - Decode NIXL: `206` xfers, `77.96 GB` in `925.74 s` (**`~84.2 MB/s`** — single decode fan-in collapsed under `30` concurrent requests), `0` failures, `0` preemptions.
- **Verdict**: **Adopt `lpt=4096` on `E2f-bal` (`62.0%` tied Track E best @ `0.10 RPS`, P90 TTFT `-34.0%`, mean TTFT `-7.7%`, peak concurrent `8 → 7`)**; under heavy load (`0.25 RPS`), `3P+1D` hits single-decode fan-in saturation (`17.0%` vs `C2`'s `36.0%`, `6,388` vs `7,876 tok/s`).

---

## E2f-q0-ep — `3× 2L4 P (EP=true) + 1× 2L4 D`, pure `queue`+`LRU` EPP routing (`8xL4-PD-3P1D`, `2026-12-29`)

- **Date**: `2026-12-29`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2f-q0-ep`, `hardware=8xL4-PD-3P1D`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2f-q0-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e2f-q0-pd-prefill` (`3/3` replicas on separate `2× L4` nodes), `qwen-e2f-q0-pd-decode` (`1/1` replica on a `2× L4` node). All 4 serving pods stayed `Ready` with `0` restarts; all three releases uninstalled and verified cleaned up.
- **Config Delta vs `E2f-bal`**: Removed `prefix-cache-scorer` from prefill profile (`queue-scorer: 1`, `no-hit-lru-scorer: 1`), and enabled `enable-expert-parallel: true` on prefill (`E3f`).
- **MLflow Runs**:
  - Smoke (`EP=true` P → `EP=false` D): `4f464a30` (`2/2` ok, `0` failed, `100%` goodput, `mean_tpot=10.01 ms`, `p99_itl=12.69 ms`).
  - Stage 2 (`0.10 RPS`, `n=100`, `num_prefixes=3`): `a2e53cf6` (`100/100` ok, `0` failed, **`57.0%` goodput**, `TTFT`: `2.53 s` med / `18.07 s` mean / `88.30 s` P95 / `149.25 s` P99, `TPOT`: `15.86 ms` med / `17.94 ms` mean / **`29.47 ms`** P95 / `63.83 ms` P99, `ITL`: `15.11 ms` med / `28.08 ms` P95 / **`45.53 ms`** P99, `28.60 s` mean E2EL, `3,393.50 tok/s` total / `69.90 tok/s` output).
- **Transfer & Cache Metrics**:
  - Decode NIXL: `210` transfers, `78.13 GB` in `608.73 s` (**`~128.3 MB/s`**, slower than `E2f-bal`'s `201.6 MB/s`), `0` failures, `0` preemptions.
  - Prefill routing & cache: `n42xd` `1.33M` (`8,384` GPU + `9,792` ext), `v2hjg` `1.32M` (`51,136` GPU + `29,376` ext), `cqmbs` `766k` (`1,088` GPU + `0` ext). Total cache hit rate dropped to **`2.92%`** (vs. `6.73%` on `E2f-bal` and `7.37%` on `E2f`).
- **Verdict**: **Reject (`57.0%` vs `62.0%` `E2f-bal`)** — removing `prefix-cache-scorer` cut cache hits by more than half (`7.37% → 2.92%`), and `EP=true` on prefill degraded NIXL throughput (`201.6 → 128.3 MB/s`) and TTFT (`14.93 → 18.07 s` mean). Keep **`prefix-cache-scorer: 1` / `queue-scorer: 4` and `EP=off`**.

---

## E2c & E2c+A1a — `1× 4L4 (PP=2, TP=2) P + 2× 2L4 (TP=2, PP=1) D` (`8xL4-PD-1P4-2D2`, `2026-12-29`)

- **Date**: `2026-12-29`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2c` / `E2c-A1a`, `hardware=8xL4-PD-1P4-2D2`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2c-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e2c-pd-prefill` (`1/1` `4× L4 PP=2, TP=2`), `qwen-e2c-pd-decode` (`2/2` `2× L4 TP=2, PP=1`). **Producer PP compatibility gate PASSED** (`PP=2, TP=2` → `TP=2, PP=1` with `MultiConnector` = `NixlConnector` + 32 GiB `OffloadingConnector`). All pods stayed `Ready` with `0` restarts; all three releases uninstalled and verified cleaned up.
- **MLflow / Results**:
  - Smoke (`E2c-smoke`): `f39903ee` (`2/2` ok, `0` failed, `100%` goodput, `mean_tpot=9.80 ms`, `p99_itl=18.77 ms`).
  - **`E2c` (`0.10 RPS`, `n=100`, `num_prefixes=3`)**: `results/20261229T113434Z-15902da7/` (`100/100` ok, `0` failed, **`61.0%` goodput**, `TTFT`: `2.56 s` med / **`8.69 s`** mean / **`38.72 s`** P95 / **`51.38 s`** P99, `TPOT`: `13.06 ms` med / **`17.17 ms`** mean / **`24.42 ms`** P95, `ITL`: **`11.56 ms`** med / **`22.28 ms`** P95 / **`32.50 ms`** P99, `17.76 s` mean E2EL / `11.38 s` med E2EL, `3,407.85 tok/s` total / `70.20 tok/s` output).
    - NIXL (`f5x4p`: `196` xfers, `39.32 GB`, `182.76 s`; `l6k2f`: `224` xfers, `38.81 GB`, `174.08 s`): `420` xfers (`2×` per prompt across 2 PP stages), **`78.13 GB`** in **`356.84 s` (`~218.9 MB/s`)**, `0` failures, `0` preemptions.
    - Prefill cache: **`287,808 / 3,418,118` (`8.42%`) pure GPU hits**, `0` CPU offload hits needed.
  - **`E2c+A1a` (`long-prefill-token-threshold: 4096` on prefill, `0.10 RPS`, `n=100`, `num_prefixes=3`)**: `76333d42` (`100/100` ok, `0` failed, **`60.0%` goodput**, `TTFT`: **`2.40 s`** med / **`8.15 s`** mean / **`37.67 s`** P95 / **`50.67 s`** P99, `TPOT`: `13.09 ms` med / `17.38 ms` mean / `36.36 ms` P95, `ITL`: `12.32 ms` med / `24.04 ms` P95 / `36.28 ms` P99, **`17.35 s`** mean E2EL / **`72.43 s`** P99 E2EL, `3,402.02 tok/s` total / `70.08 tok/s` output, peak `328.34 tok/s`).
    - NIXL (`6rd2v`: `188` xfers, `41.42 GB`, `165.25 s`; `t95lz`: `224` xfers, `36.54 GB`, `174.90 s`): `412` xfers, `77.96 GB` in `340.15 s` (**`~229.2 MB/s`**), `0` failures, `0` preemptions.
    - Prefill cache: **`287,808 / 3,416,055` (`8.43%`) pure GPU hits**.
  - **`E2c` (`0.25 RPS`, `n=100`, `num_prefixes=3`, smoke `35d26d44`)**: `87cf5729` (`100/100` ok, `0` failed, **`8.0%` goodput**, `TTFT`: `31.59 s` med / **`31.78 s`** mean / **`64.26 s`** P95 / **`76.27 s`** P99, `TPOT`: **`18.72 ms`** med / **`21.74 ms`** mean / `28.98 ms` P90 / **`45.10 ms`** P95, `ITL`: **`15.71 ms`** med / **`30.06 ms`** P95 / **`68.55 ms`** P99, `44.35 s` mean E2EL, **`19.00`** peak concurrent, **`7,968.23 tok/s`** total / **`164.14 tok/s`** output, peak **`502.41 tok/s`**).
    - NIXL delta (`649qg`: `232` xfers, `39.16 GB`, `360.00 s`; `qp6vp`: `180` xfers, `38.79 GB`, `248.46 s`): `412` xfers, `77.96 GB` in `608.46 s` (**`~128.1 MB/s`** — `+52%` faster than `E3c`'s `84.2 MB/s` @ `0.25 RPS`), `0` failures, `0` preemptions; decode split **`49.6% / 50.4%`** (`1.695M` / `1.723M`).
    - Prefill cache: **`460,608 / 3,418,437` (`13.47%`) pure GPU hits**.
    - All 3 `qwen-e2c025-pd-*` releases uninstalled and verified cleaned up (`0` restarts throughout).
- **Key Findings**:
  - **Best overall latency topology in Track E**: `E2c` cut `Mean TTFT` **`-41.8%`**, `P95 TTFT` **`-47.7%`**, `P99 TTFT` **`-51.1%`**, `P95 TPOT` **`-39.4%`**, and `Mean E2EL` **`-32.7%`** vs. `E2f-bal` (`62.0%`), and beat even colocated `C2` (`68%`) on **P99 ITL (`32.50 ms` vs. `34.9 ms`)**.
  - **At `0.25 RPS`, `E2c` hit `7,968 tok/s` total throughput** (slightly **above** `C2`'s `7,876 tok/s` and `+24.7%` above `E3c`'s `6,388 tok/s`) with **`21.74 ms` mean TPOT / `68.55 ms` P99 ITL**, `19` peak concurrent (vs. `E3c`'s `30`), and `2.1–2.8×` lower mean/P95 TTFT than `E3c` — but the single `4× L4` prefill worker saturated its `≤ 5 s` TTFT queue (`8.0%` goodput vs. `C2`'s `36.0%`).
  - Adding `A1a` (`lpt=4096`) lowered TTFT across every percentile (`8.69 → 8.15 s` mean, `51.38 → 50.67 s` P99) and P99 E2EL by **`-33.8%` (`109.42 → 72.43 s`)**, at a slight P95 TPOT trade-off (`24.42 → 36.36 ms`, `61.0% → 60.0%`).
- **Verdict**: **Best-latency Track E topology (`61.0%` goodput, `32.50 ms` P99 ITL, `8.69 s` mean TTFT)** — `E2f-bal` remains the highest raw goodput (`62.0%`).

---

## E3a — `max-num-batched-tokens: 8192` on `2× L4` prefill (`E2f-bal` base, `2026-12-29`)

- **Verdict**: **Infeasible at `max-model-len: 262144` on `2× L4` (`22.03 GiB`/GPU)**.
  - At `gpu-memory-utilization: 0.98`: smoke passed (`25ecd219`), then all 3 prefill pods hit **`torch.OutOfMemoryError`** in `chunk_gated_delta_rule_fwd` (`chunk_o.py:165`, tried `30 MiB` with `13.06 MiB` free).
  - At `gpu-memory-utilization: 0.95`: all 3 prefill pods failed engine initialization (`RESTARTS: 2`). Both Stage 2 runs cancelled; all releases uninstalled.

---

## E2b — `2× 2L4 P + 2× 2L4 D` on `llm-d` v0.9.0 (`8xL4-PD-2P2D`, `2026-12-29`)

- **Date**: `2026-12-29`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2b`, `hardware=8xL4-PD-2P2D`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2b-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e2b-pd-prefill` (`2/2` replicas on separate `2× L4` nodes), `qwen-e2b-pd-decode` (`2/2` replicas on separate `2× L4` nodes). All 4 serving pods stayed `Ready` with `0` restarts throughout; all three releases were uninstalled and verified cleaned up.
- **Config**: Identical to `E2a` (`max-model-len: 262144`, `gpu-memory-utilization: "0.98"`, `prefix-match-unit: 64`, `enable-mamba-shared-prefix-checkpoint: true`, `enable_qk_norm_rope_fusion: true`, `MultiConnector` = `NixlConnector` + 32 GiB `OffloadingConnector`, standard cross-node networking `UCX_NET_DEVICES=all`).
- **MLflow Runs**:
  - `llm-d` Gateway smoke: `ac7447b4` (`run_type=smoke`, `xp=E2b-smoke`, `2/2` ok, `0` failed, `100%` goodput, `mean_ttft=2,643.02 ms`, `mean_tpot=10.06 ms`, `p99_itl=11.70 ms`).
  - Stage 2 (`0.10 RPS`, `n=100`, `num_prefixes=3`): `16a8b627` (`100/100` ok, `0` failed, **`54.0%` goodput**, `TTFT`: `3.49 s` med / **`14.44 s`** mean / **`54.50 s`** P95 / **`82.53 s`** P99, `TPOT`: **`12.45 ms`** med / **`18.53 ms`** mean / `38.34 ms` P95 / `124.52 ms` P99, `ITL`: **`11.95 ms`** med / **`25.10 ms`** P95 / **`35.74 ms`** P99, **`23.52 s`** mean E2EL, `3,411.40 tok/s` total / `70.27 tok/s` output, peak concurrent `8.00`).
- **Transfer & Cache Metrics**:
  - Decode NIXL combined (`9msk2`: `110` xfers, `42.42 GB`, `172.91 s`; `lnt6t`: `100` xfers, `35.71 GB`, `136.98 s`): `210` transfers, **`78.13 GB`** transferred in **`309.89 s`** (`~1.48 s` avg/xfer, **`~252.1 MB/s`** aggregate — **`3.46×` faster** than `E2a`), `0` failed transfers, `0` failed notifications, `0` preemptions.
  - Prefill balance: `rzdbb` `1.74M` tokens (`60,416` GPU + `70,720` external hits), `x8k5c` `1.68M` tokens (`54,400` GPU + `63,104` external hits) — near-perfect **`50.9% / 49.1%`** split, `0` preemptions. Total cache hit rate `7.27%`.
- **Key Findings**:
  - **Best Track E NIXL bandwidth (`252.1 MB/s`), decode latency (`12.45 ms` med TPOT, `35.74 ms` P99 ITL), and TTFT tail (`54.50 s` P95 / `82.53 s` P99)** — adding a second decode pod lifted aggregate NIXL well past `E2f-bal`'s `201.6 MB/s` (`2P→2D` mesh avoids single-decode fan-in contention).
  - Lower joint goodput (`54.0%`) vs. `E2f-bal` (`62.0%`) comes strictly from the `TTFT ≤ 5 s` cliff (`median TTFT 3.49 s` with `2P` vs. `2.08–2.47 s` with `3P`).
- **Verdict**: **Best tail-latency & NIXL-bandwidth topology**, though `E2f-bal` (`62.0%`) remains the joint-goodput Track E champion.

---

## E2f-bal — `3× 2L4 P + 1× 2L4 D` with balanced EPP prefill weights (`8xL4-PD-3P1D`, `2026-12-29`)

- **Date**: `2026-12-29`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2f-bal`, `hardware=8xL4-PD-3P1D`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2f-bal-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e2f-bal-pd-prefill` (`3/3` replicas on separate `2× L4` nodes), `qwen-e2f-bal-pd-decode` (`1/1` replica on a `2× L4` node). All 4 serving pods stayed `Ready` with `0` restarts throughout; all three releases were uninstalled and verified cleaned up.
- **Config Delta vs `E2f`**: Only EPP prefill scheduling weights changed in `pd-config.yaml` — `prefix-cache-scorer: 1` / `queue-scorer: 4` (vs. `E2f`'s `3` / `2`).
- **MLflow Runs**:
  - `llm-d` Gateway smoke: `801a6d4f` (`run_type=smoke`, `xp=E2f-bal-smoke`, `2/2` ok, `0` failed, `100%` goodput, `mean_ttft=1,514.99 ms`, `mean_tpot=10.37 ms`).
  - Stage 2 (`0.10 RPS`, `n=100`, `num_prefixes=3`): `188f6d91` (`100/100` ok, `0` failed, **`62.0%` goodput**, `TTFT`: `2.47 s` med / **`14.93 s`** mean / **`74.02 s`** P95 / **`104.99 s`** P99, `TPOT`: **`16.16 ms`** med / `21.49 ms` mean / `40.27 ms` P95 / `118.50 ms` P99, `ITL`: `15.78 ms` med / **`32.30 ms`** P95 / `50.45 ms` P99, `3,390.89 tok/s` total / `69.85 tok/s` output, peak concurrent `8.00`).
- **Transfer & Cache Metrics**:
  - Decode NIXL: `210` transfers, **`78.13 GB`** transferred, **`387.46 s`** cumulative transfer time (`~1.85 s` avg/xfer, **`~201.6 MB/s`** aggregate — **`+7.7%`** vs. `E2f`'s `187.2 MB/s`), `11.26 s` total post time, `0` failed transfers, `0` failed notifications, `0` preemptions.
  - Prefill routing balance: `7nltb` received `1.48M` tokens (`58,752` GPU + `105,536` external hits), `l895r` received `1.07M` tokens (`46,784` GPU + `16,320` external hits), `2tbsp` received `866k` tokens (`2,752` GPU + `0` external hits). Total `0` preemptions across all 3 prefill pods.
- **Key Findings**:
  - **New Track E best: `62.0%` goodput** (`+1.0 pt` over `E2f`'s `61.0%`), cutting max-pod skew (`1.72M → 1.48M` tokens), P99 TTFT (`116.85 → 104.99 s`, `-10.2%`), and aggregate NIXL transfer time (`417.38 → 387.46 s`, **`201.6 MB/s`**).
  - Trade-off: slight cache-hit drop (`7.37% → 6.73%`) and higher TPOT tail (`P95 30.92 → 40.27 ms`).
- **Verdict**: **New Track E champion (`62.0%` @ `0.10 RPS`)** — beats colocated `4× 2L4` (`58%`), `1× 8L4` (`59%`), and `DP=2 PP=2 TP=2` (`36%`), trailing `2× (4L4 PP=2, TP=2)` (`68%`) by 6 points.

---

## E2f — `3× 2L4 P + 1× 2L4 D` on `llm-d` v0.9.0 (`8xL4-PD-3P1D`, `2026-12-28`)

- **Date**: `2026-12-28`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2f`, `hardware=8xL4-PD-3P1D`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2f-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e2f-pd-prefill` (`3/3` replicas on separate `2× L4` nodes), `qwen-e2f-pd-decode` (`1/1` replica on a `2× L4` node). All 4 serving pods stayed `Ready` with `0` restarts throughout; all three releases were uninstalled and verified cleaned up.
- **Config**: Identical to `E2a` (`max-model-len: 262144`, `gpu-memory-utilization: "0.98"`, `prefix-match-unit: 64`, `enable-mamba-shared-prefix-checkpoint: true`, `enable_qk_norm_rope_fusion: true`, `MultiConnector` = `NixlConnector` + 32 GiB `OffloadingConnector`, standard cross-node networking `UCX_NET_DEVICES=all`).
- **MLflow Runs**:
  - `llm-d` Gateway smoke: `bdd67a35` (`run_type=smoke`, `xp=E2f-smoke`, `2/2` ok, `0` failed, `100%` goodput, `mean_ttft=2,580.36 ms`, `mean_tpot=10.08 ms`, `p99_itl=11.12 ms`).
  - Stage 2 (`0.10 RPS`, `n=100`, `num_prefixes=3`): `327db6a0` (`100/100` ok, `0` failed, **`61.0%` goodput**, `TTFT`: **`2.08 s`** med / `15.23 s` mean / `78.50 s` P95 / `116.85 s` P99, `TPOT`: **`16.20 ms`** med / `18.73 ms` mean / **`30.92 ms`** P95 / `65.83 ms` P99, `ITL`: `15.54 ms` med / `33.36 ms` P95 / **`49.02 ms`** P99, `3,392.75 tok/s` total / `69.89 tok/s` output, peak concurrent `8.00`).
- **Transfer & Cache Metrics**:
  - Decode NIXL: `210` transfers, **`78.13 GB`** transferred, **`417.38 s`** cumulative transfer time (`~1.99 s` avg/xfer, **`~187.2 MB/s`** aggregate — **`2.57×` faster** than `E2a`/`E2h`'s `~73 MB/s`), `9.40 s` total post time, `0` failed transfers, `0` failed notifications, `0` preemptions.
  - Decode CPU offload: `55.46 GB` stored in `4.53 s`.
  - Prefill routing skew (`prefix-cache-scorer` weight `3`): `qtshw` received `1.72M` tokens (`97,920` GPU hits + `107,712` external hits), `424x2` received `923k` tokens (`0` hits), `mrfmm` received `778k` tokens (`33,216` GPU hits + `13,056` external hits). Total `0` preemptions across all 3 prefill pods.
- **Key Findings**:
  - **First Track E topology to beat colocated `4× 2L4` (`58%`), `1× 8L4 PP=4, TP=2` (`59%`), and `DP=2 PP=2 TP=2` (`36%`)** at `8× L4`, trailing only `2× (4L4 PP=2, TP=2)` (`68%`).
  - **Scaling `1P → 3P` multiplied cross-node NIXL throughput `2.57×` (`72.8 → 187.2 MB/s`)**: proves the `~73 MB/s` ceiling in `E2a` and `E2h` was **per prefill worker / per UCX peer endpoint**, not decode NIC or VPC saturation.
  - **Clear remaining headroom**: `prefix-cache-scorer` skewed ~50% of prefill tokens onto one pod (`qtshw`), driving the `78.5 s` P95 TTFT tail.
- **Verdict**: **Strong candidate (`61.0%` @ `0.10 RPS`)** — evaluate `E2b`/`E2c` and rebalance prefill routing / tune `E3` prefill parameters.

---

## E2h Transport Probes (`UCX_TLS` / `num_threads` / shared `/etc/hostid` / single-pod `cuda_ipc`, `2026-12-28`–`2026-12-29`)

All five same-node `g2-standard-48` diagnostic variants used isolated temporary releases and were cleaned up after probing:

| Variant | Config | MLflow Run(s) | Result / Throughput |
| :--- | :--- | :--- | :--- |
| **`E2h-ipc`** | `UCX_TLS=tcp,cuda_copy,cuda_ipc`, `UCX_LOG_LEVEL=info` | `32cefc2c` (`1k`), `a133f24f` (`32k-c4`) | `~359.7 MB/s` (`1k`), `~233.8 MB/s` (`32k-c4` delta); UCX logged `inter-node cfg#2 rma_am(tcp/eth0)` despite `libuct_cuda.so.0.0.0` present and `ucs_get_system_id()` matching. |
| **`E2h-ipcs`** | `UCX_TLS=cuda_ipc,cuda_copy` (no TCP), `UCX_LOG_LEVEL=debug` | — (crash at init) | Failed during intra-agent setup: `Unexpected UCX error: Destination is unreachable` → `NIXL_ERR_BACKEND`. UCX requires a host/control transport alongside `cuda_ipc`. |
| **`E2h-nt4`** | Default TCP + `NixlConnector` `num_threads: 4` | `e19154a7` (`1k`), `88e29638` (`32k-c4`) | `~348.3 MB/s` (`1k`), `~226.6 MB/s` (`32k-c4` delta) — no gain over default `num_threads`. |
| **`E2h-hostid`** | Shared `/etc/hostid` (`04030201`) + `UCX_TLS=tcp,shm,cuda_copy,cuda_ipc` | `0902ebf3` (`1k`) | `~349.4 MB/s` (`1k`); UCX still classified peer pod as `inter-node cfg#2 rma_am(tcp/eth0)` (`cma/memory` only appeared for `self`/`intra-node`). |
| **`E2h-spod`** | Single-pod multi-container (`shareProcessNamespace: true`, `hostIPC: true`, `UCX_TLS=tcp,shm,cuda_copy,cuda_ipc`, `routing-proxy` `:8000` → `:8200`) | in-pod probe (`qwen-e2h-spod`) | **Unlocked UCX `intra-node cfg#2 rma_am(tcp/eth0) device(cuda_ipc/cuda) am(tcp/eth0 cma/memory cuda_ipc/cuda)`**. **`444.3 MB/s`** (`1k`), **`462.3 MB/s`** (`24k` seq, `48,015` tok, `1,153.8 MB` in `2.496 s`), **`283.0 MB/s`** (`24k-c4` eff_bw, `4,268.4 MB` in `15.080 s` sum xfer, `wall=37.10 s` / `115.0 MB/s`, `0` failures; per-10s log `237–240 MB/s`). Still **`23×` slower** than same-pod `OffloadingConnector` (`980.4 MB` in `0.151 s` = **`6.49 GB/s`**). |
| **`E3c-push`** | `E3c` (`3P+1D`) with `kv_connector: NixlPushConnector` inside `MultiConnector` | smoke `5924b231` + direct `transfer_id` probe | **Booted cleanly on `v0.36.0`**, **but `llm-d-router-disagg-sidecar:v0.9.0` (`--kv-connector=nixlv2`) omits `transfer_id`** (`push_scheduler.py:277` warning: P drops KV, D re-prefills). Direct `transfer_id` probe (`bq69x → 8hw9d`, `0` failures): **`329.4 MB/s`** (`1k`), **`251.9 MB/s`** (`24k` seq, `1,067.1 MB` in `4.237 s`, **`4.187 s` `post_time`**), **`202.4 MB/s`** (`24k-c4` eff_bw, `4,268.4 MB` in `21.087 s`, **`18.782 s` `post_time`**) — **slower than Pull mode** (`226.6–283.0 MB/s`). **Reject.** |

- **Key `E2h-spod` takeaway**: `shareProcessNamespace: true` + `hostIPC: true` resolves UCX's `inter-node` classification without `hostNetwork: true` or EPP port-8000 collisions, giving `~2×` sequential bandwidth (`462.3 MB/s`) and `+21%` concurrent bandwidth vs. `E2h-ipc` (`233.8 → 283.0 MB/s`). However, because `rma_am(tcp/eth0)` remains listed alongside `device(cuda_ipc/cuda)` and `NixlPullConnector` averages `80–130` descriptors per `508.8 MB` transfer, throughput still stays **`23×` below PCIe GPU→CPU `OffloadingConnector` (`6.49 GB/s`)**. Follow-up lever identified in `v0.36.0`: `kv_connector: NixlPushConnector` (separate class in `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`, requires matching producer/consumer layout).

---

## E2h — Same-node `1× 2L4 P + 1× 2L4 D` on `g2-standard-48` (`4xL4-PD-samenode`, `2026-12-28`)

- **Date**: `2026-12-28`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2h`, `hardware=4xL4-PD-samenode`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2h-pd-gie` (GAIE `inferencepool` v1.5.0), `qwen-e2h-pd-prefill`, and `qwen-e2h-pd-decode`. Both serving pods co-located on a single **`g2-standard-48`** (`4× L4`) node via `deployment.affinity.podAffinity` (`topologyKey: kubernetes.io/hostname`) with disjoint pairs of GPUs, NUMA 0, `PHB` interconnect, `nvidia-smi topo -p2p r` = **`OK`**. All pods stayed `Ready` with `0` restarts throughout; all three releases were uninstalled and verified cleaned up.
- **Config**: Identical to `E2a` (`max-model-len: 262144`, `gpu-memory-utilization: "0.98"`, `prefix-match-unit: 64`, `enable-mamba-shared-prefix-checkpoint: true`, `enable_qk_norm_rope_fusion: true`, `MultiConnector` = `NixlConnector` + 32 GiB `OffloadingConnector`, standard pod networking `UCX_NET_DEVICES=all` with no `UCX_TLS` override — confirmed TCP over `veth`/`eth0` via `ss -tnp`).
- **MLflow Runs**:
  - `llm-d` Gateway smoke: `53c9c14b` (`run_type=smoke`, `xp=E2h-smoke`, `2/2` ok, `0` failed, `100%` goodput, `mean_ttft=1,494.65 ms`, `mean_tpot=10.35 ms`, `p99_itl=15.31 ms`; `4` NIXL transfers, `173.3 MB` in `0.53 s`, `~328.5 MB/s`).
  - Stage 2 (`0.10 RPS`, `n=100`, `num_prefixes=3`): `b7d41196` (`100/100` ok, `0` failed, **`15.0%` goodput**, `TTFT`: `48.14 s` med / `58.51 s` mean / `151.54 s` P95 / `178.98 s` P99, `TPOT`: `20.10 ms` med / `24.31 ms` mean / **`30.99 ms` P95**, `ITL`: `16.82 ms` med / `33.31 ms` P95 / **`50.82 ms` P99**, `3,382.67 tok/s` total / `69.68 tok/s` output).
- **Transfer & Cache Metrics**:
  - Decode NIXL: `210` transfers, **`78.13 GB`** transferred, **`1,065.39 s`** cumulative transfer time (`~5.07 s` avg/xfer, **`~73.3 MB/s`** effective — nearly identical to cross-node `E2a`'s `~72.8 MB/s`), `1.99 s` total post time (`~9.5 ms` avg), `0` failed transfers, `0` failed notifications, `0` preemptions.
  - Same-node throughput collapse under load: smoke (`4` xfers) averaged `~328.5 MB/s`; mid-run (`46` xfers) averaged `~189.8 MB/s`; full load (`210` xfers) collapsed to **`~73.3 MB/s`**.
  - Meanwhile on the **same node**, `OffloadingConnector` moved **`67.74 GB` GPU→CPU in `14.64 s` (`4.63 GB/s`)** and **`6.32 GB` CPU→GPU in `1.10 s` (`5.75 GB/s`)** — **`63–78×` faster than `NixlConnector` over UCX TCP**.
  - Prefill prefix cache: `44,096` GPU hits + `242,624` external/CPU offload hits = `286,720 / 3,418,123` (`8.39%` total hit rate).
- **Key Findings**:
  - **The `~73 MB/s` NIXL bottleneck is NOT cross-node VPC bandwidth**: Co-locating P/D on the same `g2-standard-48` host over pod `veth` TCP yielded **zero** aggregate speedup (`72.8 → 73.3 MB/s`, `1,075.08 → 1,065.39 s`, `15.0%` goodput unchanged). The ceiling is inside the **UCX TCP / NIXL transfer path** (likely single-threaded progress/contention under concurrent transfers), especially since same-node `OffloadingConnector` achieved `4.63–5.75 GB/s`.
  - **PCIe P2P (`cuda_ipc`) is supported** on `g2-standard-48` (`nvidia-smi topo -p2p r` reports `OK`), making explicit `UCX_TLS` (`cuda_ipc` / `shm` / `cma`) and `NixlConnector` `kv_connector_extra_config` tuning (`num_threads`, `push` vs. `pull`) the highest-leverage next diagnostics before scaling out.
- **Verdict**: **Do not adopt same-node `veth` TCP P/D (`15.0%` vs `47.0%` `2r-2xL4`)** — follow up with `UCX_TLS` / `cuda_ipc` and `kv_connector_extra_config` (`num_threads`, `push` mode) tests.

---

## E2a — `1× 2L4 P + 1× 2L4 D` on `llm-d` v0.9.0 (`4xL4-PD`, `2026-12-28`)

- **Date**: `2026-12-28`
- **Tags**: `study=qwen3-6-goodput`, `xp=E2a`, `hardware=4xL4-PD`, `stage=prod`
- **Temporary Releases / Pods**: `qwen-e2a-pd-gie` (GAIE `inferencepool` v1.5.0 + `llm-d-router-endpoint-picker:v0.9.0`), `qwen-e2a-pd-prefill` (`2× L4` node), and `qwen-e2a-pd-decode` (separate `2× L4` node with `llm-d-router-disagg-sidecar:v0.9.0`). All pods stayed `Ready` with `0` restarts; all three releases were uninstalled and verified cleaned up via `helm uninstall --wait`.
- **Config Delta (`deployment.vllmConfig` on top of `examples/gie-llm-d/pd-*.yaml`)**:
  ```yaml
  max-model-len: 262144
  gpu-memory-utilization: "0.98"
  prefix-match-unit: 64
  enable-mamba-shared-prefix-checkpoint: true
  compilation-config:
    pass_config:
      enable_qk_norm_rope_fusion: true
  kv-transfer-config:
    kv_connector: MultiConnector
    kv_load_failure_policy: fail
    kv_role: kv_producer # prefill; kv_consumer on decode
    kv_connector_extra_config:
      connectors:
        - kv_connector: NixlConnector
          kv_role: kv_producer # or kv_consumer
          kv_load_failure_policy: fail
        - kv_connector: OffloadingConnector
          kv_role: kv_both
          kv_connector_extra_config:
            cpu_bytes_to_use: 34359738368
  ```
- **MLflow Runs**:
  - `llm-d` Gateway smoke: `49614299` (`run_type=smoke`, `xp=E2a-smoke`, `2/2` ok, `0` failed, `100%` goodput, `mean_ttft=1,333.01 ms`, `mean_tpot=10.14 ms`, `p99_itl=15.39 ms`, `260 MB` cross-node NIXL transfer).
  - Stage 2 (`0.10 RPS`, `n=100`, `num_prefixes=3`): `e213dd1e` (`100/100` ok, `0` failed, **`15.0%` goodput**, `TTFT`: `48.78 s` med / `58.88 s` mean / `154.58 s` P95, `TPOT`: **`19.23 ms` med / `24.16 ms` mean / `35.60 ms` P95**, `ITL`: `17.30 ms` med / `33.41 ms` P95 / **`53.44 ms` P99**, `3,383 tok/s` total / `69.7 tok/s` output).
- **Transfer & Cache Metrics (`pd-evidence/e2a-final-metrics.txt`)**:
  - Decode NIXL: `212` transfers, **`78.22 GB`** transferred, **`1,075.08 s`** cumulative transfer time (`~5.07 s` avg/xfer, **`~72.8 MB/s`** effective cross-node bandwidth), `0` failed transfers, `0` failed notifications, `0` preemptions.
  - Prefill prefix cache: `24,512` GPU hits + `257,856` CPU offload hits = `282,368 / 3,418,224` (`8.26%` total hit rate); `67.95 GB` stored, `6.70 GB` loaded.
- **Key Findings & Caveats**:
  - **Decode isolation hypothesis strongly confirmed**: P95 TPOT dropped **`11.2×`** (`399.53 → 35.60 ms`) and P99 ITL dropped **`11.0×`** (`587.72 → 53.44 ms`) vs. iso-GPU `2× (2× L4)` (`3cfd75d9`), with `0` preemptions.
  - **TTFT bottleneck crushed joint goodput (`15.0%` vs `47.0%`)**: A single `2× L4` prefill worker queued deeply at `0.10 RPS`, compounded by slow cross-node NIXL transfer time (`~5.07 s` avg/xfer at `~72.8 MB/s`).
  - Prior Dec 28 `E2a` attempts `8919974b` and `969f1561` (legacy toy-proxy `kubectl port-forward`) are `run_type=invalid` due to dropped port-forwards mid-run; routing through the native `llm-d` internal HTTPS Gateway completely eliminated connection drops.
- **Verdict**: **Do not adopt `1× 2L4 P + 1× 2L4 D` (`15.0%` vs `47.0%` `2r-2xL4`)** — decode isolation works brilliantly, but next steps must evaluate prefill-heavy topologies (`E2f` `3× 2L4 P + 1× 2L4 D`, `E2c` `1× 4L4 P + 2× 2L4 D`) and investigate the `~72.8 MB/s` cross-node NIXL/UCX bandwidth ceiling.

---

## E1b–E1f — Full-Context, Cache & Concurrency Compatibility (`2026-12-28`, legacy toy proxy)

All five compatibility checks passed at `max-model-len=262144` with `MultiConnector` (`NixlConnector` + 32 GiB `OffloadingConnector`) before adopting the native `llm-d` Gateway router:

| XP | MLflow Run | Result |
| :---: | --- | --- |
| **E1b** | `11e60ce3` (`smoke`) | `3/3` correct & parity passed, `422,393` ext KV tokens, `8.88 GB` transferred |
| **E1c** | `1d63af88` (`smoke`) | `4/4` correct & parity passed, `66,453` ext KV tokens, `1.68 GB` transferred |
| **E1d** | `b41d8963` (`smoke`) | `5/5` correct, `1/1` parity passed, `499,854` ext KV tokens, `10.57 GB` transferred |
| **E1e** | `3821040e` (`smoke`) | `4/4` correct & parity passed, `244,444` ext KV tokens, `5.32 GB` transferred |
| **E1f** | `cdc17e3f`, `c2151f7c`, `584cd1da`, `900d1062` (`smoke`) | `1024-c2/c4` (`1,882` / `1,559 tok/s`, `mean_tpot=13.3/16.4 ms`), `32768-c2/c4` (`4,885` / `9,535 tok/s`, `mean_tpot=11.7/12.0 ms`, `0` failures) |

---

## E1a — Live Helm and NIXL smoke validation (`2026-12-27`, legacy toy proxy)

- **Verdict:** Native cross-node disaggregation works for the Qwen3.6 hybrid model at a 32,768-token context limit. Full production-length compatibility, B4 cache/offload interactions and performance under load remain to be tested.
- **Deployment:** Namespace `vllm`; temporary releases `qwen-e1-1227-prefill`, `qwen-e1-1227-decode` (one `2× L4 TP=2` pod each on separate `g2-standard-24` nodes), and CPU release `qwen-e1-1227-proxy`. Upstream `v0.36.0` toy proxy from `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`, mounted from ConfigMap `qwen-e1-1227-proxy-script`, uses `python3`.
- **Effective engine:** `v0.36.0`, `NixlConnector` (`kv_producer` / `kv_consumer`, `kv_load_failure_policy=fail`, UCX, CUDA buffer, `LBHNC`), `FLASHINFER`, `TP=2`, `PP=1`, `gpu-memory-utilization=0.95`, `max-model-len=32768`, `no-enable-extensible-kv-cache`, and `VLLM_USE_BREAKABLE_CUDAGRAPH=0`. Both workers registered hybrid SSM cache regions with 1,088-token logical blocks and 64-token physical kernel blocks.
- **Direct correctness tests:** 26 and 6,433 input tokens, deterministic arithmetic prompt, proxy and direct prefill responses both `42`. Decode-side NIXL metrics rose from zero to 4 transfers, 284,753,920 bytes, 6,457 external KV tokens, and zero failed transfers or notifications. This confirms actual cross-node transfer consumed by decode.
- **Native streaming benchmark smoke:** `98931e71` (`run_type=smoke`, `xp=E1`, `stage=micro`, `hardware=4xL4-PD`); 2 requests, 1,024 configured input tokens, 8 output tokens, concurrency 1, 1 RPS, 2/2 complete, 0 failures, 100% goodput, mean TTFT 458.83 ms, mean TPOT 10.07 ms, mean ITL 10.07 ms. This smoke run is excluded from the fixed-100 production comparison.
- **Artifacts verified:** standard native result, resolved config, command, execution log and proxy metadata fallback, plus `pd-role-snapshots.json`, `pd-pod-identities.json`, `pd-validation.json`. Role snapshots contain redacted `/server_info`, `/v1/models`, `/version`, and transfer metrics; the upstream toy proxy exposes completion endpoints but returns 404 for server inspection endpoints.
- **Cleanup:** verified all three releases and the script ConfigMap were removed, with zero remaining experiment-specific pods, ConfigMaps, services, ingress routes, autoscaling resources or secrets. Serving pods and final proxy pod remained ready with zero restarts during measured inference.
