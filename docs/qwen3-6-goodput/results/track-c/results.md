# Track C Results — GPU Scaling & Iso-GPU Compute Comparisons (`4× L4`, `8-GPU` Iso-Compute)

Back to [Results Index](../README.md) · [Study Hub](../../README.md) · [Roadmap](../../roadmap.md) · [Methodology & MLflow](../../methodology-and-mlflow.md)

- **Scope**: Scale across existing GKE L4 GPU node pools (`C1`: 4-GPU iso-compute `1× 4× L4` vs. `2× [2× L4]`, plus full Track A/B lever re-screening on `4× L4`; `C2`: 8-GPU iso-compute **`1× [8× L4]`** vs. **`2× [4× L4]`** vs. **`4× [2× L4]`**; `C3`: `1× RTX PRO 6000` availability probe) on the frozen Track B engine (**`vllm/vllm-openai:v0.36.0`**, **B4** stack).
- **Status**: **Done** *(2026-12-27)* — **53 Track C MLflow runs** (`52` valid benchmarks + `1` invalidated `f91c41dd`). All temporary Helm releases uninstalled via `helm uninstall --wait` and verified zero leftover resources in namespace `vllm`.
- **Track C Executive Verdict**:
  1. **Critical PCIe Topology Discovery (`TP=4` Fails vs. `PP=2, TP=2` Breakthrough on `4× L4`)**:
     - `g2-standard-48` (`4× L4`) connects all 4 GPUs via PCIe Host Bridge (`PHB`). vLLM `v0.36.0` **disables custom P2P all-reduce on > 2 PCIe-only GPUs** and falls back to `PYNCCL`. Combined with `num_key_value_heads=2` duplicating KV heads across 2 GPU pairs (`block_size=576`, `1.195M` KV tokens) and shrinking `EP=off` MoE tiles to `N=128`, naive **`TP=4` (`C1-B4` & `C1-EP`) collapsed to `30.0%` goodput at `0.10 RPS`** — **`-17.0 pp` worse** than iso-GPU **`2× (2× L4 TP=2)` (`47.0%`)**!
     - Switching `4× L4` to **`PP=2, TP=2`** (**`C1-A8-PP2TP2`**, Track A8 unlocked on `4× L4`) keeps each TP group at 2 GPUs (retaining custom P2P all-reduce + `E=256, N=256` MoE tiles) and eliminates KV head duplication: **GPU KV cache nearly doubles (`1.195M → 2.281M` tokens, `8.70×` @ `262k`)**, **`32k-c1` TTFT drops `-35.0%` (`5.44 s → 3.53 s`, `100%` pass!)**, **`32k-c4` throughput jumps `+50.1%` (`5,643 → 8,470 tok/s`)**, and **`128k-c1` TTFT drops `-29.1%` (`26.59 s → 18.84 s`)**.
  2. **Track A & B Redo on `4× L4 PP=2, TP=2`**:
     - **Adopt `A1a` (`long-prefill-token-threshold: 4096`)**: What regressed `-3 pp` on `2× L4` in Track A becomes a **`+3.0 pp` win on `4× L4 PP=2, TP=2`** (`41.0% → 44.0%` @ `0.10 RPS`, `68%` TTFT pass, `58%` TPOT pass, P95 ITL `-24%` to `32.3 ms`, `0` preemptions) because `35%` faster prefill prevents chunk stalls.
     - **Mixed / Conditional `A10a` (`performance-mode: interactivity`, `max-num-seqs: 32`)**: Cut `1k-c1` P99 ITL `-47%` (`20.5 → 10.8 ms`) and tied `41.0%` standalone, but stacking `max-num-seqs: 32` with `A1a` diluted `0.10 RPS` goodput back from `44.0% → 41.0%` (`58% → 53%` TPOT pass). **Keep `max-num-seqs: 16` + `A1a` (`lpt=4096`)** as the lean `4× L4` goodput optimum.
     - **Reject `A7` (MTP-2), `B3a` (W8A8), `A2b` (`8192` on `PP=2`), `B3b` (`use-replayssm`)**: `A7` MTP-2 achieved `70.1%` real-text acceptance (`2.40` mean length) and cut solo decode `-14–22%`, but hurt mixed-batch TTFT (`+13.5%` mean) & mean TPOT (`+16.8%`) while costing `611k` KV tokens (`40.0%` @ `0.10 RPS`); `B3a` W8A8 slowed decode with zero prefill gain; `A2b` `8192` on `PP=2` timed out/restarted on `32k-c1` (`f91c41dd`); `B3b` `use-replayssm` is rejected by `v0.36.0` as incompatible with KV offload connectors.
  3. **Iso-GPU Scaling Verdict (4-GPU `C1` & 8-GPU `C2`)**:
     - **At 4 L4 GPUs (`C1`)**: `1× (4× L4 PP=2, TP=2 + A1a)` and `2× (2× L4 TP=2 B4)` trade blows on raw goodput (`57%` vs `58%` @ `0.05 RPS`; `44%` vs `47%` @ `0.10 RPS`), while `4× L4 PP=2, TP=2` delivers **`+7–12 pp` higher TTFT pass (`68–69%` vs `56–62%`)**, **`-38–45%` lower mean TTFT (`6.8–7.0 s` vs `11.0–12.7 s`)**, **`2.3×` higher GPU cache hits**, and **`+20.5%` higher saturated throughput at `0.25 RPS` (`5,876` vs `4,877 tok/s`)**.
     - **At 8 L4 GPUs (`C2`) — Clear Goodput Winner (`2× [4× L4 PP=2, TP=2]`) vs. Lowest-TTFT Single-Node (`1× [8× L4 PP=4, TP=2]`)**:
       - **`2× (4× L4 PP=2, TP=2 + A1a + A10a)`** hits the **study-record `68.0%` goodput at `0.10 RPS`** (`72%` TTFT / `88%` TPOT, `1.02 s` med / `5.63 s` mean TTFT, `34.9 ms` P99 ITL) — beating both iso-GPU **`4× (2× L4 TP=2 B4)` (`58.0%`) by `+10.0 pp`** and **`1× (8× L4 PP=4, TP=2 + A1a)` (`59.0%`) by `+9.0 pp`** — and at `0.25 RPS` delivers `36.0%` goodput vs. `18.0%` on `1× 8× L4` (`7,876` vs `6,019 tok/s` on `4r-2xL4`, `5.4×` faster mean TTFT, `8,573 tok/s` peak @ `0.50 RPS`).
       - **`1× (8× L4 PP=4, TP=2 + A1a)`** (`g2-standard-96`, dual-NUMA `GPU0–3` `PHB` / `GPU4–7` `PHB` / cross-socket `SYS`, **`5.14M` GPU KV cache = `19.60×` @ `262k`**) achieves the **study's lowest TTFT (`2.27 s` @ `32k-c1`, `11.26 s` @ `128k-c1`, `14,108 tok/s` @ `32k-c4`; `76.0%` TTFT pass & first sub-5s `4.00 s` mean TTFT at `0.10 RPS`; `60%` TTFT pass & `6.15 s` mean TTFT / `7,926 tok/s` at `0.25 RPS`)**, but loses joint goodput to `2× 4× L4` (`59%` vs `68%` @ `0.10`, `18%` vs `36%` @ `0.25`) because a single `PP=4` pipeline suffers decode chunk stalls (`76%` / `24%` TPOT pass).
       - **Structural `TP=8` Incompatibility**: Both `TP=8, EP=off` and `TP=8, EP=true` fail model load on `Qwen3.6-35B-A3B-FP8` (`ValueError: Weight input_size_per_partition = 64 is not divisible by weight quantization block_k = 128`, since expert/shared-expert `intermediate_size = 512` gives `512 / 8 = 64 < 128`).
     - **Physical L4 Ceiling & Track F3 Motivation**: Even on `1× 8× L4 PP=4, TP=2` (`11.26 s` @ `128k`), the **`~24%` of uncached prompts above `~60k` tokens** still exceed `5,000 ms` TTFT (`76%` TTFT pass ceiling), while `2× 4× L4 PP=2, TP=2` reaches `72%` TTFT pass / `68%` joint goodput. Reaching ≥ 95% on L4 requires **Track F3 length-tiered TTFT SLOs / routing** or higher-FLOP GPUs once available.
  4. **Blocked Node Pool (`C3` `RTX PRO 6000`)**: `g4-standard-48` (`1× RTX PRO 6000` pool) returned persistent `GCE out of resources` across 3 attempts (skipped).

---

## C1-Micro — `4× L4` Architecture & Track A/B Lever Screening (`stage=micro`)

- **Date**: `2026-12-27`
- **Tags**: `study=qwen3-6-goodput`, `hardware=4xL4`, `stage=micro` (distinct seeds `101, 105, 106, 107`, isolated `warmup=3` on `1k-c1`, `0` on subsequent cells)
- **Temporary Releases** (all `1/1` on dedicated `g2-standard-48` nodes, `0` restarts on valid runs, verified uninstalled via `helm uninstall --wait`):
  - `qwen3-6-c1-4xl4-b4` (`C1-B4`: `TP=4, EP=off`, `2,120` blk @ `576` = `1,195,151` KV tokens)
  - `qwen3-6-c1-4xl4-ep` (`C1-EP`: `TP=4, EP=on`, `2,120` blk @ `576` = `1,195,151` KV tokens)
  - `qwen3-6-c1-pp2tp2` (`C1-A8-PP2TP2`: `PP=2, TP=2, EP=off`, `2,175` blk @ `1088` = **`2,280,652` KV tokens**, `8.70×` @ `262k`)
  - `qwen3-6-c1-4xl4-w8a8` (`C1-B3a-W8A8`: `TP=4` + `VLLM_STRICT_QUANT_SCHEME=1`, `2,124` blk = `1,197,406` KV tokens)
  - `qwen3-6-c1-4xl4-mtp2` (`C1-A7-MTP2`: `TP=4` + MTP-2, `gpu-memory-utilization: 0.92`, `1,630` blk = `907,207` KV tokens; note `0.98` OOM'd during MTP CUDA graph instantiation)
  - `qwen3-6-c1-pp2-mtp2` (`C1-PP2TP2-A7`: `PP=2, TP=2` + MTP-2, `gpu-memory-utilization: 0.92`, `1,630` blk @ `1088` = `1,669,120` KV tokens)
  - `qwen3-6-c1-pp2-a10a` (`C1-PP2TP2-A10a`: `PP=2, TP=2` + `performance-mode: interactivity`, `max-num-seqs: 32`, `2,116` blk = `2,218,786` KV tokens)
  - `qwen3-6-c1-pp2-8k` (`C1-PP2TP2-A2b`: `PP=2, TP=2` + `max-num-batched-tokens: 8192`, `2,171` blk = `2,276,458` KV tokens; `1k-c1` ok, `32k-c1` `f91c41dd` failed with 300s engine timeout + restart → marked `invalid`)
  - `qwen3-6-c1-pp2-replay` (`C1-PP2TP2-B3b`: `use-replayssm: true` rejected at startup by `VllmConfig` validation: `--use-replayssm is incompatible with KV connectors`)

| Variant (`xp`) | GPU KV Cache (`262k`) | `1k-c1` Med TTFT / **TPOT** (Run) | `32k-c1` Med TTFT / **TPOT** (Run) | `32k-c4` Med TTFT / **TPOT** / tok/s (Run) | `128k-c1` Med TTFT / **TPOT** / tok/s (Run) | Verdict |
| --- | ---: | --- | --- | --- | --- | --- |
| **`C1-B4`** (`TP=4, EP=off`) | `1,195k` (`4.56×`) | `212 ms` / **`8.01 ms`** (`edf4dbfc`) | `5.44 s` / `9.40 ms` (`4c43eb99`) | `12.91 s` / `81.1 ms` / `5,643` (`355e993b`) | `26.59 s` / `13.14 ms` / `4,636` (`0013fa1c`) | PCIe `PYNCCL` bottleneck |
| **`C1-EP`** (`TP=4, EP=on`) | `1,195k` (`4.56×`) | `214 ms` / `8.93 ms` (`5791fe2a`) | `5.20 s` / `10.29 ms` (`b5e566d2`) | `12.33 s` / `79.4 ms` / `5,838` (`ce5dfd84`) | `25.65 s` / `14.33 ms` / `4,776` (`73dc4ca1`) | Wider `N=512` prefill, slower decode; ties `30%` prod |
| **`C1-A8-PP2TP2`** (`PP=2, TP=2`) | **`2,281k` (`8.70×`)** | `234 ms` / `10.23 ms` (`e17e168d`) | **`3.53 s` (`100%`)** / `11.6 ms` (`f2e95173`) | **`8.11 s`** / **`57.9 ms`** / **`8,470`** (`35739628`) | **`18.84 s`** / `15.59 ms` / **`6,303`** (`9629ca6c`) | **Adopt** (`-35%` 32k TTFT, `+50%` c4 tok/s, `1.91×` KV) |
| **`C1-B3a-W8A8`** (`TP=4` W8A8) | `1,197k` (`4.57×`) | `238 ms` / `9.64 ms` (`9caf1d5f`) | `5.41 s` / `11.01 ms` (`1f3e8123`) | `12.51 s` / `83.9 ms` / `5,653` (`9eb9dbd4`) | `26.48 s` / `15.13 ms` / `4,620` (`c63b8ee2`) | **Reject** (no prefill gain, slower decode) |
| **`C1-A7-MTP2`** (`TP=4` MTP-2) | `907k` (`3.46×`) | `228 ms` / `8.18 ms` (`e4bc4e0c`) | `5.76 s` / **`8.16 ms`** (`0e497a0c`) | `10.58 s` / `95.5 ms` / `5,468` (`27a2a6d0`) | `28.07 s` / **`11.59 ms`** / `4,441` (`266e9e7b`) | **Reject** (`49.2%` accept; `+5.6%` prefill & `c4` TPOT penalty) |
| **`C1-PP2TP2-A7`** (`PP2` MTP-2) | `1,669k` (`6.37×`) | `242 ms` / `9.70 ms` (`dc15e81b`) | `3.68 s` / `9.97 ms` (`bbadfa9c`) | **`7.00 s`** / `60.8 ms` / `8,309` (`ba706e2c`) | `20.37 s` / `12.12 ms` / `5,988` (`946346a0`) | Stage 2 tested (`61.8%` micro / `70.1%` prod accept → **Reject**) |
| **`C1-PP2TP2-A10a`** (`interactivity`, `seqs=32`) | `2,219k` (`8.46×`) | `232 ms` / `10.23 ms` (`5ff7b186`) | **`3.50 s` (`100%`)** / `11.6 ms` (`6ce8c039`) | `8.06 s` / **`57.9 ms`** / **`8,497`** (`d5cbc341`) | **`18.69 s`** / `15.60 ms` / **`6,347`** (`b1357074`) | `-47%` `1k-c1` P99 ITL (`10.8 ms`); Stage 2 tested |
| **`C1-PP2TP2-A2b`** (`batched=8192`) | `2,276k` (`8.68×`) | `230 ms` / `10.23 ms` (`4ddd81db`) | *Timeout / 500* (`f91c41dd` invalid) | — | — | **Reject** (unstable on `PP=2` @ `0.98`) |

---

## C1 — Iso-GPU 4-L4 Compute Comparison (`1× [4× L4]` vs. `2× [2× L4]`)

- **Date**: `2026-12-27`
- **Tags**: `study=qwen3-6-goodput`, `stage=prod`, `hardware=2r-2xL4` vs. `4xL4`
- **Temporary Releases** (all pinned to exact 4 total L4 GPUs, cold-cycled between RPS steps to verify `0.0%` CPU KV cache residency, `0` restarts, verified uninstalled via `helm uninstall --wait`):
  - **`qwen3-6-c1-2r2xl4`** (`2× [2× L4 TP=2 B4]`, `2/2` fixed replicas on 2× `g2-standard-24`, `291.5k` GPU KV + `32 GiB` CPU offload per pod; verified ~50/50 load balancing: `51 vs 52` @ `0.05`, `52 vs 51` @ `0.10`, `51 vs 52` @ `0.25 RPS`).
  - **`qwen3-6-c1-4xl4-b4`** (`1× [4× L4 TP=4, EP=off]`), **`qwen3-6-c1-4xl4-ep`** (`1× [4× L4 TP=4, EP=on]`), **`qwen3-6-c1-pp2tp2`** (`1× [4× L4 PP=2, TP=2]`), **`qwen3-6-c1-pp2-mtp2`** (`+A7`), **`qwen3-6-c1-pp2-a1a`** (`+A1a lpt=4096`), **`qwen3-6-c1-pp2-a10a`** (`+A10a interactivity, seqs=32`), and **`qwen3-6-c1-champ`** (`PP=2, TP=2 + A1a + A10a`).
- **Config Delta for `4× L4` Best (`C1-PP2TP2-A1a`, `44.0%` @ `0.10 RPS`)** on top of frozen `v0.36.0` **B4**:
  ```yaml
  deployment:
    resources:
      limits:
        nvidia.com/gpu: 4
    nodeSelector:
      cloud.google.com/gke-nodepool: <4x-l4-node-pool>
    vllmConfig:
      tensor-parallel-size: 2
      pipeline-parallel-size: 2
      long-prefill-token-threshold: 4096
  ```
- **Calibrated Stage 2 Sweep (`num_prefixes=3`, `n=100`, isolated warmup, cold GPU + CPU KV cache per step)**:
  - **`0.05 RPS` (4 L4s)**:
    - `C1-2r-B4` (`2× 2× L4`) `fb90af1e`: **`58.0%`** goodput (`62%` TTFT / **`91%` TPOT**), `1.36 / 10.96 / 42.63 s` TTFT, `13.59 / 27.80 / 100.3 ms` TPOT, `42.7 ms` P99 ITL, `23.76 s` mean E2EL, `2.41%` cache hits.
    - `C1-champ` (`1× 4× L4 PP2+A1a+A10a`) `c8f05e06`: `57.0%` goodput (**`69%` TTFT `+7 pp`** / `80%` TPOT), `1.39 /` **`6.83` / `29.87 s` TTFT (`-37.6%` mean)**, `16.28 / 48.33 / 191.7 ms` TPOT, `22.13 s` mean E2EL, **`5.53%` pure GPU cache hits (`2.3×`)**, `0` preemptions.
  - **`0.10 RPS` (4 L4s — full OFAT & topology comparison)**:
    - `C1-2r-B4` (`2× 2× L4`) `3cfd75d9`: **`47.0%`** goodput (`56%` TTFT / **`75%` TPOT**), `2.46 / 12.72 / 61.66 s` TTFT, `17.37 / 64.70 ms` TPOT, `29.80 s` mean E2EL, `4.84%` cache hits.
    - `C1-B4` (`1× 4× L4 TP=4, EP=off`) `c40a316f`: `30.0%` goodput (`44%` TTFT / `44%` TPOT), `7.22 / 13.40 / 55.67 s` TTFT, `56.43 / 172.9 ms` TPOT, `62.32 s` mean E2EL, `5.88%` GPU hits.
    - `C1-EP` (`1× 4× L4 TP=4, EP=on`) `1b31a446`: `30.0%` goodput (`45%` TTFT / `39%` TPOT), `6.84 / 12.39 / 52.50 s` TTFT, `55.25 / 163.0 ms` TPOT, `60.93 s` mean E2EL, `5.88%` GPU hits.
    - `C1-A8-PP2TP2` (`1× 4× L4 PP=2, TP=2`) `a5bdc2d2`: `41.0%` goodput (**`+11 pp` vs `TP=4`**, **`68%` TTFT** / `52%` TPOT), **`1.55 / 7.10 / 33.08 s` TTFT**, `29.00 / 78.5 ms` TPOT, `8.39%` pure GPU hits.
    - **`C1-PP2TP2-A1a`** (`+ lpt=4096`) `4632780a`: **`44.0%`** goodput (**`+3 pp` vs `PP2TP2`, `+14 pp` vs `TP=4`**; **`68%` TTFT** / `58%` TPOT), **`1.48 / 6.96 / 33.00 s` TTFT**, **`27.47 / 76.9 ms` TPOT**, **`32.33 ms` P95 ITL (`-24%`)**, `34.32 s` mean E2EL, `8.39%` pure GPU hits, `0` preemptions.
    - `C1-PP2TP2-A10a` (`+ interactivity, seqs=32`) `63697db8`: `41.0%` goodput (`68%` TTFT / `54%` TPOT), `1.55 / 7.00 / 33.06 s` TTFT, `15.65 ms` med ITL.
    - `C1-PP2TP2-A7` (`+ MTP-2`, `70.1%` accept / `2.40` len) `973c6caf`: `40.0%` goodput (`64%` TTFT / `55%` TPOT), `2.25 / 8.06 / 38.37 s` TTFT (`+13.5%` slower mean), `29.39 / 91.7 ms` TPOT.
    - `C1-PP2-A1a-A10a` (`C1-champ`) `b4925c7d`: `41.0%` goodput (`68%` TTFT / `53%` TPOT), `1.54 / 7.03 / 33.18 s` TTFT, `37.37 ms` P95 ITL (`max-num-seqs: 32` slightly diluted `A1a`).
  - **`0.25 RPS` (4 L4s — saturation)**:
    - `C1-2r-B4` (`2× 2× L4`) `9ab7d144`: `11.0%` goodput (`19%` TTFT / `27%` TPOT), `57.78 / 106.81 / 270.50 s` TTFT, `4,877` tot / `100.5` out tok/s (`2` preemptions).
    - `C1-champ` (`1× 4× L4 PP2+A1a+A10a`) `02f5e950`: `3.0%` goodput (`8%` TTFT / `5%` TPOT), **`47.98 / 47.43 / 82.11 s` TTFT (`-55.6%` mean, `-69.6%` P95)**, **`5,876` tot / `121.1` out tok/s (`+20.5%` throughput)**, **`13.53%` cache hits** (`0` preemptions).
- **Verdict**: **Adopt `PP=2, TP=2` + `A1a` (`long-prefill-token-threshold: 4096`) on `4× L4`** (and reject naive `TP=4` on PCIe `PHB` L4 nodes). Single-node `4× L4 PP=2, TP=2` dramatically beats `2× (2× L4)` on TTFT pass (`+7–12 pp`), mean/P95 TTFT (`-38–70%`), cache hits (`2.3×`), and peak throughput (`+20.5%`), while `2× (2× L4)` retains a slight decode-isolation edge at 4 total GPUs (`+1–3 pp` goodput) — an edge that **flips decisively in favor of `4× L4 PP=2, TP=2` at 8 GPUs (`C2`)**.

---

## C2 — Iso-GPU 8-L4 Compute Comparison (`1× [8× L4]` vs. `2× [4× L4]` vs. `4× [2× L4]`)

- **Date**: `2026-12-27`
- **Tags**: `study=qwen3-6-goodput`, `stage=micro` & `stage=prod`, `hardware=8xL4` vs. `2r-4xL4` vs. `4r-2xL4`
- **Temporary Releases** (all pinned to exact 8 total L4 GPUs, cold-cycled between RPS steps, `0` restarts on valid runs, verified uninstalled via `helm uninstall --wait`):
  - **`qwen3-6-c2-8xl4-pp4tp2`** (`1× [8× L4 PP=4, TP=2 + B4 + A1a]`, `1/1` on `g2-standard-96`, dual-NUMA `GPU0–3` `PHB` NUMA 0 / `GPU4–7` `PHB` NUMA 1 / `SYS` cross-socket; `3.96–4.87 GiB/GPU` weights, `15.25 GiB/GPU` KV = **`4,900` blocks @ `1088` = `5,138,022` GPU KV tokens, `19.60×` @ `262k`**).
  - **`qwen3-6-c2-8xl4-tp8`** (`1× [8× L4 TP=8]`, tested both `EP=off` and `EP=true`): Both **structurally failed model load** with `ValueError: Weight input_size_per_partition = 64 is not divisible by weight quantization block_k = 128` (`512 / 8 = 64 < 128` on routed experts and `shared_expert`).
  - **`qwen3-6-c2-2r4xl4`** (`2× [4× L4 PP=2, TP=2 + A1a + A10a]`, `2/2` fixed replicas on 2× `g2-standard-48`, `2.22M` GPU KV/pod = `4.44M` total GPU KV; balanced `51 vs 52` @ `0.10`, `50 vs 53` @ `0.25`, `51 vs 52` @ `0.50 RPS`).
  - **`qwen3-6-c2-4r2xl4`** (`4× [2× L4 TP=2 B4]`, `4/4` fixed replicas on 4× `g2-standard-24`, `291.5k` GPU KV/pod; balanced `24/26/27/26` @ `0.10`, `25/27/26/25` @ `0.25 RPS`).
- **Stage 1 Micro-Sweep (`1× [8× L4 PP=4, TP=2 + B4 + A1a]`, distinct seeds `101, 105, 106, 107`)**:
  - `1k-c1` `6e06d0b9`: `235.5 ms` med TTFT, `11.76 ms` med TPOT (`85.0 tok/s`), `15.0 ms` P99 ITL, `673 tok/s`.
  - `32k-c1` `ba0dffcb`: **`2.27 s` med TTFT (`100%` pass, `2.64×` vs `2× L4`)**, `11.99 ms` med TPOT, `8,675 tok/s`.
  - `32k-c4` `e896adde`: **`4.73 s` med TTFT (`< 5 s` even at `c=4`!)**, `35.84 ms` med TPOT, **`14,108 tok/s` (`2.80×` vs `2× L4`)**.
  - `128k-c1` `1c70bcf4`: **`11.26 s` med TTFT (`3.05×` vs `2× L4`, `-40.2%` vs `4× L4 PP2`)**, `15.62 ms` med TPOT, **`9,910 tok/s`**.
- **Calibrated Stage 2 Sweep (`num_prefixes=3`, `n=100`, isolated warmup, cold GPU + CPU KV cache per step)**:
  - **`0.10 RPS` (8 L4s)**:
    - **`C2-2r-4xL4`** (`2× 4× L4 PP2`) `e1d532ef`: **`68.0%` study-record goodput (`+9–10 pp`)**, `72%` TTFT / **`88%` TPOT**, **`1.02` / `5.63` / `24.57 s` TTFT**, `14.57 / 43.65 /` **`87.97 ms` TPOT**, `11.93 / 23.16 / 34.89 ms` ITL, **`18.69 s` mean E2EL**, `3.56%` pure GPU hits, `0` preemptions.
    - **`C2-8xL4-PP4TP2`** (`1× 8× L4 PP4TP2`) `507ed8c1`: `59.0%` goodput (**`76%` study-record TTFT pass** / `76%` TPOT), **`1.12` / `4.00` / `18.51 s` TTFT (first sub-5s mean TTFT!)**, `19.22 / 44.46 / 153.13 ms` TPOT, `21.96 s` mean E2EL, **`8.49%` pure GPU hits (`0` CPU hits)**, `0` preemptions.
    - `C2-4r-2xL4` (`4× 2× L4 B4`) `550a8a41`: `58.0%` goodput (`59%` TTFT / `90%` TPOT), `2.29 / 13.27 / 45.77 s` TTFT (`155.4 s` P99), `13.16 / 45.61 / 283.53 ms` TPOT, `24.66 s` mean E2EL, `1.23%` cache hits (4-way cache sharding).
  - **`0.25 RPS` (8 L4s)**:
    - **`C2-2r-4xL4`** (`2× 4× L4 PP2`) `cde4d754`: `36.0%` goodput (`58%` TTFT / `55%` TPOT), `3.51 / 7.87 / 28.26 s` TTFT, `31.84 /` **`82.43` / `319.69 ms` TPOT**, **`43.22 s` mean E2EL**, `7,876` tot / `162.2` out tok/s, `6.23%` pure GPU hits, `0` preemptions.
    - **`C2-8xL4-PP4TP2`** (`1× 8× L4 PP4TP2`) `2b2915e5`: `18.0%` goodput (**`60%` TTFT** / `24%` TPOT), **`2.70` / `6.15` / `19.42 s` TTFT (fastest 8-L4 TTFT)**, `63.11 / 103.39 / 367.38 ms` TPOT, `53.95 s` mean E2EL, **`7,926` tot / `163.3` out tok/s**, **`13.69%` pure GPU hits**, `0` preemptions.
    - `C2-4r-2xL4` (`4× 2× L4 B4`) `7a489abf`: `41.0%` goodput (`49%` TTFT / `65%` TPOT — 2 of 4 pods drew light prompt slices `388k–555k` while the 2 heavier pods `1.07M–1.41M` saturated severely to `42.26 s` mean / `189.57 s` P95 TTFT, `70.05 s` mean E2EL), `6,019` tot / `124.0` out tok/s, `3.77%` cache hits.
  - **`0.50 RPS` (8 L4s — peak stress near historical `0.552 RPS` mean)**:
    - **`C2-2r-4xL4`** (`2× 4× L4 PP2`) `928b35b8`: `8.0%` goodput (`24%` TTFT / `13%` TPOT), `100/100` completed (`0` timeouts, `0` preemptions), `27.36 / 37.81 / 99.36 s` TTFT (still lower mean & half the P95 TTFT of `4r-2xL4` at `0.25 RPS`), **`8,573` tot / `176.6` out tok/s**, `5.95%` pure GPU hits.
- **Verdict**: **Adopt `2× (4× L4 PP=2, TP=2 + A1a)` over both `4× (2× L4 TP=2)` and `1× (8× L4 PP=4, TP=2)`** at 8 L4 GPUs — wins joint goodput at `0.10 RPS` (**`68.0%` study record**, `+9 pp` over `1× 8× L4` and `+10 pp` over `4× 2× L4`) and avoids `1× 8× L4`'s single-pipeline decode stalls at `0.25 RPS` (`36%` vs `18%`). Reserve **`1× (8× L4 PP=4, TP=2)`** strictly for ultra-low-RPS (`≤ 0.05 RPS`) long-context (`64k–262k`) specialist tiers where raw single-request TTFT (`11.26 s` @ `128k`, `4.00 s` mean) is prioritized over concurrent decode isolation.

---

## C3 — `1× RTX PRO 6000` (`g4-standard-48`) *(Skipped — GCE Stockout)*

- **Date**: `2026-12-27`
- **Status**: **Skipped (GCE out of resources)** — `g4-standard-48` (`1× RTX PRO 6000` pool) failed scale-up across 3 attempts (`qwen3-6-c3-rtx6000` uninstalled cleanly; skipped).
