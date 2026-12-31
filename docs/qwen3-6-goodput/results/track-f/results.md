# Track F — Context-Length-Aware & Prefix-Aware Routing (`llm-d` v0.9.0)

Back to [Results Index](../README.md) · [Study Hub](../../README.md) · [Roadmap](../../roadmap.md) · [Methodology & MLflow](../../methodology-and-mlflow.md)

## Final Verdict — Adopt **`F3b`** (`2× [2× L4]` short + `1× [4× L4]` long, `enableFiltering: false`) (`2026-12-29`)

> **Verdict: Track F complete — new all-time study records at both `0.10 RPS` (`70.0%`) and `0.25 RPS` (`62.0%`, `+26.0 pp` vs. Track C2 round-robin `36.0%`).** Adopt **`F3b`** (`llm-d` v0.9.0 `context-length-aware` soft tiering with `enableFiltering: false`, `weight: 5`, plus `prefix-cache-scorer: 3, queue-scorer: 2, kv-cache-utilization-scorer: 2, no-hit-lru-scorer: 2`) on `2× [2× L4 TP=2 B4]` (`0-32768`) + `1× [4× L4 PP=2, TP=2 + B4 + A1a]` (`32769-1048576`).

### Key Insights

1. **The workload is sharply bimodal — input tokens and output tokens live in opposite tiers**:
   - **`SHORT ≤ 32k` (`70/100` requests)**: holds **`75.3%` of all output tokens** (`54.1k / 71.8k`) but only **`5.5–6.1%` of all input tokens** (`189k–207k / 3.42M`).
   - **`LONG > 32k` (`30/100` requests)**: holds **`93.9–94.5%` of all input tokens** (`3.21M–3.23M / 3.42M`) but only **`24.7%` of all output tokens** (`17.7k / 71.8k`).
   - In colocated round-robin pools (Track C2) and un-tiered EPP pools (**F4a/F4b**), the `30%` long prompts' prefill chunks stalled concurrent short-prompt decoding — capping `SHORT ≤ 32k` TPOT pass at **`84.3–85.7%` (`0.10 RPS`)** and **`45.7–51.4%` (`0.25 RPS`)**.
2. **Hard vs. soft context-length tiering (**F3a** vs. **F3b** vs. **F3c**)**:
   - Separating `≤ 32k` from `> 32k` immediately lifted **`SHORT ≤ 32k`** to **`100.0%` TTFT pass / `90.0–94.3%` goodput at `0.10 RPS`** and **`85.7–88.6%` goodput at `0.25 RPS`**.
   - **Why `2× [2× L4]` (`F3a`/`F3b`) beat `1× [4× L4]` (`F3c`) for the short tier at equal 8-L4 compute**: `2× L4` (`PP=1`) delivers lower solo decode latency (`11.4 ms` vs `14.2 ms` on `PP=2`) and isolates concurrent short prompts across 2 independent pods (`F3a` `69% / 62%` vs `F3c` `67% / 60%`, median TTFT `769–813 ms` vs `838–868 ms`).
   - **Why soft spillover (`F3b`, `enableFiltering: false`) decisively won**:
     - At `0.10 RPS`, `F3b` hit **`70.0%` goodput** (**all-time study record**), **`718.0 ms` median TTFT**, **`11.36 ms` median ITL**, **`94.3%` goodput on `SHORT ≤ 32k`** (`100%` TTFT / `94.3%` TPOT), and cut P95 TPOT **`-39.3%`** (`234.4 → 142.3 ms`) vs `F3a` by spilling `~93k` tokens onto the idle short pods.
     - At `0.25 RPS`, `F3b` tied the **`62.0%` record** (`+26.0 pp` vs `C2` `36.0%`, `+24.0 pp` vs `F4a` `38.0%`) while spilling **`~355k` input tokens** (`long` dropped `3.23M → 2.87M`, `37 → 33` reqs), slashing **mean TTFT `-43.6%`** (`16.19 → 9.13 s`), **P95 TTFT `-41.4%`** (`61.96 → 36.31 s`), **mean TPOT `-40.5%`** (`224.6 → 133.7 ms`), **P95 ITL `-63.8%`** (`107.7 → 39.0 ms`), **mean E2EL `-29.4%`** (`56.86 → 40.17 s` — **lower than C2's `43.22 s`**), and lifting total throughput **`+9.3%`** (`6,691 → 7,312 tok/s`).
3. **Un-tiered prefix/load-aware routing (**F4a** vs. **F4b** on `2× [4× L4]`)**:
   - **`F4a` (`prefix:3, queue:2, kv:2, lru:2`)** doubled pure GPU prefix-cache hits vs. Track C2 round-robin (**`3.56% → 8.49%` (`2.38×`)** at `0.10 RPS`; **`6.23% → 13.09%` (`2.10×`)** at `0.25 RPS`).
   - At `0.10 RPS` (light load, `waiting=0` ties), `prefix:3` created a **`2.63×` token skew** (`2.48M` vs `940k`), trading TPOT pass (`88% → 83%`, `62.0%` vs C2 `68.0%`). **`F4b` (`queue:4, prefix:1`)** eased skew to `2.43×` and nudged `0.10 RPS` up to `63.0%` (`86%` TPOT, `8.20%` hits).
   - At **`0.25 RPS` (under queue pressure)**, **`F4a` beat both C2 and F4b**: **`38.0%` goodput** (`+2.0 pp` vs C2 `36.0%`, `+6.0 pp` vs F4b `32.0%`), **`70.0%` TTFT pass (`+12.0 pp` vs C2)**, **`1.45 s` med TTFT (`-58.8%`)**, **`1.14×` skew** (`1.82M` vs `1.60M`), and **`8,070 tok/s`**. `F4b`'s heavier `queue:4` weight oscillated requests across pods (`1.32×` skew, `12.58%` hits, `591.5 ms` P95 TPOT). Keep **`prefix:3, queue:2`** as the EPP scorer default.
4. **Remaining gap to `≥ 95%` strict `5 s` goodput**:
   - `F3b` already reaches **`94.3%` (`0.10 RPS`) / `88.6%` (`0.25 RPS`)** on `SHORT ≤ 32k` prompts (`70%` of traffic).
   - **`LONG > 32k` (`30%` of traffic, `94%` of input tokens)** remains physically capped by L4 prefill throughput (`13.3%` @ `0.10 RPS`, `0.0%` @ `0.25 RPS`). Reaching ≥ 95% overall requires **length-tiered TTFT SLOs**, **scaling the `4× L4` long pool**, or **higher-FLOP GPUs** (`RTX PRO 6000` / `H100` / `H200` when available).

---

## Complete Track F Results Table (All `8 L4s` Iso-GPU, `n=100`, `num_prefixes=3`, `vllm/vllm-openai:v0.36.0`)

| XP | Topology & EPP Config | RPS | Goodput (`SHORT ≤32k` / `LONG >32k`) | TTFT Pass / TPOT Pass | TTFT Med / Mean / P95 | TPOT Med / Mean / P95 | ITL Med / P95 / P99 | Total tok/s | GPU Cache Hits | MLflow Run |
| :---: | --- | :---: | :---: | :---: | --- | --- | --- | ---: | ---: | --- |
| **Ref C2** | `2× [4× L4 PP2+A1a+A10a]`, Envoy RR | `0.10` | `68.0%` | `72%` / **`88%`** | `1.02` / `5.63` / `24.57 s` | `14.57` / `43.65` / **`87.97 ms`** | `11.93` / **`23.16`** / **`34.89 ms`** | `3,408` | `3.56%` | `e1d532ef` |
| **F4a** | `2× [4× L4 PP2+A1a]`, `prefix:3, q:2` | `0.10` | `62.0%` (`81.4%` / `16.7%`) | `73%` / `83%` | `1.20` / `5.23` / `23.66 s` | `14.28` / `29.03` / `97.52 ms` | `13.47` / `29.70` / `58.89 ms` | `3,411` | **`8.49%`** | `09597588` |
| **F4b** | `2× [4× L4 PP2+A1a]`, `q:4, prefix:1` | `0.10` | `63.0%` (`82.9%` / `16.7%`) | `73%` / `86%` | `1.22` / **`5.21`** / **`23.65 s`** | `14.27` / **`27.86`** / `93.82 ms` | `13.60` / `28.65` / `54.16 ms` | `3,411` | `8.20%` | `153795f2` |
| **F3c** | `1× 4L4` short + `1× 4L4` long (**hard**) | `0.10` | `67.0%` (`90.0%` / `13.3%`) | **`74%`** / `81%` | `0.84` / `5.67` / `26.40 s` | `14.20` / `48.80` / `235.06 ms` | `13.31` / `27.81` / `58.65 ms` | `3,416` | `7.15%` | `41418b16` |
| **F3a** | `2× 2L4` short + `1× 4L4` long (**hard**) | `0.10` | `69.0%` (`92.9%` / `13.3%`) | **`74%`** / `83%` | `0.81` / `5.65` / `26.34 s` | **`11.44`** / `47.26` / `234.38 ms` | `11.45` / **`27.66`** / `73.19 ms` | `3,415` | `7.15%` | `b03c3093` |
| **F3b** | **`2× 2L4` short + `1× 4L4` long (soft)** | `0.10` | **`70.0%`** (**`94.3%`** / `13.3%`) | **`74%`** / `85%` | **`0.72`** / `5.49` / `24.38 s` | `12.32` / `40.70` / `142.27 ms` | **`11.36`** / **`27.65`** / `61.85 ms` | **`3,416`** | `7.15%` | `6728f989` |
| **Ref C2** | `2× [4× L4 PP2+A1a+A10a]`, Envoy RR | `0.25` | `36.0%` | `58%` / `55%` | `3.51` / `7.87` / `28.26 s` | `31.84` / `82.43` / `319.69 ms` | `22.35` / `48.18` / **`963.38 ms`** | `7,876` | `6.23%` | `cde4d754` |
| **F4a** | `2× [4× L4 PP2+A1a]`, `prefix:3, q:2` | `0.25` | `38.0%` (`51.4%` / **`6.7%`**) | **`70%`** / `50%` | `1.45` / **`6.01`** / **`24.44 s`** | `33.47` / **`82.28`** / **`214.69 ms`** | `19.32` / `41.00` / `974.59 ms` | `8,070` | **`13.09%`** | `99190b7e` |
| **F4b** | `2× [4× L4 PP2+A1a]`, `q:4, prefix:1` | `0.25` | `32.0%` (`44.3%` / `3.3%`) | `67%` / `43%` | `1.22` / `6.24` / `24.48 s` | `36.14` / `107.30` / `591.47 ms` | `19.86` / `49.32` / `999.82 ms` | **`8,082`** | `12.58%` | `76e5dfba` |
| **F3c** | `1× 4L4` short + `1× 4L4` long (**hard**) | `0.25` | `60.0%` (`85.7%` / `0.0%`) | `63%` / `62%` | `0.87` / `16.34` / `62.21 s` | `18.71` / `226.82` / `936.38 ms` | `15.59` / `183.42` / `1,119.93 ms` | `6,681` | `11.59%` | `d888e1fa` |
| **F3a** | `2× 2L4` short + `1× 4L4` long (**hard**) | `0.25` | **`62.0%`** (**`88.6%`** / `0.0%`) | `63%` / `63%` | **`0.77`** / `16.19` / `61.96 s` | **`15.10`** / `224.56` / `935.57 ms` | **`13.85`** / `107.65` / `1,135.03 ms` | `6,691` | `11.59%` | `631003cf` |
| **F3b** | **`2× 2L4` short + `1× 4L4` long (soft)** | `0.25` | **`62.0%`** (**`88.6%`** / `0.0%`) | `67%` / **`68%`** | `1.05` / `9.13` / `36.31 s` | `15.68` / `133.72` / `731.10 ms` | `15.14` / **`38.96`** / `1,023.88 ms` | `7,312` | `9.17%` | `b8cd9258` |

*(Smoke verification: `3ad1b94c` `F4a-smoke`, `2/2` ok, `100%` goodput, `10.13 ms` TPOT. Zero failed requests, zero pod restarts, and zero preemptions across all 10 Stage 2 Track F runs. Every pod was cold-cycled `0 → N` to `kv_offload_cpu_cache_resident_perc == 0.0` before each run.)*

---

## Per-Pod Routing, Load Skew & Cache Distribution

| Run | RPS | Pod / Tier | Reqs | Input Tokens | Output Tokens | GPU Cache Hits | CPU Cache Resident |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| **F4a** | `0.10` | `rds5h` (`4× L4`) | `44` | `940k` (`27.5%`) | `31.8k` | `46,272` (`4.92%`) | `58.8%` |
| **F4a** | `0.10` | `xdmgr` (`4× L4`) | `59` | `2.48M` (`72.5%`) | `40.1k` | `243,712` (`9.84%`) | `100.0%` |
| **F4a** | `0.25` | `2rkqs` (`4× L4`) | `46` | `1.82M` (`53.2%`) | `27.8k` | `256,896` (`14.15%`) | `94.8%` |
| **F4a** | `0.25` | `4hgv7` (`4× L4`) | `57` | `1.60M` (`46.8%`) | `44.1k` | `190,144` (`11.88%`) | `88.3%` |
| **F4b** | `0.10` | `gxph6` (`4× L4`) | `46` | `997k` (`29.2%`) | `33.7k` | `47,360` (`4.75%`) | `62.4%` |
| **F4b** | `0.10` | `pshnz` (`4× L4`) | `57` | `2.42M` (`70.8%`) | `38.2k` | `232,832` (`9.62%`) | `100.0%` |
| **F4b** | `0.25` | `vw529` (`4× L4`) | `55` | `1.48M` (`43.2%`) | `43.8k` | `110,976` (`7.52%`) | `87.0%` |
| **F4b** | `0.25` | `z5xdk` (`4× L4`) | `48` | `1.94M` (`56.8%`) | `28.1k` | `318,848` (`16.43%`) | `96.8%` |
| **F3c** | `0.10` | `bjp8p` (`4× L4`, `0-32k`) | `67` | `207k` (`6.1%`) | `54.1k` (`75.3%`) | `15,808` | `25.9%` |
| **F3c** | `0.10` | `ks9sk` (`4× L4`, `32k+`) | `36` | `3.21M` (`93.9%`) | `17.7k` (`24.7%`) | `228,480` | `100.0%` |
| **F3c** | `0.25` | `htphj` (`4× L4`, `0-32k`) | `66` | `189k` (`5.5%`) | `54.1k` (`75.3%`) | `21,504` | `24.7%` |
| **F3c** | `0.25` | `xfmqz` (`4× L4`, `32k+`) | `37` | `3.23M` (`94.5%`) | `17.8k` (`24.7%`) | `374,400` | `100.0%` |
| **F3a** | `0.10` | `t6d9m` + `vsb92` (`2× 2L4`, `0-32k`) | `33+34` | `131k+76k` (`6.1%`) | `27.0k+27.1k` (`75.3%`) | `8,704+7,104` | `14.4% / 11.5%` |
| **F3a** | `0.10` | `lr28c` (`4× L4`, `32k+`) | `36` | `3.21M` (`93.9%`) | `17.7k` (`24.7%`) | `228,480` | `100.0%` |
| **F3a** | `0.25` | `4bxxb` + `5lwxl` (`2× 2L4`, `0-32k`) | `29+37` | `72k+117k` (`5.5%`) | `22.6k+31.5k` (`75.3%`) | `2,176+19,328` | `10.1% / 14.6%` |
| **F3a** | `0.25` | `7qnwt` (`4× L4`, `32k+`) | `37` | `3.23M` (`94.5%`) | `17.8k` (`24.7%`) | `374,400` | `100.0%` |
| **F3b** | `0.10` | `869zq` + `dfbbd` (`2× 2L4`, soft `0-32k`) | `39+29` | `144k+156k` (`8.8%`) | `31.3k+22.8k` (`75.3%`) | `10,880+4,928` | `16.3% / 15.4%` |
| **F3b** | `0.10` | `v85p9` (`4× L4`, soft `32k+`) | `35` | `3.12M` (`91.2%`) | `17.7k` (`24.7%`) | `228,480` | `100.0%` |
| **F3b** | `0.25` | `6mp9d` + `jhbsl` (`2× 2L4`, soft `0-32k`) | `35+35` | `433k+111k` (`15.9%`) | `21.0k+34.2k` (`75.3%`) | `13,056+21,504` | `32.2% / 13.9%` |
| **F3b** | `0.25` | `ncbll` (`4× L4`, soft `32k+`) | `33` | `2.87M` (`84.1%`) | `16.7k` (`24.7%`) | `278,656` | `100.0%` |

*(Request counts include 3 isolated runner-managed warmup prompts distributed across pods.)*

---

## Cleanup Verification

All temporary Helm releases (`qwen-f4-gie`, `qwen-f4-4xl4`, `qwen-f3c-gie`, `qwen-f3c-short`, `qwen-f3c-long`, `qwen-f3-gie`, `qwen-f3-short`, `qwen-f3-long`) were uninstalled via `helm uninstall --wait` immediately after their final benchmark, and temporary overlay files in `/tmp/track-f` were removed.
