# Experiment Results Index & Cross-Track MLflow Registry

Back to [Study Hub](../README.md) · See also [Baseline Diagnosis](../baseline-diagnosis.md) · [Roadmap](../roadmap.md) · [Methodology & MLflow](../methodology-and-mlflow.md)

- **MLflow Experiment**: `vllm-benchmark`
- **Last Synced**: `2026-12-29`

---

## Results Subfolders

| Folder | Scope | Contents |
| --- | --- | --- |
| [track-a/](track-a/results.md) | **Track A** — vLLM `0.21.0` software tuning on `2× L4` *(Done)* | [results.md](track-a/results.md) (Baseline, `A1`–`A10`, `A4-A6`, `A4-A6-A10b`; A6 L4 Triton JSONs archived as MLflow artifacts `l4_triton_configs/`) |
| [track-b/](track-b/results.md) | **Track B** — vLLM engine upgrade to `v0.36.0` (`2× L4`) *(Done)* | [results.md](track-b/results.md) (`B1`–`B4`: parity, `B2a` CPU KV offload & `B2b` `prefix-match-unit: 64`, `B3a`–`B3d` VRAM/kernel checks, `B4` champion freeze) |
| [track-c/](track-c/results.md) | **Track C** — GPU scaling & iso-GPU comparisons (`4× L4`, `8× L4`, `8-GPU` iso-compute) *(Done)* | [results.md](track-c/results.md) (`C1`–`C3`: `4× L4` `PP=2, TP=2` & `8× L4` `PP=4, TP=2` breakthroughs, `TP=8` `block_k=128` audit, iso-GPU `4-L4` & `8-L4` ladders on frozen `v0.36.0`) |
| [track-d/](track-d/results.md) | **Track D** — vLLM-native Data Parallelism (`--data-parallel-size`) on `4× L4` & `8× L4` *(Done)* | [results.md](track-d/results.md) (`D1`–`D3`: `DP=2, TP=2`, `DP=2, PP=2, TP=2`, `DP=4, TP=2` with `EP=off`/`EP=true` on frozen `v0.36.0`; all rejected due to lockstep MoE DP waves & PCIe/NUMA `AllGather+ReduceScatter` stalls) |
| [track-e/](track-e/results.md) | **Track E** — Native disaggregated prefill/decode *(Done — Non-viable on PCIe L4s)* | [Final verdict & full results](track-e/results.md) (best: `E2f-bal` & `E3c` **`62.0%`** @ `0.10 RPS` vs. `C2` `68.0%`; `E2c` **`32.5 ms`** P99 ITL & **`7,968 tok/s`** @ `0.25 RPS`; `E2h-spod` `cuda_ipc` & `E3c-push` rejected) |
| [track-f/](track-f/results.md) | **Track F** — `llm-d` v0.9.0 prefix-aware (`F4`) & context-length-aware (`F3`) routing *(Done — Adopt `F3b`)* | [Final verdict & full results](track-f/results.md) (**all-time records: `F3b` `70.0%` @ `0.10 RPS` & `62.0%` @ `0.25 RPS`, `+26.0 pp` vs. `C2`**; `F4a` `38.0%` / `13.09%` cache hits @ `0.25 RPS`) |
| [track-g/](track-g/results.md) | **Track G** — Production-scale staged ramp (`0.25 → 0.331 → 0.45 → 0.552 RPS`) & 30-min soak on `16× L4` *(Planned)* | [Planned matrix & results log](track-g/results.md) (`G1` `2× 8L4`, `G2` `2× 2L4 + 3× 4L4` soft tiering, `G3` `4× 4L4`, `G4` 30-min soak @ `0.331 RPS`) |

---

## Stage 2 Production Comparison Summary (`tags.stage = 'prod' AND tags.run_type = 'benchmark'`)

Target SLOs: `TTFT <= 5,000 ms`, `TPOT <= 33.33 ms`, **Goodput ≥ 95%**.

### Calibrated Fixed-100 Sweep (`num_prefixes=3`, `n=100`, isolated warmup, prefix cache reset between runs)

| XP | Variant | Hardware | RPS (`n`) | Goodput | TTFT Med / Mean / P95 | TPOT Med / Mean / P95 | ITL Med / P95 / P99 | Total / Out tok/s | MLflow Run |
| :---: | --- | :---: | :---: | ---: | --- | --- | --- | --- | --- |
| **Base** | `TP=2`, `EP=true`, `batched=4096` | `2xL4` | `0.025` (`100`) | `52.0%` | `2.48 s` / `13.40 s` / `61.59 s` | `16.36` / `44.68` / `212.50 ms` | `12.70` / `27.31` / `512.98 ms` | `865` / `17.8` | `48934d83` |
| **A4** | `TP=2`, **`EP=false`**, `batched=4096` (`v0.21.0`) | `2xL4` | `0.025` (`100`) | **`56.0%`** | `1.77 s` / `11.64 s` / `53.61 s` | **`14.80`** / **`33.08`** / **`117.12 ms`** | `12.09` / `25.73` / `151.93 ms` | `866` / `17.8` | `e9066515` |
| **B4** | **`v0.36.0` champ** (`A4`+`FI`+`offload32`+`pmu64`+`bcg=0`) | `2xL4` | `0.025` (`100`) | `55.0%` | **`1.37 s`** / **`11.10 s`** / **`50.58 s`** | `14.84` / `35.61` / `161.93 ms` | **`11.38`** / **`24.56`** / **`92.69 ms`** | **`867`** / **`17.9`** | `47fb6c35` |
| **Base** | `TP=2`, `EP=true`, `batched=4096` | `2xL4` | `0.05` (`100`) | `41.0%` | `3.92 s` / `19.65 s` / `72.22 s` | `23.19` / `71.45` / `472.35 ms` | `16.37` / `34.91` / `710.59 ms` | `1,713` / `35.3` | `44b078c0` |
| **A4** | `TP=2`, **`EP=false`**, `batched=4096` | `2xL4` | `0.05` (`100`) | **`47.0%`** | `2.99 s` / `16.10 s` / `63.16 s` | `19.11` / `51.17` / `226.76 ms` | `14.51` / `32.73` / `603.48 ms` | `1,716` / `35.4` | `075ce5e6` |
| **A1a** | `A4` + **`long-prefill-token-threshold=2112`** | `2xL4` | `0.05` (`100`) | `44.0%` | **`1.79 s`** / **`16.06 s`** / `79.07 s` | `21.54` / `74.02` / `347.50 ms` | `14.96` / `33.24` / `663.23 ms` | `1,716` / `35.3` | `328f7d6a` |
| **A1b** | `A4` + **`no-scheduler-reserve-full-isl`** | `2xL4` | `0.05` (`100`) | `45.0%` | `3.68 s` / `26.57 s` / `139.65 s` | `21.26` / `77.97` / `401.16 ms` | `15.51` / `33.55` / `744.93 ms` | `1,716` / `35.3` | `09c13c63` |
| **A2a** | `A4` + **`batched=1280`** | `2xL4` | `0.05` (`100`) | `37.0%` | `5.79 s` / `22.76 s` / `83.92 s` | `23.13` / `55.34` / `229.77 ms` | `16.26` / `202.38` / `353.08 ms` | `1,713` / `35.3` | `cf5731dd` |
| **A2b** | `A4` + **`batched=8192`** | `2xL4` | `0.05` (`100`) | **`47.0%`** | `3.68 s` / `16.67 s` / `67.80 s` | `19.54` / `66.80` / `276.89 ms` | `14.56` / **`32.06`** / **`36.89 ms`** | `1,716` / `35.4` | `901f9f1f` |
| **A3** | `A4` + **`cg=8, max-num-seqs=8`** (`266` blocks) | `2xL4` | `0.05` (`100`) | `42.0%` | `3.97 s` / `18.73 s` / `70.19 s` | `20.60` / `71.25` / `462.22 ms` | `14.97` / `33.15` / `698.83 ms` | `1,715` / `35.3` | `862051b6` |
| **A10b** | `A4` + **`enable_qk_norm_rope_fusion`** | `2xL4` | `0.05` (`100`) | **`47.0%`** | `2.98 s` / `16.09 s` / `63.09 s` | `19.10` / `51.19` / `226.73 ms` | `14.47` / `32.68` / `602.22 ms` | `1,716` / `35.4` | `e25d5d35` |
| **A4-A6** | `A4` + **L4-tuned Triton FP8/MoE** (`6` JSONs) | `2xL4` | `0.05` (`100`) | `43.0%` | `4.00 s` / `18.57 s` / `69.65 s` | `20.38` / `67.63` / `469.87 ms` | `14.34` / `32.40` / `688.06 ms` | `1,716` / `35.4` | `308fd3fa` |
| **A4-A6-A10b** | `A4` + **L4 Triton + `qk_norm_rope_fusion`** | `2xL4` | `0.05` (`100`) | `45.0%`‡ | `3.43 s` / `16.06 s` / **`62.63 s`** | **`18.86`** / **`49.04`** / `225.24 ms` | `14.01` / `32.19` / `604.76 ms` | `1,718` / `35.4` | `778c4364` |
| **B1** | `v0.36.0` default (`A4`+`A10b`, `no-extensible-kv`) | `2xL4` | `0.05` (`100`) | `42.0%` | `4.10 s` / `20.76 s` / `80.23 s` | `21.99` / `75.40` / `483.62 ms` | `14.82` / `33.00` / `749.37 ms` | `1,717` / `35.4` | `797c0473` |
| **B2-A3** | `B1` + **`kv-offloading-backend=native, size=32`** | `2xL4` | `0.05` (`100`) | `42.0%` | `3.66 s` / `17.86 s` / `73.37 s` | `22.96` / `69.38` / `323.32 ms` | `14.74` / `30.75` / `750.53 ms` | `1,717` / `35.4` | `c822c2e0` |
| **B2-A9** | `B1` + **`prefix-match-unit=64` + shared ckpt** | `2xL4` | `0.05` (`100`) | `45.0%` | **`2.73 s`** / `17.17 s` / `65.30 s` | `19.42` / `55.04` / `224.66 ms` | **`13.91`** / `29.20` / `636.57 ms` | `1,718` / `35.4` | `354b4414` |
| **B4** | **`v0.36.0` champ** (`A4`+`FI`+`offload32`+`pmu64`+`bcg=0`) | `2xL4` | `0.05` (`100`) | **`47.0%`** | `2.83 s` / **`15.25 s`** / `65.24 s` | `19.71` / `49.75` / **`210.38 ms`** | `14.07` / **`28.68`** / `624.11 ms` | **`1,719`** / **`35.4`** | `0e7d6944` |
| **C1-2r-B4** | **`2× (2× L4 TP=2)`** (`B4`, 4 L4s iso-GPU) | `2r-2xL4` | `0.05` (`100`) | **`58.0%`** | **`1.36 s`** / `10.96 s` / `42.63 s` | **`13.59`** / **`27.80`** / **`100.33 ms`** | **`10.78`** / `24.49` / **`42.69 ms`** | `1,718` / `35.4` | `fb90af1e` |
| **C1-champ** | **`1× (4× L4 PP2+A1a+A10a)`** (`B4`, 4 L4s) | `4xL4` | `0.05` (`100`) | `57.0%` | `1.39 s` / **`6.83 s`** / **`29.87 s`** | `16.28` / `48.33` / `191.67 ms` | `13.48` / **`23.93`** / `136.91 ms` | **`1,723`** / **`35.5`** | `c8f05e06` |
| **Base** | `TP=2`, `EP=true`, `batched=4096` | `2xL4` | `0.10` (`100`)† | `5.0%` | `189.68 s` / `172.17 s` / `268.24 s` | `96.16` / `196.71` / `580.61 ms` | `36.25` / `669.56` / `1006.93 ms` | `2,740` / `41.8` | `6dbab2a4` |
| **A4** | `TP=2`, **`EP=false`**, `batched=4096` | `2xL4` | `0.10` (`100`)† | `6.0%` | `107.56 s` / `107.28 s` / `192.76 s` | `95.70` / `162.00` / `480.23 ms` | `34.66` / `630.36` / `964.21 ms` | `3,033` / `51.6` | `d7bcc0ff` |
| **B4** | **`v0.36.0` champ** (`A4`+`FI`+`offload32`+`pmu64`+`bcg=0`) | `2xL4` | `0.10` (`100`)† | `6.0%` | `85.71 s` / `92.41 s` / `184.99 s` | `93.08` / `175.89` / `554.18 ms` | `32.51` / `667.06` / `1,112.71 ms` | `3,195` / `59.2` | `fe2a4e1a` |
| **C1-2r-B4** | **`2× (2× L4 TP=2)`** (`B4`, 4 L4s iso-GPU) | `2r-2xL4` | `0.10` (`100`) | `47.0%` | `2.46 s` / `12.72 s` / `61.66 s` | `17.37` / `64.70` / `399.53 ms` | `13.73` / `28.10` / `587.72 ms` | **`3,409`** / **`70.2`** | `3cfd75d9` |
| **C1-B4** | `1× (4× L4 TP=4, EP=off)` (`B4`, 4 L4s) | `4xL4` | `0.10` (`100`) | `30.0%` | `7.22 s` / `13.40 s` / `55.67 s` | `56.43` / `172.89` / `707.34 ms` | `14.92` / `685.70` / `1,039.84 ms` | `3,386` / `69.8` | `c40a316f` |
| **C1-EP** | `1× (4× L4 TP=4, EP=on)` (`B4`, 4 L4s) | `4xL4` | `0.10` (`100`) | `30.0%` | `6.84 s` / `12.39 s` / `52.50 s` | `55.25` / `162.98` / `677.00 ms` | `17.54` / `652.23` / `1,033.63 ms` | `3,379` / `69.6` | `1b31a446` |
| **C1-PP2TP2** | `1× (4× L4 PP=2, TP=2)` (`A8`, `2.28M` KV) | `4xL4` | `0.10` (`100`) | `41.0%` | `1.55 s` / `7.10 s` / `33.08 s` | `29.00` / `78.51` / `337.64 ms` | `16.17` / `42.54` / `968.46 ms` | `3,385` / `69.7` | `a5bdc2d2` |
| **C1-PP2-A1a** | **`4× L4 PP=2, TP=2 + lpt=4096`** (`4× L4` best) | `4xL4` | `0.10` (`100`) | `44.0%` | `1.48 s` / `6.96 s` / `33.00 s` | `27.47` / `76.85` / `338.30 ms` | `16.25` / `32.33` / `957.74 ms` | `3,384` / `69.7` | `4632780a` |
| **C1-PP2-A10a** | `4× L4 PP=2, TP=2 + interactivity, seqs=32` | `4xL4` | `0.10` (`100`) | `41.0%` | `1.55 s` / `7.00 s` / `33.06 s` | `29.06` / `79.76` / `341.01 ms` | `15.65` / `43.79` / `975.58 ms` | `3,385` / `69.7` | `63697db8` |
| **C1-PP2-A7** | `4× L4 PP=2, TP=2 + MTP-2` (`70.1%` acc) | `4xL4` | `0.10` (`100`) | `40.0%` | `2.25 s` / `8.06 s` / `38.37 s` | `29.39` / `91.67` / `441.67 ms` | `34.95` / `708.91` / `1,390.46 ms` | `3,404` / `70.1` | `973c6caf` |
| **C1-champ** | `4× L4 PP=2, TP=2 + A1a + A10a` | `4xL4` | `0.10` (`100`) | `41.0%` | `1.54 s` / `7.03 s` / `33.18 s` | `29.75` / `79.40` / `339.10 ms` | `15.59` / `37.37` / `943.16 ms` | `3,385` / `69.7` | `b4925c7d` |
| **D1a** | `1× (4× L4 DP=2, TP=2, EP=off)` (`2.09M` KV) | `4xL4` | `0.10` (`100`)§ | `20.0%` | `5.16 s` / `18.73 s` / `69.51 s` | `113.49` / `293.80` / `1,021.72 ms` | `24.15` / `1,016.93` / `1,527.62 ms` | `3,219` / `64.2` | `68eea46f` |
| **D1b** | `1× (4× L4 DP=2, TP=2, EP=true)` (`2.07M` KV) | `4xL4` | `0.10` (`100`)§ | `22.0%` | `3.74 s` / `15.34 s` / `68.14 s` | `108.06` / `250.57` / `780.59 ms` | `29.26` / `852.16` / `1,379.50 ms` | `3,191` / `63.6` | `39301f6d` |
| **E2a** | `1× 2L4 P + 1× 2L4 D` (`llm-d` v0.9.0, B4+NIXL) | `4xL4-PD` | `0.10` (`100`) | `15.0%` | `48.78 s` / `58.88 s` / `154.58 s` | `19.23` / **`24.16`** / `35.60 ms` | `17.30` / `33.41` / `53.44 ms` | `3,383` / `69.7` | `e213dd1e` |
| **E2h** | `1× 2L4 P + 1× 2L4 D` same-node `veth` TCP (`73.3 MB/s`) | `4xL4-PD-samenode` | `0.10` (`100`) | `15.0%` | `48.14 s` / `58.51 s` / `151.54 s` | `20.10` / `24.31` / **`30.99 ms`** | `16.82` / `33.31` / **`50.82 ms`** | `3,383` / `69.7` | `b7d41196` |
| **C2-4r-2xL4** | `4× (2× L4 TP=2 B4)` (8 L4s iso-GPU) | `4r-2xL4` | `0.10` (`100`) | `58.0%` | `2.29 s` / `13.27 s` / `45.77 s` | **`13.16`** / `45.61` / `283.53 ms` | **`11.00`** / **`20.99`** / **`31.64 ms`** | `3,399` / `70.0` | `550a8a41` |
| **C2-8xL4** | `1× (8× L4 PP=4, TP=2 + A1a)` (`5.14M` KV) | `8xL4` | `0.10` (`100`) | `59.0%` | `1.12 s` / **`4.00 s`** / **`18.51 s`** | `19.22` / `44.46` / `153.13 ms` | `15.76` / `29.66` / `251.19 ms` | `3,390` / `69.8` | `507ed8c1` |
| **C2-2r-4xL4** | `2× (4× L4 PP2+A1a+A10a)` (8 L4s, C2 best) | `2r-4xL4` | `0.10` (`100`) | `68.0%` | `1.02 s` / `5.63 s` / `24.57 s` | `14.57` / `43.65` / `87.97 ms` | `11.93` / `23.16` / `34.89 ms` | `3,408` / `70.2` | `e1d532ef` |
| **D2a** | `1× (8× L4 DP=2, PP=2, TP=2, EP=off + A1a)` | `8xL4` | `0.10` (`100`) | `36.0%` | `1.83 s` / `6.73 s` / `29.69 s` | `35.56` / `90.57` / `293.21 ms` | `21.37` / `45.43` / `1,134.76 ms` | `3,366` / `69.3` | `b47c2be1` |
| **D2a-EP** | `1× (8× L4 DP=2, PP=2, TP=2, EP=true + A1a)` | `8xL4` | `0.10` (`100`) | `26.0%` | `1.24 s` / `5.40 s` / `24.20 s` | `50.54` / `89.79` / `280.31 ms` | `30.02` / `61.88` / `1,044.61 ms` | `3,334` / `68.7` | `e8e92ece` |
| **D2b-EP** | `1× (8× L4 DP=4, TP=2, EP=true)` (`5.39M` KV) | `8xL4` | `0.10` (`100`)§ | `22.0%` | `3.41 s` / `12.76 s` / `58.52 s` | `111.27` / `272.98` / `1,001.35 ms` | `27.02` / `952.62` / `1,526.68 ms` | `3,191` / `63.6` | `c5bd0995` |
| **E2b** | `2× 2L4 P + 2× 2L4 D` (`252.1 MB/s` NIXL) | `8xL4-PD-2P2D` | `0.10` (`100`) | `54.0%` | `3.49 s` / `14.44 s` / `54.50 s` | **`12.45`** / **`18.53`** / `38.34 ms` | `11.95` / `25.10` / `35.74 ms` | `3,411` / `70.3` | `16a8b627` |
| **E2f-q0-ep** | `3× 2L4 P (EP=true) + 1× 2L4 D`, no prefix scorer | `8xL4-PD-3P1D` | `0.10` (`100`) | `57.0%` | `2.53 s` / `18.07 s` / `88.30 s` | `15.86` / `17.94` / `29.47 ms` | `15.11` / `28.08` / `45.53 ms` | `3,394` / `69.9` | `a2e53cf6` |
| **E2c+A1a** | `1× 4L4 (PP2) P (lpt=4096) + 2× 2L4 D` | `8xL4-PD-1P4-2D2` | `0.10` (`100`) | `60.0%` | `2.40 s` / **`8.15 s`** / **`37.67 s`** | `13.09` / **`17.38`** / `36.36 ms` | `12.32` / `24.04` / `36.28 ms` | `3,402` / `70.1` | `76333d42` |
| **E2c** | `1× 4L4 (PP2, TP2) P + 2× 2L4 D` (`218.9 MB/s`) | `8xL4-PD-1P4-2D2` | `0.10` (`100`) | `61.0%` | `2.56 s` / `8.69 s` / `38.72 s` | `13.06` / **`17.17`** / **`24.42 ms`** | `11.56` / `22.28` / **`32.50 ms`** | `3,408` / `70.2` | local `15902da7` |
| **E2f** | `3× 2L4 P + 1× 2L4 D` (`prefix:3, q:2`, `187.2 MB/s`) | `8xL4-PD-3P1D` | `0.10` (`100`) | `61.0%` | **`2.08 s`** / `15.23 s` / `78.50 s` | `16.20` / `18.73` / `30.92 ms` | `15.54` / `33.36` / `49.02 ms` | `3,393` / `69.9` | `327db6a0` |
| **E2f-bal** | **`3× 2L4 P + 1× 2L4 D` (`prefix:1, q:4`, `201.6 MB/s`)** | `8xL4-PD-3P1D` | `0.10` (`100`) | **`62.0%`** | `2.47 s` / `14.93 s` / `74.02 s` | `16.16` / `21.49` / `40.27 ms` | `15.78` / `32.30` / `50.45 ms` | `3,391` / `69.9` | `188f6d91` |
| **E3c** | **`E2f-bal` + `lpt=4096` prefill (`165.7 MB/s`)** | `8xL4-PD-3P1D` | `0.10` (`100`) | **`62.0%`** | `2.23 s` / `13.78 s` / `69.74 s` | `16.18` / `22.19` / `38.79 ms` | `15.84` / `31.90` / `54.68 ms` | `3,393` / `69.9` | `abbc3ce9` |
| **F4a** | `2× 4L4 PP2+A1a`, `llm-d` `prefix:3, q:2` (`8.49%` hits) | `2r-4xL4` | `0.10` (`100`) | `62.0%` | `1.20 s` / `5.23 s` / `23.66 s` | `14.28` / `29.03` / `97.52 ms` | `13.47` / `29.70` / `58.89 ms` | `3,411` / `70.3` | `09597588` |
| **F4b** | `2× 4L4 PP2+A1a`, `llm-d` `q:4, prefix:1` (`8.20%` hits) | `2r-4xL4` | `0.10` (`100`) | `63.0%` | `1.22 s` / `5.21 s` / `23.65 s` | `14.27` / `27.86` / `93.82 ms` | `13.60` / `28.65` / `54.16 ms` | `3,411` / `70.3` | `153795f2` |
| **F3c** | `1× 4L4` short + `1× 4L4` long (**hard** ctx) | `2r-4xL4-ctx` | `0.10` (`100`) | `67.0%` | `0.84 s` / `5.67 s` / `26.40 s` | `14.20` / `48.80` / `235.06 ms` | `13.31` / `27.81` / `58.65 ms` | `3,416` / `70.4` | `41418b16` |
| **F3a** | `2× 2L4` short + `1× 4L4` long (**hard** ctx) | `2r2xL4-1r4xL4-ctx` | `0.10` (`100`) | `69.0%` | `0.81 s` / `5.65 s` / `26.34 s` | **`11.44`** / `47.26` / `234.38 ms` | `11.45` / `27.66` / `73.19 ms` | `3,415` / `70.4` | `b03c3093` |
| **F3b** | **`2× 2L4` short + `1× 4L4` long (soft ctx, record)** | `2r2xL4-1r4xL4-ctx` | `0.10` (`100`) | **`70.0%`** | **`0.72 s`** / `5.49 s` / `24.38 s` | `12.32` / `40.70` / `142.27 ms` | **`11.36`** / **`27.65`** / `61.85 ms` | **`3,416`** / **`70.4`** | `6728f989` |
| **C1-2r-B4** | `2× (2× L4 TP=2 B4)` (4 L4s iso-GPU) | `2r-2xL4` | `0.25` (`100`) | `11.0%` | `57.78 s` / `106.81 s` / `270.50 s` | `75.43` / `167.16` / `643.14 ms` | `27.01` / `612.53` / `1,074.06 ms` | `4,877` / `100.5` | `9ab7d144` |
| **C1-champ** | `1× (4× L4 PP2+A1a+A10a)` (4 L4s) | `4xL4` | `0.25` (`100`) | `3.0%` | `47.98 s` / `47.43 s` / `82.11 s` | `256.34` / `353.90` / `878.35 ms` | `53.86` / `1,042.13` / `1,442.80 ms` | `5,876` / `121.1` | `02f5e950` |
| **C2-4r-2xL4** | `4× (2× L4 TP=2 B4)` (8 L4s iso-GPU) | `4r-2xL4` | `0.25` (`100`) | `41.0%` | `5.55 s` / `42.26 s` / `189.57 s` | `20.29` / `83.32` / `547.41 ms` | `16.34` / `37.86` / `877.49 ms` | `6,019` / `124.0` | `7a489abf` |
| **C2-2r-4xL4** | **`2× (4× L4 PP2+A1a+A10a)`** (8 L4s) | `2r-4xL4` | `0.25` (`100`) | `36.0%` | `3.51 s` / `7.87 s` / `28.26 s` | `31.84` / **`82.43`** / **`319.69 ms`** | `22.35` / `48.18` / `963.38 ms` | `7,876` / `162.2` | `cde4d754` |
| **C2-8xL4** | `1× (8× L4 PP=4, TP=2 + A1a)` (`5.14M` KV) | `8xL4` | `0.25` (`100`) | `18.0%` | **`2.70 s`** / **`6.15 s`** / **`19.42 s`** | `63.11` / `103.39` / `367.38 ms` | `27.58` / `157.52` / `1,213.32 ms` | `7,926` / `163.3` | `2b2915e5` |
| **E3c** | `E2f-bal` + `lpt=4096` prefill (`84.2 MB/s`) | `8xL4-PD-3P1D` | `0.25` (`100`) | `17.0%` | `62.48 s` / `68.01 s` / `181.16 s` | `27.76` / `34.73` / `59.60 ms` | `22.83` / `51.17` / `84.39 ms` | `6,388` / `131.6` | `bcd3ed7c` |
| **E2c** | `1× 4L4 (PP2) P + 2× 2L4 D` (`128.1 MB/s`) | `8xL4-PD-1P4-2D2` | `0.25` (`100`) | `8.0%` | `31.59 s` / `31.78 s` / `64.26 s` | `18.72` / **`21.74`** / **`45.10 ms`** | `15.71` / **`30.06`** / **`68.55 ms`** | `7,968` / `164.1` | `87cf5729` |
| **F4a** | `2× 4L4 PP2+A1a`, `llm-d` `prefix:3, q:2` (`13.09%` hits) | `2r-4xL4` | `0.25` (`100`) | `38.0%` | `1.45 s` / **`6.01 s`** / **`24.44 s`** | `33.47` / `82.28` / `214.69 ms` | `19.32` / `41.00` / `974.59 ms` | `8,070` / `166.2` | `99190b7e` |
| **F4b** | `2× 4L4 PP2+A1a`, `llm-d` `q:4, prefix:1` (`12.58%` hits) | `2r-4xL4` | `0.25` (`100`) | `32.0%` | `1.22 s` / `6.24 s` / `24.48 s` | `36.14` / `107.30` / `591.47 ms` | `19.86` / `49.32` / `999.82 ms` | **`8,082`** / **`166.5`** | `76e5dfba` |
| **F3c** | `1× 4L4` short + `1× 4L4` long (**hard** ctx) | `2r-4xL4-ctx` | `0.25` (`100`) | `60.0%` | `0.87 s` / `16.34 s` / `62.21 s` | `18.71` / `226.82` / `936.38 ms` | `15.59` / `183.42` / `1,119.93 ms` | `6,681` / `137.6` | `d888e1fa` |
| **F3a** | `2× 2L4` short + `1× 4L4` long (**hard** ctx) | `2r2xL4-1r4xL4-ctx` | `0.25` (`100`) | **`62.0%`** | **`0.77 s`** / `16.19 s` / `61.96 s` | **`15.10`** / `224.56` / `935.57 ms` | **`13.85`** / `107.65` / `1,135.03 ms` | `6,691` / `137.8` | `631003cf` |
| **F3b** | **`2× 2L4` short + `1× 4L4` long (soft ctx, record)** | `2r2xL4-1r4xL4-ctx` | `0.25` (`100`) | **`62.0%`** | `1.05 s` / `9.13 s` / `36.31 s` | `15.68` / `133.72` / `731.10 ms` | `15.14` / **`38.96`** / `1,023.88 ms` | `7,312` / `150.6` | `b8cd9258` |
| **C2-2r-4xL4** | **`2× (4× L4 PP2+A1a+A10a)`** (8 L4s, peak) | `2r-4xL4` | `0.50` (`100`) | `8.0%` | `27.36 s` / `37.81 s` / `99.36 s` | `128.51` / `301.37` / `864.94 ms` | `29.89` / `777.30` / `1,246.35 ms` | **`8,573`** / **`176.6`** | `928b35b8` |

*†At `0.10 RPS`, `2× L4` pods saturated deeply and hit the `600 s` `GCPBackendPolicy` ingress timeout on `7` requests (Baseline, `93/100`), `4` requests (A4, `96/100`), and `2` requests (B4, `98/100`). Higher ladder points (`0.25`, `0.5`, `1.0 RPS`) were skipped per the early-stop rule. ‡In `A4-A6-A10b` (`778c4364`), one-time Triton JIT compilation for new `M` buckets flipped Reqs #2–#3 (`-2 pp`), while Reqs #4–#99 had identical pass/fail outcomes to `A10b`/`A4`. §In Track D (`D1a`, `D1b`, `D2b-EP`), lockstep DP stalls pushed the longest request past the ingress timeout (`99/100` completed, `1` `TransferEncodingError`).*

### Historical Pre-Calibration Reference (`num_prefixes=10`, 10-minute window)

| XP | Variant | Hardware | RPS (`n`) | Goodput | TTFT Med / Mean / P95 | TPOT Med / Mean / P95 | ITL Med / P95 / P99 | Total / Out tok/s | MLflow Run |
| :---: | --- | :---: | :---: | ---: | --- | --- | --- | --- | --- |
| **Base** | `TP=2`, `EP=true`, `batched=4096` | `2xL4` | `0.03` (`18`) | `50.0%`* (`44.4%` clean) | `2.75 s` / `14.10 s` / `51.57 s` | `16.41` / `21.08` / `42.20 ms` | `13.45` / `21.10` / `24.25 ms` | `1,015` / `19.1` | `baa9c8cc` |
| **A4** | `TP=2`, **`EP=false`**, `batched=4096` | `2xL4` | `0.03` (`18`) | **`44.4%`** (clean) | `7.37 s` / `15.90 s` / `50.75 s` | **`15.48`** / **`19.91`** / **`40.23 ms`** | **`12.68`** / **`17.63`** / **`20.03 ms`** | `1,016` / `19.1` | `51a8ceee` |
| **Base** | `TP=2`, `EP=true`, `batched=4096` | `2xL4` | `0.0833` (`50`) | `12.0%` | `54.01 s` / `67.00 s` / `168.36 s` | `65.73` / `130.19` / `589.30 ms` | `27.36` / `51.18` / `876.03 ms` | `2,502` / `55.2` | `4fd7a240` |
| **A4** | `TP=2`, **`EP=false`**, `batched=4096` | `2xL4` | `0.0833` (`50`) | `12.0%` | **`50.29 s`** / **`64.28 s`** / **`165.76 s`** | **`62.51`** / **`125.79`** / **`541.20 ms`** | **`26.10`** / **`49.11`** / **`860.41 ms`** | **`2,542`** / **`56.1`** | `2d3b5bae` |

*\*`baa9c8cc` ran with legacy `benchmark.num-warmups=3`, which pre-cached Req #0 (`144k` tokens) and inflated raw goodput from `44.4%` (`8/18`) to `50.0%` (`9/18`). `51a8ceee` ran cleanly with `num-warmups=0`.*

---

## Invalidated Study Runs Registry (`tags.study = 'qwen3-6-goodput' AND tags.run_type = 'invalid'`)

| Run ID | Run Name | XP / Stage | Reason | Superseded By |
| --- | --- | --- | --- | --- |
| `969f1561` | `E2a-prod-0.1rps-retry` | `E2a` / `prod` | Legacy toy-proxy `kubectl port-forward` dropped at 69/100 completions (broken pipe); pods remained stable | `e213dd1e` (`llm-d` Gateway) |
| `8919974b` | `E2a-prod-0.1rps` | `E2a` / `prod` | Legacy toy-proxy `kubectl port-forward` dropped at 52/100 attempts; pods remained ready | `e213dd1e` (`llm-d` Gateway) |
| `f91c41dd` | `C1-PP2-8K-32k-c1` | `C1-PP2TP2-A2b` / `micro` | `max-num-batched-tokens=8192` with `PP=2, TP=2` at `gpu-memory-utilization=0.98` hit 300s engine timeout (`500 InternalServerError`) and pod restart on `32k-c1` | `f2e95173` (`batched=4096`) |
| `0d1c6be4` | `B2a-v036-offload32-prod-n100-0.05rps` | `B2-A3` / `prod` | Benchmark client host crashed/restarted mid-run (~39/100 requests) | `c822c2e0` |
| `d7c8fcce` | `B2b-v036-pmu64-prod-n100-0.05rps` | `B2-A9` / `prod` | Benchmark client host crashed/restarted mid-run (~36/100 requests) | `354b4414` |
| `5ca488dd` | `A3-cg16-kvoffload32-prod-n100-0.05rps` | `A3` / `prod` | `EngineCore` crashed mid-run on first external CPU KV cache hit (`AssertionError: External KV connector is not verified yet` at `scheduler.py:267`, `_mamba_block_aligned_split`) | `862051b6` (`cg=8` without offload) |
| `33b91583` | `A3-kvoffload32-prod-n100-0.05rps` | `A3` / `prod` | Manually aborted at ~50/100 requests (pod also logged `1` restart from same `OffloadingConnector` hybrid Mamba assertion; `0` external hits observed) | `862051b6` |
| `1c4730c4` | `a4-stage1-ep-off-1k-c1` | `A4` / `micro` | Cold-start Req #0 latency spike (`3,006 ms` TTFT) with `num-warmups=0` on fresh pod | `cbf69eb5` |
| `cc527f45` | `production-10min` | `baseline` / `prod` | Failed pre-baseline attempt (`0.0833 RPS`, no metrics) | `4fd7a240` |
| `2033497d` | `production-10min` | `baseline` / `prod` | Failed pre-baseline attempt (`0.0833 RPS`, no metrics) | `4fd7a240` |
| `e1b39223` | `production-10min` | `baseline` / `prod` | Aborted `0.552 RPS` attempt left in `RUNNING` state (no metrics) | `4fd7a240` |
| `0790bb1e` | `production-10min` | `baseline` / `prod` | Aborted `0.552 RPS` attempt left in `RUNNING` state (no metrics) | `4fd7a240` |

*(Historical runner-feature verification runs are tagged `run_type=smoke` without `study=qwen3-6-goodput` so study filters remain clean.)*

---

## Template for New Experiment Entries

Copy this block into the appropriate track file (`results/track-<x>/results.md`) when logging a completed experiment:

```markdown
### <XP ID> — <Experiment Title> (`<hardware>`)

- **Date**: `YYYY-MM-DD`
- **Tags**: `study=qwen3-6-goodput`, `xp=<XP>`, `hardware=<HW>`, `stage=micro|prod`
- **Temporary Release / Pod(s)**: `<release-name>`, `<node-pool>`, `<replicas>/<replicas>` pinned, `<num_gpu_blocks>` blocks (`<kv-tokens>` tokens), verified cleaned up via `helm uninstall --wait`
- **Config Delta (`deployment.vllmConfig`)**:
  ```yaml
  key: value
  ```
- **MLflow Runs**:
  - Stage 1: `<run_id8>` ...
  - Stage 2: `<run_id8>` ...
- **Key Findings & Caveats**:
  - ...
- **Verdict**: **Adopt / Reject / Follow-up** — one-sentence decision.
```
