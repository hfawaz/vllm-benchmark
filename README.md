# vLLM Benchmark

Run the native `vllm bench serve` client against any OpenAI-compatible vLLM deployment. Each invocation inspects the live serving configuration, runs optional isolated warmup requests, executes synthetic or production-simulated workloads, creates an MLflow run with parameters and metrics, saves the raw vLLM results locally, and uploads artifacts to the configured artifact store.

## Features

- **Model-agnostic native `vllm bench serve` wrapper** configured via YAML with full [Hydra override](https://hydra.cc/docs/1.3/advanced/override_grammar/basic/) and Pydantic schema validation.
- **Live deployment inspection** via `/server_info?config_format=json`, `/v1/models`, `/version`, and `/metrics` with automatic credential redaction.
- **Isolated runner-managed warmup** sending fresh random prompts disjoint from the measured dataset (avoiding `vllm bench serve --num-warmups` pre-caching prompt 0).
- **Production traffic & prefix-cache simulation** ([production.yaml](production.yaml)) sampling stratified input/output token lengths and cohort-based shared-prefix histories from aggregate traffic logs.
- **Goodput SLO tracking** logging vLLM's `request_goodput` and computed `goodput_attainment_pct` alongside TTFT, TPOT, ITL, and E2E latency percentiles to MLflow.
- **End-to-end optimization study** ([docs/qwen3-6-goodput/](docs/qwen3-6-goodput/README.md)) documenting systematic vLLM, hardware topology, disaggregated prefill/decode, and `llm-d` context-length-aware routing experiments on NVIDIA L4 GPUs.

## Setup

### Docker (CPU client)

The Dockerfile builds a CPU-only benchmark client from the official `vllm/vllm-openai-cpu:v0.36.0-x86_64` image (compatible with remote vLLM servers). Run the benchmark as a client from any compatible Docker host.

```bash
docker build -t vllm-benchmark:0.36.0 .

# Query deployment configuration.
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" vllm-benchmark:0.36.0 --inspect

# Execute the YAML workload and log to MLflow.
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" vllm-benchmark:0.36.0
```

The `.env`, YAML, and output directory are accessed through the `/work` mount, so credentials are never baked into the image. The container needs network access to your target endpoint, Hugging Face (for tokenizer files), and your MLflow tracking server / artifact store (e.g., local filesystem, S3, or GCS via Application Default Credentials).

### Local Python environment

Use Python 3.12–3.14 and an environment with vLLM installed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install vLLM for your client platform. On a CUDA Linux environment:

```bash
pip install vllm==0.36.0
```

On an x86_64 Linux CPU-only client with AVX2/AVX512 and glibc 2.35 or later, install the official CPU release wheel or use the Docker image (`vllm/vllm-openai-cpu:v0.36.0-x86_64`):

```bash
pip install 'https://github.com/vllm-project/vllm/releases/download/v0.36.0/vllm-0.36.0+cpu-cp38-abi3-manylinux_2_35_x86_64.whl' \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

Follow the [vLLM CPU installation guide](https://docs.vllm.ai/en/v0.36.0/getting_started/installation/cpu/) for required system libraries and other architectures. The remote benchmark downloads tokenizer files and does not load model weights locally.

The API key is read from `OPENAI_API_KEY` (configurable via `target.api_key_env`) in the environment or the ignored `.env` file. On a fresh checkout, copy `.env.example` to `.env` and fill in your key. The tracking server is configured in YAML and can be overridden with `MLFLOW_TRACKING_URI`. Standard MLflow authentication environment variables also work.

## Run

```bash
# Inspect the currently served model, vLLM version, and exposed cache settings.
python benchmark.py --inspect

# Preview the command without making requests.
python benchmark.py --dry-run

# Run and track the benchmark.
python benchmark.py --config benchmark.yaml
```

The supplied [benchmark.yaml](benchmark.yaml) defaults to 100 synthetic requests with 1,024 input and 128 output tokens, a rate of 2 requests/s, a maximum of 8 concurrent requests, and 3 isolated runner-managed warmup requests (using fresh random prompts disjoint from the measured dataset so prefix caching does not pre-warm prompt 0). It targets the streaming chat-completions endpoint with thinking disabled and ignores EOS for a fixed-length workload. Chat framing can add extra input tokens; use the reported token counts for analysis.

## Configure experiments

Edit [benchmark.yaml](benchmark.yaml) or copy it to another YAML file. `benchmark` keys map directly to flags documented in the [vLLM 0.36.0 benchmark CLI](https://docs.vllm.ai/en/v0.36.0/cli/bench/serve/). Scalar values become flag arguments, `true` enables a switch, `false` or `null` omits it, mappings become JSON arguments, and lists become multiple CLI arguments (for example `goodput`). Use comma-separated strings for percentile options. Set `model` to `null` for discovery or to the desired served model ID.

Use [Hydra override syntax](https://hydra.cc/docs/1.3/advanced/override_grammar/basic/) to change YAML values for a single invocation. Overrides are applied in order and the effective configuration is recorded in the resolved YAML and MLflow.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  vllm-benchmark:0.36.0 --config /work/benchmark.yaml \
  target.api_base_url=https://llm.example.com/model/v1 \
  benchmark.request-rate=10 benchmark.num-prompts=500 mlflow.run_name=load-test-10rps
```

| Override | Effect |
| --- | --- |
| `benchmark.num-prompts=500` | Update an existing key. |
| `+benchmark.label=load-test` | Add an optional key. |
| `++benchmark.max-concurrency=16` | Add or update a key. |
| `~benchmark.goodput` | Remove an optional key. |

Use `--dry-run` to preview the command. Dictionaries merge, lists replace, and nested overrides preserve sibling keys. To replace an entire dictionary, delete it and then add the replacement, for example `'~benchmark.extra-body' '+benchmark.extra-body={temperature:0.7}'`. Nested keys in a JSON-string `extra-body` can also be overridden.

Hydra accepts numbers, booleans, null, lists, and dictionaries. Quote the complete shell argument when needed. Use `'benchmark.goodput=["ttft:5000","tpot:33.33"]'` for a list and `'benchmark.metric-percentiles="50,90,95,99"'` for a comma-separated string. Hydra parses interpolation syntax normally, including rejecting malformed interpolations. The runner exports the composed configuration without explicitly resolving interpolations (`resolve=False`), and runtime interpolation resolution is outside its scope. Each invocation executes one configuration; Hydra multirun/sweeps, config groups, and Defaults List overrides are outside the runner's scope.

Pydantic validates the effective runner configuration after overrides. Runner-owned settings require their declared types, so use unquoted booleans such as `target.insecure=false` and `mlflow.upload_artifacts=false`. Unknown runner keys are rejected. Optional native vLLM flags can be added under `benchmark` with `+` or `++`. Deleting a runner setting that has a default restores that default; deleting a required setting fails validation.

For a saturation run, set `request-rate: "inf"` and choose `max-concurrency`. For a realistic arrival-rate workload, use a numeric rate and adjust `burstiness`. For other datasets, change `dataset-name` and the relevant dataset arguments. Set `mlflow.run_name` to identify each workload. The runner prepends the served model ID, for example `qwen3-6-35b-a3b-fp8 - random-1024-in-128-out`. The runner controls the result directory and filename so each run gets its own artifacts.

Use the top-level `warmup` section (`num_requests`, `input_tokens`, `output_tokens`) instead of vLLM's `--num-warmups` flag. `vllm bench serve --num-warmups` repeats the first measured dataset prompt (`input_requests[0]`), which pre-caches prompt 0 when prefix caching is enabled and inflates goodput/TTFT measurements. Runner-managed warmup sends fresh, per-request random prompts before invoking `vllm bench serve` with `--num-warmups 0`. Set `warmup.num_requests=0` (or `~warmup`) to skip warmup. Combining `warmup.num_requests > 0` or `simulation.prefix_cache.enabled: true` with `benchmark.num-warmups > 0` is rejected during configuration validation.

### Simulate production traffic

Use [production.yaml](production.yaml) to simulate ten minutes of production traffic from an aggregate per-second telemetry CSV (`data/data.csv`). The runner generates one CSV row per simulated request, materializes synthetic prompts with vLLM's token-length correction helper, and uses the native custom dataset loader and arrival scheduler.

#### Example

Ensure `data/data.csv` contains your aggregate source telemetry and `.env` contains your endpoint API key (both files are Git-ignored).

```bash
docker build -t vllm-benchmark:0.36.0 .

# Optional: preview the resolved benchmark command.
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" vllm-benchmark:0.36.0 \
  --config /work/production.yaml --dry-run

# Generate the workload and run the benchmark.
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" vllm-benchmark:0.36.0 \
  --config /work/production.yaml \
  target.api_base_url=https://llm.example.com/qwen3-6-35b-a3b-fp8/v1
```

During execution, the runner discovers the model's context limit, generates the workload from `data/data.csv`, and submits the measured requests over the configured arrival window. It prints the results directory (`results/<timestamp>-<id>/`) and MLflow run URL:

- `workload.csv` contains the sampled input and output token counts for each request.
- `workload.jsonl` contains the synthetic prompts and target output token counts passed to the native custom dataset loader.
- `workload_stats.json` contains source and simulated token statistics, the deployment context limit, and reported token statistics when available.

The runner uploads these files and the benchmark results to MLflow when `mlflow.upload_artifacts: true`.

- `simulation.data_path` selects the aggregate CSV relative to the YAML file and `simulation.duration_seconds` sets the target arrival window (600 seconds by default).
- `benchmark.request-rate: null` uses the mean historical rate derived from `data/data.csv`. Set a numeric RPS to sweep load levels. The runner calculates `num-prompts` by rounding duration times RPS and sets `dataset-path` to the generated dataset. An explicit positive integer `benchmark.num-prompts` overrides the calculated count, so the arrival window is approximately `num-prompts / request-rate` and duration can be omitted. The resolved `simulation.arrival_window_seconds` records this effective window. Use a finite constant rate in this mode. The benchmark can run beyond the arrival window while requests finish.
- `benchmark.burstiness: 0.6` approximates observed arrival variability, and `benchmark.seed` makes the generated workload reproducible. An optional `max-concurrency` caps in-flight requests and may reduce the achieved rate.

The sampler pools token means and variances using request counts, uses weighted per-second percentiles as an approximation of global percentiles, and interpolates the median, P95, and P99 while fitting the mean and standard deviation. Stratified sampling represents the long-request tail in small workloads. The sampler approximates the pooled input/output correlation by coupling a proportion of sampled quantiles. The unobserved upper tail is estimated. For chat endpoints the generator accounts for the tokenizer's chat template overhead; actual input lengths can still vary slightly with tokenization and server-side formatting.

Before generating the workload, the runner discovers the selected model's `max_model_len` from deployment metadata. Sampled token pairs with input plus output length exceeding that limit are rejected and replaced with new draws. The resolved configuration and `workload_stats.json` record the context limit and rejected pair count. Simulation requires a discoverable context limit and manages per-request output lengths: omit `benchmark.output-len`, use only `-1` or omission for `benchmark.custom-output-len`, and omit output token limits from `benchmark.extra-body`.

`simulation.prefix_cache` samples a target shared-token fraction for each nominal 10-second cohort (`sampling_interval_seconds`) using an empirical `hit_rate_percentiles` curve. Cohorts are assigned from the request index and configured average request rate. Target draws use a separate seeded random stream, so the same seed and sampling interval produce the same cohort targets across request rates, including when sparse arrivals leave some cohorts empty. `num_prefixes` controls the number of reusable prompt histories (3 by default). Requests reuse a prefix from a randomly selected history, limited by the length of the earlier prompt; empty histories start cold. The runner preserves generated request order using `disable-shuffle` and records target and generated shared-token fractions in `workload_stats.json`. Set `simulation.prefix_cache.enabled: false` to generate independent prompts.

Set `simulation.prefix_cache.enabled: false` and `benchmark.dataset-name: burstgpt` to use the CSV directly with vLLM's BurstGPT loader. The `GPT-4` CSV column value is required by that loader, while `target` selects the actual deployed model.

The default `benchmark.goodput` SLOs require TTFT <= 5 seconds and TPOT <= 1000/30 milliseconds (at least 30 output tokens/s after the first token). vLLM evaluates both objectives per successful request, using inclusive thresholds and treating responses with at most one output token as having zero TPOT. Change the SLOs in YAML or omit `goodput` to disable goodput reporting.

If targeting an ingress behind a private CA, set `SSL_CERT_FILE` to your trust bundle with `target.insecure: false`, or set `target.insecure: true` only for non-production testing. MLflow always uses standard TLS verification.

## Tracking

Each run is logged to the configured MLflow tracking server and experiment (`vllm-benchmark` by default).

Each run receives an MLflow `run_type` tag (default `benchmark`). Set `++mlflow.run_type=smoke` for short verification runs so they can be filtered easily.

Add optional string key-value run tags under `mlflow.tags` in YAML or with Hydra overrides (for example `mlflow.tags.xp=A2 +mlflow.tags.stage=micro` or `~mlflow.tags.hardware`) to organize and filter experiments. Keep `run_type` under `mlflow.run_type` rather than `mlflow.tags`.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  vllm-benchmark:0.36.0 benchmark.num-prompts=2 warmup.num_requests=0 \
  benchmark.random-input-len=32 benchmark.random-output-len=8 \
  mlflow.run_name=smoke-check ++mlflow.run_type=smoke +mlflow.tags.study=qwen3-6-goodput
```

- Parameters include the effective YAML values, served model, full engine configuration, environment and system information returned by `/server_info`, client vLLM version, and vLLM result metadata. Credential fields are redacted.
- Aggregate numeric benchmark outputs are logged as MLflow metrics, including success/failure counts, request and token throughput, TTFT, TPOT, ITL and end-to-end latency percentiles, and goodput when SLOs are configured.
- When vLLM reports `request_goodput` (qualifying requests per second), the runner also logs `goodput_attainment_pct` to MLflow by recovering the qualifying request count (`round(request_goodput * duration)`) and dividing by `completed + failed`.
- Result files include `benchmark.json` (including per-request data when `save-detailed` is enabled), `benchmark.log`, `config.yaml`, `deployment.json`, and `command.txt`, plus plots if enabled in YAML.

Local artifacts are saved under `results/<timestamp>-<id>/`. The script prints the MLflow run ID and URL. A CLI failure, missing expected result, or zero successful requests causes the run to fail while preserving available artifacts.

## Studies and roadmaps

Long-running optimization studies live under `docs/` so progress, methodology, and experiment logs stay versioned alongside the runner:

- [docs/qwen3-6-goodput/README.md](docs/qwen3-6-goodput/README.md) — `Qwen3.6-35B-A3B-FP8` goodput optimization study on NVIDIA L4 GPUs (`study: qwen3-6-goodput`), covering baseline diagnosis, Tracks A–G roadmap (vLLM flags, v0.36.0 upgrade, 2/4/8/12× L4 topologies, DP+EP, `llm-d` disaggregated P/D, `llm-d` context-length-aware tiered routing, and staged duration ramps), methodology, and complete results.

## Helper scripts

Reusable utilities for querying MLflow, scraping per-pod vLLM metrics, summarizing tier breakdowns, and managing Kubernetes / `llm-d` deployments live in [scripts/](scripts/README.md):

- [scripts/mlflow_status.py](scripts/mlflow_status.py) — list/filter MLflow runs, inspect metrics/tags/params, download/print config artifacts, and upload evidence snapshots.
- [scripts/pd_monitor.sh](scripts/pd_monitor.sh) — inspect P/D pod readiness, node placement, restarts, `HTTPRoute`/`InferencePool` conditions, live NIXL transfer bandwidth (`MB/s`, `s/xfer`), queue depth, and cache/offload counters.
- [scripts/pd_cleanup.sh](scripts/pd_cleanup.sh) — uninstall `<pd-name>-decode`, `<pd-name>-prefill`, and `<pd-name>-gie` via `helm uninstall --wait` and verify zero leftover resources.
- [scripts/pod_metrics.sh](scripts/pod_metrics.sh) — scrape per-pod vLLM prefix-cache, CPU KV offload, token, preemption, and completion counters.
- [scripts/summarize_run.py](scripts/summarize_run.py) — compute aggregate and `SHORT (<=32k)` vs. `LONG (>32k)` strict joint goodput breakdowns from `benchmark.json`.
- [scripts/run_stage.sh](scripts/run_stage.sh) — cold-cycle pods, verify cold CPU KV offload, execute a duration-based stage, scrape metrics, and summarize.

## Linting and pre-commit

Python files are linted with [Ruff](https://docs.astral.sh/ruff/) ([pyproject.toml](pyproject.toml)) and YAML files use minimal [yamllint](https://yamllint.readthedocs.io/) checks ([.yamllint.yaml](.yamllint.yaml)). Both tools are included in `requirements.txt` and the `vllm-benchmark:0.36.0` Docker image.

Enable the repository's Git pre-commit hook once per clone:

```bash
git config core.hooksPath .githooks
```

On `git commit`, [.githooks/pre-commit](.githooks/pre-commit) checks staged `.py`, `.yaml`, and `.yml` files using local `ruff`/`yamllint` if present, or falls back to the `vllm-benchmark:0.36.0` Docker image (`BENCH_IMAGE` overrides the image name). `pytest` is intentionally excluded from pre-commit; run tests separately.

```bash
# Lint all tracked Python and YAML files
.githooks/pre-commit --all

# Or invoke directly via Docker
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" --entrypoint ruff vllm-benchmark:0.36.0 check .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" --entrypoint yamllint vllm-benchmark:0.36.0 .
```

## Tests

The `tests/` directory contains the automated pytest suite covering configuration and Hydra overrides, CLI modes, benchmark execution and failure handling, deployment inspection, credential redaction, metrics, MLflow tracking, and production workload generation.

```bash
docker build -t vllm-benchmark:0.36.0 .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  --entrypoint python vllm-benchmark:0.36.0 -m pytest
```

Or locally with dependencies installed:

```bash
python -m pytest
python -m pytest tests/test_config.py
python -m pytest -k goodput
```

Tests use synthetic inputs, mocked vLLM/HTTP interactions, and temporary local MLflow storage—no live endpoint credentials or GPUs are required.

## Kubernetes benchmarking guidelines

When benchmarking vLLM deployments on Kubernetes (including single-node OFAT tuning, iso-GPU horizontal vs. vertical scaling, disaggregated prefill/decode, or `llm-d` context-length-aware routing):

- Pin deployments to fixed replica counts (`1/1` for single-node tuning, `N/N` on dedicated GPU nodes for iso-GPU comparisons) and disable horizontal autoscaling / scale-to-zero during measurements.
- Pass vLLM flags via `--config /etc/vllm/config.yaml` when possible. Because vLLM's `--config` YAML loader omits `false` booleans rather than emitting `--no-<flag>`, disable default-true vLLM flags (such as `enable-prefix-caching` or `enable-chunked-prefill`) by dropping `<flag>` and setting `no-<flag>: true`, then verify effective settings with `--inspect`.
- Verify replica counts and pod/node identities throughout each run; treat runs interrupted by pod restarts or rescheduling as invalid.
- See [docs/qwen3-6-goodput/methodology-and-mlflow.md](docs/qwen3-6-goodput/methodology-and-mlflow.md) for detailed checklists covering single-node, multi-replica, disaggregated P/D, and `llm-d` tiered routing benchmarks.

## License

Licensed under the [Apache License 2.0](LICENSE).
