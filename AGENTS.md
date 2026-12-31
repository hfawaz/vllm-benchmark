# vLLM Benchmark

## Project purpose

Benchmark deployed LLM endpoints with the native `vllm bench serve` CLI. Keep the runner model-agnostic so different deployments can be compared in one MLflow experiment.

## Repository layout

- `benchmark.py` loads YAML, discovers deployment metadata, executes vLLM, and tracks each run.
- `workload.py` generates production-simulated workloads and cohort-based prefix-cache prompts from aggregate traffic telemetry.
- `benchmark.yaml` defines the default synthetic endpoint, model/tokenizer, workload, and MLflow settings. Keys under `benchmark` map directly to vLLM CLI flags.
- `production.yaml` defines the production traffic and prefix-cache simulation workload configuration.
- `Dockerfile` builds the CPU benchmark client using vLLM `0.36.0` and `requirements.txt`.
- `README.md` documents setup, configuration, execution, linting, and testing.
- `tests/` contains pytest-discoverable tests for configuration, CLI modes, execution, deployment inspection, MLflow tracking, and workload generation. `pytest.ini` configures test discovery.
- `scripts/` contains reusable utilities for querying MLflow, summarizing per-tier goodput, scraping per-pod vLLM metrics, and monitoring/cleaning up temporary Kubernetes `llm-d` deployments.
- `pyproject.toml`, `.yamllint.yaml`, and `.githooks/pre-commit` configure Python (Ruff) and minimal YAML (`yamllint`) linting for pre-commit.
- `docs/` holds persistent optimization studies (such as `docs/qwen3-6-goodput/`) with split roadmap, diagnosis, methodology, and results logs.
- `data/` is available for local benchmark datasets (ignored by Git). Generated run files are written under `results/`.

## Execution

Use the Docker client or a local Python environment with vLLM installed. Model inference takes place at the configured remote endpoint. Build the image when its dependencies or `Dockerfile` change:

```bash
docker build -t vllm-benchmark:0.36.0 .
```

Inspect the deployment or preview the command:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 --inspect
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 --dry-run
```

Execute the configured benchmark:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0
```

The repository is mounted at `/work`, so changes to the Python runner and YAML are available to the existing image immediately. Use `--config /work/<file>.yaml` for alternative workloads.

## Experiment tracking and deployment metadata

- Configure the MLflow tracking URI and experiment name via YAML or `MLFLOW_TRACKING_URI`. Run names include the served model ID followed by the workload label.
- Capture benchmark parameters, all aggregate numeric vLLM results, and the full available `/server_info?config_format=json` configuration, environment, and system information. Retain the `/v1/models`, `/version`, and `/metrics` inspection fallback for deployments with server-info disabled.
- Keep the native result JSON, execution log, resolved YAML, deployment snapshot, and command in the run's result directory.
- Read endpoint API keys from environment variables or the ignored `.env` file. Keep credentials out of source, Docker images, tracked configurations, logs, and artifacts. Preserve TLS verification for MLflow and other external services.

## Kubernetes benchmarking conventions

- Benchmark a single GPU node with one vLLM serving pod for single-node OFAT tuning, or pin fixed replica counts (`N/N` on dedicated GPU nodes) for fair iso-GPU horizontal vs. vertical scaling comparisons. Disable dynamic horizontal autoscaling and scale-to-zero during measurements.
- When configuring vLLM via `--config /etc/vllm/config.yaml`, remember that vLLM's YAML loader omits `false` booleans rather than emitting `--no-<flag>`. Disable default-true flags (such as `enable-prefix-caching` or `enable-chunked-prefill`) by dropping `<flag>` and setting `no-<flag>: true`, and verify effective settings with `--inspect`.
- Verify replica counts and pod/node identities throughout each run; treat runs interrupted by pod restarts or rescheduling as invalid.
- Clean up temporary benchmark releases after use (including failed or interrupted runs) and verify no leftover GPU pods or routing resources remain.

## Development and verification

Use the `vllm-benchmark:0.36.0` Docker image (or a local venv) for Python development, verification, and benchmark execution. Mount the repository at `/work` and use `--entrypoint python` to run Python commands directly.

- Use the native vLLM benchmark CLI and keep workload-specific options configurable through YAML. Preserve existing result formats and retry or failure handling.
- Preserve native Hydra config-object override semantics, including parsing, typing, escaping, interpolation syntax, and merge behavior. Keep the runner's documented scope and Pydantic validation intact.
- Enable the repository pre-commit hook once per clone with `git config core.hooksPath .githooks`. The hook runs Ruff on staged Python files and `yamllint` on staged YAML files using local tools if present or the `vllm-benchmark:0.36.0` Docker image (`BENCH_IMAGE`) otherwise. Tests (`pytest`) are intentionally excluded from pre-commit; run them separately.
- Run the pytest suite when modifying the runner or workload generation. Tests use mocks, synthetic inputs, temporary files, and a local MLflow tracking store.
- Run quick checks in the Docker image:

  ```bash
  .githooks/pre-commit --all
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" --entrypoint python vllm-benchmark:0.36.0 -m py_compile /work/benchmark.py
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" --entrypoint python vllm-benchmark:0.36.0 -m pytest
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" vllm-benchmark:0.36.0 --dry-run
  ```

- For live end-to-end verification, use a small workload (e.g., two short requests) with `++mlflow.run_type=smoke`.
- Update `README.md` when the benchmark configuration or execution workflow changes.
