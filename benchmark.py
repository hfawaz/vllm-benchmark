#!/usr/bin/env python3
"""Run vllm bench serve with a YAML configuration and track it in MLflow."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import secrets
import shlex
import shutil
import ssl
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import yaml
from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from hydra.errors import HydraException
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, field_validator


ROOT = Path(__file__).resolve().parent
MANAGED_FLAGS = {"base-url", "host", "port", "insecure", "save-result", "result-dir",
                 "result-filename", "append-result"}
RESULT_PARAMS = {"date", "backend", "endpoint_type", "label", "model_id", "tokenizer_id", "num_prompts",
                 "request_rate", "burstiness", "max_concurrency", "ramp_up_strategy",
                 "ramp_up_start_rps", "ramp_up_end_rps", "dataset_name", "seed"}
CACHE_METRIC_FIELDS = (
    "gpu_memory_utilization", "enable_prefix_caching", "block_size", "cache_dtype",
    "num_gpu_blocks", "mamba_cache_dtype", "mamba_cache_mode",
)
CREDENTIAL_FIELDS = (
    "api_key", "api_token", "hf_token", "access_token", "auth_token", "refresh_token",
    "password", "passwd", "secret", "secret_key", "client_secret", "private_key",
    "access_key", "access_key_id", "secret_access_key", "credentials", "authorization",
)
WARMUP_WORDS = (
    "amber", "anchor", "apple", "apron", "arrow", "atlas", "badge", "baker",
    "basin", "bench", "berry", "birch", "blade", "bloom", "board", "breeze",
    "brick", "brook", "brush", "cabin", "cable", "camel", "canal", "canoe",
    "cedar", "chalk", "chart", "chess", "cider", "cliff", "clock", "cloud",
    "clover", "coach", "coast", "coral", "crane", "creek", "crest", "crown",
    "daisy", "delta", "drift", "eagle", "ember", "fable", "ferry", "field",
    "finch", "flame", "flint", "flora", "flute", "forge", "frost", "glade",
    "gleam", "globe", "grain", "grape", "grove", "haven", "hazel", "heron",
)


class RunnerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class TargetSettings(RunnerSettings):
    api_base_url: StrictStr
    api_key_env: StrictStr = "OPENAI_API_KEY"
    insecure: StrictBool = False

    @field_validator("api_base_url")
    @classmethod
    def validate_api_base_url(cls, value):
        value = value.rstrip("/")
        if not value.endswith("/v1") or not value.startswith(("https://", "http://")):
            raise ValueError("must be an HTTP(S) URL ending in /v1")
        return value


class MLflowSettings(RunnerSettings):
    tracking_uri: StrictStr | None = None
    experiment_name: StrictStr
    run_name: StrictStr | None = None
    run_type: Literal["benchmark", "smoke"] = "benchmark"
    tags: dict[StrictStr, StrictStr] = Field(default_factory=dict)
    upload_artifacts: StrictBool = True

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value):
        for key in value:
            if not key.strip():
                raise ValueError("tag names must be non-empty strings")
            if key == "run_type":
                raise ValueError("use mlflow.run_type instead of mlflow.tags.run_type")
        return value


class PrefixCacheSettings(RunnerSettings):
    enabled: StrictBool = False
    num_prefixes: StrictInt | None = None
    sampling_interval_seconds: StrictInt | None = None
    hit_rate_percentiles: dict[StrictStr | StrictInt | StrictFloat, StrictFloat] | None = None


class SimulationSettings(RunnerSettings):
    data_path: StrictStr
    prefix_cache: PrefixCacheSettings | None = None
    duration_seconds: StrictFloat | None = None
    # Resolved configurations may include these runner-generated values.
    arrival_window_seconds: StrictFloat | None = None
    max_model_len: StrictInt | None = None


class WarmupSettings(RunnerSettings):
    num_requests: StrictInt = 0
    input_tokens: StrictInt = 64
    output_tokens: StrictInt = 16

    @field_validator("num_requests")
    @classmethod
    def validate_num_requests(cls, value):
        if value < 0:
            raise ValueError("must be a non-negative integer")
        return value

    @field_validator("input_tokens", "output_tokens")
    @classmethod
    def validate_positive_tokens(cls, value):
        if value < 1:
            raise ValueError("must be a positive integer")
        return value


class BenchmarkConfig(RunnerSettings):
    target: TargetSettings
    mlflow: MLflowSettings
    benchmark: dict[str, Any]
    warmup: WarmupSettings | None = None
    simulation: SimulationSettings | None = None
    output_dir: StrictStr = "results"


SIMULATION_RESOLVED_FIELDS = {"arrival_window_seconds", "max_model_len"}


def normalize_benchmark_flags(config):
    if isinstance(config.get("benchmark"), dict):
        if any(not isinstance(key, str) for key in config["benchmark"]):
            raise ValueError("Benchmark flag names must be strings.")
        config["benchmark"] = {key.replace("_", "-"): value for key, value in config["benchmark"].items()}


def normalize_override(override):
    """Keep underscore aliases for native benchmark flags."""
    key, separator, value = override.partition("=")
    path = key.lstrip("+~")
    parts = path.split(".")
    if parts[0] not in BenchmarkConfig.model_fields:
        raise ValueError(f"Unknown configuration override: {path}")
    if parts[0] == "simulation" and len(parts) > 1 and parts[1] in SIMULATION_RESOLVED_FIELDS:
        raise ValueError(f"Runner-managed configuration override: {path}")
    if parts[0] == "benchmark" and len(parts) > 1:
        parts[1] = parts[1].replace("_", "-")
        key = key[:len(key) - len(path)] + ".".join(parts)
    return key + separator + value


def apply_overrides(config, overrides):
    """Compose with Hydra while retaining the runner's plain YAML interface."""
    if not overrides:
        return config
    # Hydra reserves these keys for its own configuration machinery.
    if {"hydra", "defaults"} & config.keys():
        raise ValueError("Unknown runner configuration key: hydra or defaults")
    overrides = [normalize_override(override) for override in overrides]
    store = ConfigStore.instance()
    try:
        with initialize(version_base="1.3", config_path=None, job_name="benchmark"):
            for override in overrides:
                key = override.partition("=")[0].lstrip("+~")
                benchmark = config.get("benchmark")
                if key.startswith("benchmark.extra-body.") and isinstance(benchmark, dict):
                    extra_body = benchmark.get("extra-body")
                    if isinstance(extra_body, str):
                        try:
                            extra_body = json.loads(extra_body)
                        except json.JSONDecodeError as exc:
                            raise ValueError("benchmark.extra-body must be a JSON object for nested overrides.") from exc
                        if not isinstance(extra_body, dict):
                            raise ValueError("benchmark.extra-body must be a JSON object for nested overrides.")
                        benchmark["extra-body"] = extra_body
                # Compose each override in order so JSON-string request bodies can
                # be converted before a later nested override.
                # Keep PyYAML objects (e.g. dates) in the supplied config.
                node = OmegaConf.create(config, flags={"allow_objects": True})
                store.store(name="vllm_benchmark_config", node=node)
                result = compose(config_name="vllm_benchmark_config", overrides=[override])
                updated = OmegaConf.to_container(result, resolve=False)
                if key == "simulation" and isinstance(updated.get("simulation"), dict):
                    previous = config.get("simulation") or {}
                    for field in SIMULATION_RESOLVED_FIELDS & updated["simulation"].keys():
                        if field not in previous or previous[field] != updated["simulation"][field]:
                            raise ValueError(f"Runner-managed configuration override: simulation.{field}")
                config = updated
                normalize_benchmark_flags(config)
            # Report Hydra missing values before constructing a vLLM command.
            return OmegaConf.to_container(
                OmegaConf.create(config, flags={"allow_objects": True}),
                resolve=False, throw_on_missing=True,
            )
    except (HydraException, OmegaConfBaseException, TypeError) as exc:
        raise ValueError(f"Invalid configuration override: {exc}") from exc


def has_positive_vllm_warmups(benchmark):
    value = benchmark.get("num-warmups")
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, str):
        try:
            return float(value) > 0
        except ValueError:
            return False
    return False


def load_config(path, overrides=()):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping.")
    normalize_benchmark_flags(config)
    config = apply_overrides(config, overrides)
    if "simulation" in config and config["simulation"] is None:
        raise ValueError("simulation must be a YAML mapping.")
    validated = BenchmarkConfig.model_validate(config)
    conflicts = MANAGED_FLAGS.intersection(config["benchmark"])
    if conflicts:
        raise ValueError(f"Runner-managed flags cannot be set in benchmark: {', '.join(sorted(conflicts))}")
    config["target"]["api_base_url"] = validated.target.api_base_url
    config["benchmark"].setdefault("endpoint", "/v1/chat/completions")
    config["benchmark"].setdefault("backend", "openai-chat")
    config["mlflow"].setdefault("upload_artifacts", validated.mlflow.upload_artifacts)
    config["mlflow"].setdefault("run_type", validated.mlflow.run_type)
    config["mlflow"].setdefault("tags", dict(validated.mlflow.tags))
    if validated.warmup is not None:
        config["warmup"].setdefault("num_requests", validated.warmup.num_requests)
        config["warmup"].setdefault("input_tokens", validated.warmup.input_tokens)
        config["warmup"].setdefault("output_tokens", validated.warmup.output_tokens)
    has_vllm_warmups = has_positive_vllm_warmups(config["benchmark"])
    if has_vllm_warmups and validated.warmup and validated.warmup.num_requests > 0:
        raise ValueError(
            "Cannot combine runner warmup with benchmark.num-warmups > 0; "
            "set benchmark.num-warmups=0 or disable warmup."
        )
    if (
        has_vllm_warmups
        and validated.simulation
        and validated.simulation.prefix_cache
        and validated.simulation.prefix_cache.enabled
    ):
        raise ValueError(
            "simulation.prefix_cache cannot be combined with benchmark.num-warmups > 0 "
            "because vllm bench serve repeats the first dataset prompt as warmup; "
            "use the top-level warmup section instead."
        )
    return config


def build_ssl_context(insecure):
    context = ssl.create_default_context()
    if insecure:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def build_warmup_prompt(input_tokens):
    """Build a unique random prompt disjoint from benchmark datasets and prior warmups."""
    rng = secrets.SystemRandom()
    # A fresh UUID at the start guarantees block 0 never collides in the prefix cache.
    nonce = f"warmup-{uuid4().hex}"
    filler_count = max(0, input_tokens - 16)
    if not filler_count:
        return nonce
    return f"{nonce} " + " ".join(rng.choice(WARMUP_WORDS) for _ in range(filler_count))


def run_warmup(config, api_key, log=None):
    """Send isolated random warmup requests before invoking vllm bench serve."""
    warmup = config.get("warmup")
    if not warmup or not warmup.get("num_requests"):
        return
    num_requests = warmup["num_requests"]
    input_tokens = warmup.get("input_tokens", 64)
    output_tokens = warmup.get("output_tokens", 16)
    target = config["target"]
    benchmark = config["benchmark"]
    endpoint = benchmark.get("endpoint") or "/v1/chat/completions"
    if not endpoint.startswith("/"):
        endpoint = f"/{endpoint}"
    url = f"{target['api_base_url'].removesuffix('/v1')}{endpoint}"
    model_name = benchmark.get("served-model-name") or benchmark["model"]
    extra_body = benchmark.get("extra-body") or {}
    if isinstance(extra_body, str):
        extra_body = json.loads(extra_body)
    if not isinstance(extra_body, dict):
        raise ValueError("benchmark.extra-body must be a JSON object.")
    is_chat = endpoint.endswith("/chat/completions") or benchmark.get("backend") == "openai-chat"
    context = build_ssl_context(target.get("insecure", False))
    max_concurrency = benchmark.get("max-concurrency")
    if isinstance(max_concurrency, int) and not isinstance(max_concurrency, bool) and max_concurrency > 0:
        workers = min(num_requests, max_concurrency)
    else:
        workers = min(num_requests, 8)

    def emit(message):
        line = redact(message, api_key)
        print(line, flush=True)
        if log is not None:
            log.write(line + "\n")
            log.flush()

    def send_one():
        payload = dict(extra_body)
        payload.pop("max_completion_tokens", None)
        payload.pop("stream_options", None)
        payload["model"] = model_name
        payload["max_tokens"] = output_tokens
        payload["stream"] = False
        if benchmark.get("ignore-eos"):
            payload["ignore_eos"] = True
        prompt = build_warmup_prompt(input_tokens)
        if is_chat:
            payload["messages"] = [{"role": "user", "content": prompt}]
        else:
            payload["prompt"] = prompt
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=120, context=context) as response:
            response.read()

    emit(
        f"Running {num_requests} isolated warmup request(s) "
        f"(~{input_tokens} input / {output_tokens} output tokens)..."
    )
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(send_one) for _ in range(num_requests)]
            for future in futures:
                future.result()
    except Exception as exc:
        message = redact(f"Isolated warmup failed: {exc}", api_key)
        emit(message)
        raise RuntimeError(message) from exc
    elapsed = time.monotonic() - started
    emit(f"Isolated warmup completed ({num_requests}/{num_requests}) in {elapsed:.2f}s.")


def get_json(url, api_key, context):
    request = Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urlopen(request, timeout=15, context=context) as response:
        return json.load(response)


def redact_server_info(value):
    """Preserve the full configuration while removing credential values."""
    if isinstance(value, list):
        return [redact_server_info(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = key.lower().replace("-", "_")
            is_credential = name == "token" or any(
                name == field or name.endswith(f"_{field}") for field in CREDENTIAL_FIELDS
            )
            if is_credential and item is not None and not isinstance(item, bool):
                result[key] = "[REDACTED]"
            else:
                result[key] = redact_server_info(item)
        return result
    return value


def inspect_deployment(config, api_key):
    target = config["target"]
    api_base = target["api_base_url"]
    server_base = api_base.removesuffix("/v1")
    context = build_ssl_context(target.get("insecure", False))
    info = {}
    for name, url in (
        ("models", f"{api_base}/models"),
        ("version", f"{server_base}/version"),
        ("server_info", f"{server_base}/server_info?config_format=json"),
    ):
        try:
            data = get_json(url, api_key, context)
            if name == "models":
                info[name] = {"data": [
                    {key: model[key] for key in ("id", "root", "max_model_len", "owned_by") if key in model}
                    for model in data["data"]
                ]}
            elif name == "version":
                info[name] = data.get("version", "unknown")
            else:
                settings = data.get("vllm_config", data)
                if isinstance(settings, str):
                    settings = json.loads(settings)
                if not isinstance(settings, dict):
                    raise ValueError("Expected a JSON object from /server_info.")
                info[name] = redact_server_info(settings)
                for section in ("vllm_env", "system_env"):
                    if section in data:
                        info[section] = redact_server_info(data[section])
        except (URLError, TimeoutError, ValueError, KeyError, TypeError, AttributeError) as exc:
            info[f"{name}_error"] = str(exc)
            print(redact(f"Deployment {name}: {exc}", api_key), file=sys.stderr)
    # The ingress may expose Prometheus configuration gauges even when
    # the administrative /server_info route is disabled.
    try:
        from prometheus_client.parser import text_string_to_metric_families

        request = Request(f"{server_base}/metrics", headers={"Authorization": f"Bearer {api_key}"})
        with urlopen(request, timeout=15, context=context) as response:
            exposition = response.read().decode()
        info["cache_config"] = {
            f"engine_{sample.labels.get('engine', '0')}": {
                key: value for key, value in sample.labels.items()
                if key in CACHE_METRIC_FIELDS
            }
            for family in text_string_to_metric_families(exposition)
            for sample in family.samples if sample.name == "vllm:cache_config_info"
        }
    except (URLError, TimeoutError, ValueError) as exc:
        info["metrics_error"] = str(exc)
    return info


def build_command(config, output_dir):
    target = config["target"]
    command = ["vllm", "bench", "serve", "--base-url", target["api_base_url"].removesuffix("/v1")]
    if target.get("insecure", False):
        command.append("--insecure")
    for name, value in config["benchmark"].items():
        if value is None or value is False:
            continue
        command.append(f"--{name}")
        if value is True:
            continue
        if isinstance(value, list):
            command.extend(str(item) for item in value)
        elif isinstance(value, dict):
            command.append(json.dumps(value, separators=(",", ":")))
        else:
            command.append(str(value))
    command.extend(["--save-result", "--result-dir", str(output_dir), "--result-filename", "benchmark.json"])
    return command


def flatten(mapping, prefix=""):
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            yield from flatten(value, name)
        else:
            yield name, value


def as_param(value):
    if isinstance(value, (dict, list, bool)) or value is None:
        return json.dumps(value)
    return str(value)


def result_metrics(result):
    metrics = {
        key: float(value)
        for key, value in flatten(result)
        if key not in RESULT_PARAMS and isinstance(value, (int, float))
        and not isinstance(value, bool) and math.isfinite(value)
    }
    if {"request_goodput", "duration", "completed", "failed"} <= metrics.keys():
        total_requests = metrics["completed"] + metrics["failed"]
        if total_requests > 0 and metrics["duration"] > 0:
            # vLLM reports qualifying requests divided by the benchmark duration.
            good_requests = round(metrics["request_goodput"] * metrics["duration"])
            metrics["goodput_attainment_pct"] = 100 * good_requests / total_requests
    return metrics


def redact(text, api_key):
    return text.replace(api_key, "[REDACTED]") if api_key else text


def run_benchmark(config, deployment, api_key, output_dir, workload_profile=None):
    import mlflow

    if not shutil.which("vllm"):
        raise RuntimeError("vllm is not on PATH. Install vLLM in the benchmark environment (see README.md).")
    benchmark = config["benchmark"]
    if not benchmark.get("model"):
        models = deployment.get("models", {}).get("data", [])
        if not models:
            raise RuntimeError("No served model discovered. Check ingress access or set benchmark.model explicitly.")
        benchmark["model"] = models[0]["id"]
    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = "unknown"
    config["mlflow"]["tracking_uri"] = os.environ.get("MLFLOW_TRACKING_URI") or config["mlflow"].get("tracking_uri")
    if not config["mlflow"]["tracking_uri"]:
        raise ValueError("Set mlflow.tracking_uri or MLFLOW_TRACKING_URI.")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    experiment = mlflow.set_experiment(config["mlflow"]["experiment_name"])
    model_name = benchmark.get("served-model-name") or benchmark["model"]
    workload_name = config["mlflow"].get("run_name")
    run_name = f"{model_name} - {workload_name}" if workload_name else model_name
    command = build_command(config, output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    workload_summary = None
    if workload_profile is not None:
        from workload import deployment_context_limit, summarize_lengths, write_workload, write_prompts

        max_model_len = deployment_context_limit(benchmark, deployment)
        config["simulation"]["max_model_len"] = max_model_len
        workload_summary = write_workload(workload_profile, benchmark["num-prompts"], benchmark["seed"],
                                          output_dir, max_model_len)
        if benchmark["dataset-name"] == "custom":
            prefix_summary = write_prompts(benchmark, output_dir, config["simulation"].get("prefix_cache"))
            if prefix_summary is not None:
                workload_summary["prefix_cache"] = prefix_summary
        (output_dir / "workload_stats.json").write_text(json.dumps(workload_summary, indent=2) + "\n")
    (output_dir / "config.yaml").write_text(redact(yaml.safe_dump(config, sort_keys=False), api_key))
    (output_dir / "deployment.json").write_text(redact(json.dumps(deployment, indent=2), api_key))
    (output_dir / "command.txt").write_text(redact(shlex.join(command), api_key) + "\n")
    params = {key: redact(as_param(value), api_key) for key, value in flatten(config)}
    params.update({f"deployment.{key}": redact(as_param(value), api_key) for key, value in flatten(deployment)
                   if key.startswith(("server_info.", "vllm_env.", "system_env.", "cache_config.", "version"))})
    for model in deployment.get("models", {}).get("data", []):
        if model.get("id") == benchmark["model"]:
            params.update({f"deployment.model.{key}": redact(as_param(value), api_key)
                           for key, value in model.items()})
    params["vllm_version"] = vllm_version
    params["vllm_base_url"] = config["target"]["api_base_url"].removesuffix("/v1")
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key

    tags = {
        key: redact(str(value), api_key)
        for key, value in (config["mlflow"].get("tags") or {}).items()
    }
    tags["run_type"] = config["mlflow"].get("run_type", "benchmark")

    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=run_name,
                          tags=tags) as run:
        print(f"MLflow run: {run.info.run_id}")
        print(f"Run URL: {mlflow.get_tracking_uri().rstrip('/')}/#/experiments/{experiment.experiment_id}/runs/{run.info.run_id}")
        print(f"Results: {output_dir}")
        mlflow.log_params(params)
        try:
            print(redact(shlex.join(command), api_key), flush=True)
            with (output_dir / "benchmark.log").open("w", encoding="utf-8") as log:
                run_warmup(config, api_key, log=log)
                with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1) as process:
                    for line in process.stdout:
                        line = redact(line, api_key)
                        print(line, end="", flush=True)
                        log.write(line)
                    return_code = process.wait()
            mlflow.log_metric("benchmark_exit_code", return_code)
            result_path = output_dir / "benchmark.json"
            if result_path.is_file():
                raw = redact(result_path.read_text(), api_key)
                result_path.write_text(raw)
                result = json.loads(raw)
                if workload_summary is not None and {"input_lens", "output_lens"} <= result.keys():
                    workload_summary["reported"] = summarize_lengths(result["input_lens"], result["output_lens"])
                    (output_dir / "workload_stats.json").write_text(json.dumps(workload_summary, indent=2) + "\n")
                metrics = result_metrics(result)
                if metrics:
                    mlflow.log_metrics(metrics)
                mlflow.log_params({f"result.{key}": as_param(value) for key, value in result.items()
                                   if key in RESULT_PARAMS})
                if result.get("completed") == 0:
                    raise RuntimeError("All benchmark requests failed.")
            elif return_code == 0:
                raise RuntimeError("vLLM finished without writing benchmark.json.")
            if return_code:
                raise RuntimeError(f"vllm bench serve exited with code {return_code}.")
        finally:
            if config["mlflow"].get("upload_artifacts", True):
                mlflow.log_artifacts(str(output_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmark.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview the command without network access.")
    mode.add_argument("--inspect", action="store_true", help="Query the ingress deployment only.")
    parser.add_argument("overrides", nargs="*", metavar="OVERRIDE", help="Hydra overrides: key=value, +key=value, ++key=value, ~key.")
    args = parser.parse_intermixed_args()
    config_path = args.config.resolve()
    config = load_config(config_path, args.overrides)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (config_path.parent / config.get("output_dir", "results") / f"{timestamp}-{uuid4().hex[:8]}").resolve()
    workload_profile = None
    if "simulation" in config and not args.inspect:
        from workload import configure_workload

        workload_profile = configure_workload(config, config_path.parent, output_dir)
    if args.dry_run:
        print(shlex.join(build_command(config, output_dir)))
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key_env = config["target"].get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(key_env)
    if not api_key:
        raise RuntimeError(f"Set {key_env} in your environment or .env file.")
    deployment = inspect_deployment(config, api_key)
    print(redact(json.dumps(deployment, indent=2), api_key))
    if not args.inspect:
        run_benchmark(config, deployment, api_key, output_dir, workload_profile)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Benchmark error: {error}")
