"""Generate production-like token lengths and synthetic prompts for vLLM."""

import csv
import json
import math

import numpy as np
from scipy.optimize import least_squares


PROBABILITIES = np.array([0, 0.5, 0.95, 0.99, 1])


def read_profile(path):
    """Pool per-second aggregates, weighting token statistics by request count."""
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Empty production statistics: {path}")

    def column(name, data=rows):
        try:
            values = np.array([float(row[name]) for row in data])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or invalid production statistics: {name}") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite production statistics: {name}")
        return values

    rates = column("mean_rps")
    rate_std = column("std_rps")
    weights = column("total_requests")
    if np.any(rates < 0) or np.any(rate_std < 0) or np.any(weights < 0) or not weights.sum():
        raise ValueError("Production statistics must contain nonnegative rates and positive total requests.")
    active = [row for row, weight in zip(rows, weights) if weight > 0]
    weights = weights[weights > 0]

    def average(values):
        return float(np.average(values, weights=weights))

    profile = {
        "mean_rps": float(rates.mean()),
        "std_rps": float(np.sqrt(np.mean(rate_std**2 + rates**2) - rates.mean()**2)),
    }
    means, deviations = {}, {}
    for kind in ("input", "output"):
        means[kind] = column(f"mean_{kind}", active)
        deviations[kind] = column(f"std_{kind}", active)
        mean = average(means[kind])
        std = math.sqrt(max(0, average(deviations[kind]**2 + means[kind]**2) - mean**2))
        percentiles = {f"p{p}": average(column(f"p{p}_{kind}", active)) for p in (50, 95, 99)}
        if np.any(means[kind] < 1) or np.any(deviations[kind] < 0) or not (
            1 <= percentiles["p50"] <= percentiles["p95"] <= percentiles["p99"]
        ):
            raise ValueError(f"Invalid {kind} token statistics.")
        profile[kind] = {"mean": mean, "std": std, **percentiles}

    # A missing within-second correlation contributes zero covariance. Include
    # covariance between the per-second means when pooling the groups.
    correlations = np.array([float(row.get("input_output_correlation") or 0) for row in active])
    correlations = np.where(np.isfinite(correlations), correlations, 0)
    covariance = average(correlations * deviations["input"] * deviations["output"]
                         + means["input"] * means["output"])
    covariance -= profile["input"]["mean"] * profile["output"]["mean"]
    std_product = profile["input"]["std"] * profile["output"]["std"]
    profile["input_output_correlation"] = float(np.clip(covariance / std_product, -1, 1)) if std_product else 0.0
    return profile


def prefix_cache_quantiles(settings):
    """Validate the static empirical inverse CDF and prefix reuse controls."""
    for key in ("num_prefixes", "sampling_interval_seconds"):
        value = settings.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"simulation.prefix_cache.{key} must be a positive integer.")
    try:
        anchors = sorted((float(p), float(rate)) for p, rate in
                         settings["hit_rate_percentiles"].items())
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError("simulation.prefix_cache.hit_rate_percentiles must map percentiles to percentages.") from exc
    if (len(anchors) < 2 or anchors[0][0] != 0 or anchors[-1][0] != 100
            or any(not (0 <= p <= 100 and 0 <= rate <= 100) for p, rate in anchors)
            or any(p >= next_p or rate > next_rate
                   for (p, rate), (next_p, next_rate) in zip(anchors, anchors[1:]))):
        raise ValueError("simulation.prefix_cache.hit_rate_percentiles must increase from 0 to 100 with nondecreasing hit rates in [0, 100].")
    return np.array(anchors).T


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


def configure_workload(config, config_dir, output_dir):
    """Resolve the number of requests and the native CLI flags for a simulation."""
    simulation = config["simulation"]
    if not isinstance(simulation, dict):
        raise ValueError("simulation must be a YAML mapping.")
    if not simulation.get("data_path"):
        raise ValueError("simulation requires data_path.")
    source = (config_dir / simulation["data_path"]).resolve()
    profile = read_profile(source)
    benchmark = config["benchmark"]
    duration = simulation.get("duration_seconds")
    if duration is not None:
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("simulation.duration_seconds must be positive and finite.")
    dataset = benchmark.get("dataset-name") or "custom"
    if dataset not in ("custom", "burstgpt"):
        raise ValueError("simulation requires benchmark.dataset-name: custom or burstgpt.")
    prefix_cache = simulation.get("prefix_cache", {})
    if not isinstance(prefix_cache, dict) or not isinstance(prefix_cache.get("enabled", False), bool):
        raise ValueError("simulation.prefix_cache must be a mapping with a boolean enabled flag.")
    if prefix_cache.get("enabled"):
        if dataset != "custom":
            raise ValueError("Prefix cache simulation requires benchmark.dataset-name: custom.")
        if has_positive_vllm_warmups(benchmark):
            raise ValueError(
                "Prefix cache simulation cannot be combined with benchmark.num-warmups > 0 "
                "because vllm bench serve repeats the first dataset prompt as warmup; "
                "use the top-level warmup section instead."
            )
        prefix_cache_quantiles(prefix_cache)
        benchmark["disable-shuffle"] = True
    for flag in ("ramp-up-strategy", "ramp-up-start-rps", "ramp-up-end-rps", "output-len"):
        if benchmark.get(flag) is not None:
            raise ValueError(f"simulation manages the workload; omit benchmark.{flag}.")
    if benchmark.get("custom-output-len") not in (None, -1):
        raise ValueError("simulation requires benchmark.custom-output-len: -1 or omission.")
    extra_body = benchmark.get("extra-body") or {}
    if isinstance(extra_body, str):
        extra_body = json.loads(extra_body)
    if not isinstance(extra_body, dict):
        raise ValueError("benchmark.extra-body must be a JSON object.")
    if {"max_tokens", "max_completion_tokens"} & extra_body.keys():
        raise ValueError("simulation manages output lengths; omit max_tokens and "
                         "max_completion_tokens from benchmark.extra-body.")
    rate = benchmark.get("request-rate")
    rate = profile["mean_rps"] if rate is None else float(rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("simulation requires a positive finite request rate.")
    count = benchmark.get("num-prompts")
    if count is None:
        if duration is None:
            raise ValueError("Set simulation.duration_seconds or benchmark.num-prompts.")
        count = round(duration * rate)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("simulation requires a positive integer num-prompts (explicit or calculated).")
    seed = benchmark.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("simulation seed must be an integer between 0 and 2**32 - 1.")
    simulation["data_path"] = str(source)
    if duration is not None:
        simulation["duration_seconds"] = duration
    simulation["arrival_window_seconds"] = count / rate
    dataset_file = "workload.jsonl" if dataset == "custom" else "workload.csv"
    benchmark.update({"dataset-name": dataset, "dataset-path": str(output_dir / dataset_file),
                      "num-prompts": count, "request-rate": rate, "seed": seed})
    if dataset == "custom":
        if benchmark.get("skip-tokenizer-init"):
            raise ValueError("simulation requires a tokenizer to generate synthetic prompts.")
        benchmark.update({"custom-output-len": -1, "skip-chat-template": True})
    return profile


def deployment_context_limit(benchmark, deployment):
    """Resolve the context limit of the model used by the benchmark."""
    model_name = benchmark.get("served-model-name") or benchmark["model"]
    models = deployment.get("models", {}).get("data", [])
    for model in models:
        if model.get("id") == model_name:
            limit = model.get("max_model_len")
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 1:
                return limit
    limit = deployment.get("server_info", {}).get("model_config", {}).get("max_model_len")
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 1:
        return limit
    raise ValueError(f"Cannot determine max_model_len for {model_name} from deployment metadata.")


def fit_quantiles(stats):
    """Interpolate the reported quantiles, fitting curvature and the unknown upper tail."""
    if stats["std"] == 0:
        return lambda u: np.full_like(u, stats["mean"])
    anchors = np.array([1, stats["p50"], stats["p95"], stats["p99"]])
    widths = np.diff(PROBABILITIES)
    target = np.array([stats["mean"], stats["std"]])
    # Extrapolate at least the last measured quantile slope into the top 1%.
    min_tail = 1 + max(1, (anchors[-1] - anchors[-2]) / 4) / anchors[-1]

    def moments(parameters):
        power, tail = parameters
        bounds = np.append(anchors, anchors[-1] * tail)
        lower, span = bounds[:-1], np.diff(bounds)
        mean = np.dot(widths, lower + span / (power + 1))
        second = np.dot(widths, lower**2 + 2 * lower * span / (power + 1) + span**2 / (2 * power + 1))
        return np.array([mean, np.sqrt(max(0, second - mean**2))])

    fit = least_squares(lambda p: moments(p) / target - 1,
                        [2, min_tail + 0.1], bounds=([0.05, min_tail], [100, np.inf]))
    power, tail = fit.x
    bounds = np.append(anchors, anchors[-1] * tail)

    def quantile(u):
        band = np.searchsorted(PROBABILITIES[1:], u, side="right").clip(0, 3)
        fraction = (u - PROBABILITIES[band]) / widths[band]
        return bounds[band] + np.diff(bounds)[band] * fraction**power

    return quantile


def summarize_lengths(inputs, outputs):
    inputs, outputs = np.asarray(inputs), np.asarray(outputs)
    if len(inputs) != len(outputs):
        raise ValueError("Expected paired input and output token lengths.")
    valid = (inputs > 0) & (outputs > 0)
    inputs, outputs = inputs[valid], outputs[valid]
    summary = {"num_requests": int(len(inputs))}
    if not len(inputs):
        return summary
    for kind, values in (("input", inputs), ("output", outputs)):
        summary[kind] = {"mean": float(values.mean()), "std": float(values.std()),
                         **{f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)},
                         "max": int(values.max())}
    summary["input_output_correlation"] = (
        float(np.corrcoef(inputs, outputs)[0, 1]) if inputs.std() and outputs.std() else None
    )
    return summary


def write_workload(profile, count, seed, output_dir, max_model_len):
    input_quantile = fit_quantiles(profile["input"])
    output_quantile = fit_quantiles(profile["output"])
    rng = np.random.default_rng(seed)
    target_corr = profile["input_output_correlation"]
    # A mixture of independent and shared (or reversed) quantiles preserves
    # both marginals while approximating the reported Pearson correlation.
    grid = (np.arange(10000) + 0.5) / 10000
    paired_grid = 1 - grid if target_corr < 0 else grid
    grid_inputs, grid_outputs = input_quantile(grid), output_quantile(paired_grid)
    max_corr = abs(np.corrcoef(grid_inputs, grid_outputs)[0, 1]) if grid_inputs.std() and grid_outputs.std() else 0
    fraction = min(1, abs(target_corr) / max_corr) if max_corr else 0

    def sample_pairs(size, stratified):
        u = (rng.permutation(size) + rng.random(size)) / size if stratified else rng.random(size)
        v = rng.random(size)
        coupled = rng.random(size) < fraction
        v[coupled] = 1 - u[coupled] if target_corr < 0 else u[coupled]
        if stratified:
            v[np.argsort(v)] = (np.arange(size) + rng.random(size)) / size
        inputs = np.maximum(1, np.rint(input_quantile(u)).astype(np.int64))
        outputs = np.maximum(1, np.rint(output_quantile(v)).astype(np.int64))
        return inputs, outputs

    # Stratify the initial sample to represent the long-request tail. Replace
    # oversized pairs with fresh draws from the same joint distribution.
    inputs, outputs = sample_pairs(count, stratified=True)
    rejected = 0
    oversized = inputs > max_model_len - outputs
    for _ in range(1000):
        if not oversized.any():
            break
        num_oversized = int(oversized.sum())
        rejected += num_oversized
        inputs[oversized], outputs[oversized] = sample_pairs(num_oversized, stratified=False)
        oversized = inputs > max_model_len - outputs
    if oversized.any():
        raise ValueError(f"Unable to sample {count} requests fitting max_model_len={max_model_len}. "
                         "The production profile may be incompatible with the deployment context limit.")
    with (output_dir / "workload.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Model", "Request tokens", "Response tokens"])
        # BurstGPT expects GPT-4 in its Model column and positional token counts.
        writer.writerows((i, "GPT-4", int(inp), int(out)) for i, (inp, out) in enumerate(zip(inputs, outputs)))
    return {"source": profile, "generated": summarize_lengths(inputs, outputs),
            "max_model_len": max_model_len, "rejected_pairs": rejected}


def write_prompts(benchmark, output_dir, prefix_cache=None):
    """Materialize sampled lengths with vLLM's native token-length correction."""
    from vllm.benchmarks.datasets.datasets import gen_prompt_decode_to_target_len
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(benchmark.get("tokenizer") or benchmark["model"],
                              tokenizer_mode=benchmark.get("tokenizer-mode") or "auto",
                              trust_remote_code=benchmark.get("trust-remote-code", False))
    allowed = np.setdiff1d(np.arange(tokenizer.vocab_size), tokenizer.all_special_ids)
    rng = np.random.default_rng(benchmark["seed"])
    cache_enabled = bool(prefix_cache and prefix_cache.get("enabled"))
    if cache_enabled:
        probabilities, hit_rates = prefix_cache_quantiles(prefix_cache)
        # Keep cohort targets independent of the number of requests and prefix slots.
        target_seed, slot_seed = np.random.SeedSequence(benchmark["seed"]).spawn(2)
        target_rng = np.random.Generator(np.random.PCG64(target_seed))
        slot_rng = np.random.default_rng(slot_seed)
        prefixes = [None] * prefix_cache["num_prefixes"]
        interval_seconds = prefix_cache["sampling_interval_seconds"]
        last_interval = -1
        sampled_intervals = 0
        requested_tokens = reused_tokens = total_tokens = 0
    # For chat endpoints, account for the template the server adds to the text.
    overhead = 0
    if benchmark["backend"] == "openai-chat":
        extra_body = benchmark.get("extra-body") or {}
        if isinstance(extra_body, str):
            extra_body = json.loads(extra_body)
        template_kwargs = extra_body.get("chat_template_kwargs") or {}
        if getattr(tokenizer, "chat_template", None):
            empty_chat = tokenizer.apply_chat_template([{"role": "user", "content": ""}],
                                                       tokenize=False, add_generation_prompt=True,
                                                       **template_kwargs)
            overhead = len(tokenizer.encode(empty_chat, add_special_tokens=False))
    with (output_dir / "workload.csv").open(newline="") as source, \
            (output_dir / "workload.jsonl").open("w", encoding="utf-8") as destination:
        for index, row in enumerate(csv.DictReader(source)):
            length = max(1, int(row["Request tokens"]) - overhead)
            token_ids = rng.choice(allowed, size=length).tolist()
            prefix = []
            if cache_enabled:
                interval = int(index / benchmark["request-rate"] / interval_seconds)
                if interval != last_interval:
                    # Each uniform float consumes one PCG64 draw. Skip empty
                    # cohorts so the draw stays tied to its nominal interval.
                    target_rng.bit_generator.advance(interval - last_interval - 1)
                    interval_target = float(np.interp(target_rng.uniform(0, 100), probabilities, hit_rates))
                    last_interval = interval
                    sampled_intervals += 1
                target = min(length, round(length * interval_target / 100))
                slot = int(slot_rng.integers(len(prefixes)))
                previous = prefixes[slot]
                if target and previous is not None:
                    prefix = previous[:target]
                    token_ids[:len(prefix)] = prefix
                requested_tokens += target
            prompt, actual_tokens, _ = gen_prompt_decode_to_target_len(tokenizer, token_ids, length, rng=rng)
            if cache_enabled:
                # Count the common prefix after decode/encode correction, which
                # can alter token boundaries near the suffix.
                common = next((i for i, (a, b) in enumerate(zip(prefix, actual_tokens)) if a != b),
                              min(len(prefix), len(actual_tokens)))
                reused_tokens += common
                total_tokens += len(actual_tokens)
                if previous is None or (common and len(actual_tokens) > len(previous)):
                    prefixes[slot] = actual_tokens
            destination.write(json.dumps({"prompt": prompt, "output_tokens": int(row["Response tokens"])},
                                         ensure_ascii=False) + "\n")
    if cache_enabled:
        return {"target_shared_token_pct": 100 * requested_tokens / total_tokens if total_tokens else 0,
                "generated_shared_token_pct": 100 * reused_tokens / total_tokens if total_tokens else 0,
                "sampled_intervals": sampled_intervals}
