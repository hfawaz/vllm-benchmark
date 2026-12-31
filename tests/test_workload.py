"""Check production profile pooling, sampling, and prompt generation."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from benchmark import load_config
from workload import (
    configure_workload,
    deployment_context_limit,
    fit_quantiles,
    prefix_cache_quantiles,
    read_profile,
    summarize_lengths,
    write_prompts,
    write_workload,
)


def profile_row(rate, weight, input_mean, output_mean):
    row = {"mean_rps": rate, "std_rps": 1, "total_requests": weight,
           "input_output_correlation": 0.5}
    for kind, mean in (("input", input_mean), ("output", output_mean)):
        row.update({f"mean_{kind}": mean, f"std_{kind}": 2, f"p50_{kind}": mean,
                    f"p95_{kind}": mean + 3, f"p99_{kind}": mean + 5})
    return row


def write_profile(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "profile.csv"
        self.rows = [profile_row(2, 1, 10, 5), profile_row(4, 3, 20, 15),
                     profile_row(0, 0, 1000, 1000)]

    def test_weighted_token_moments_and_unweighted_request_rates(self):
        write_profile(self.path, self.rows)
        profile = read_profile(self.path)
        self.assertAlmostEqual(profile["mean_rps"], 2)
        self.assertAlmostEqual(profile["std_rps"], np.sqrt(11 / 3))
        self.assertEqual(profile["input"]["mean"], 17.5)
        self.assertEqual(profile["output"]["mean"], 12.5)
        self.assertAlmostEqual(profile["input"]["std"], np.sqrt(22.75))
        self.assertAlmostEqual(profile["output"]["std"], np.sqrt(22.75))
        self.assertEqual(profile["input"]["p50"], 17.5)
        self.assertEqual(profile["input"]["p95"], 20.5)
        self.assertEqual(profile["input"]["p99"], 22.5)
        self.assertAlmostEqual(profile["input_output_correlation"], 20.75 / 22.75)

    def test_zero_request_rows_without_token_stats(self):
        self.rows[-1] = {key: self.rows[-1][key] for key in ("mean_rps", "std_rps", "total_requests")}
        write_profile(self.path, self.rows)
        self.assertEqual(read_profile(self.path)["input"]["mean"], 17.5)

    def test_missing_correlation_uses_zero_within_group_covariance(self):
        self.rows[0]["input_output_correlation"] = ""
        self.rows[1]["input_output_correlation"] = "nan"
        write_profile(self.path, self.rows)
        self.assertAlmostEqual(read_profile(self.path)["input_output_correlation"], 18.75 / 22.75)

    def test_invalid_statistics_rejected(self):
        for field, value in (
            ("mean_rps", -1), ("std_rps", -1), ("total_requests", -1),
            ("mean_input", "invalid"), ("mean_input", "nan"),
            ("std_output", -1), ("p95_input", 0), ("p99_output", 0),
        ):
            with self.subTest(field=field, value=value):
                rows = copy.deepcopy(self.rows)
                rows[0][field] = value
                write_profile(self.path, rows)
                with self.assertRaises(ValueError):
                    read_profile(self.path)

    def test_empty_and_inactive_profile(self):
        self.path.write_text("mean_rps,total_requests\n")
        with self.assertRaisesRegex(ValueError, "Empty production statistics"):
            read_profile(self.path)
        write_profile(self.path, [profile_row(0, 0, 10, 5)])
        with self.assertRaisesRegex(ValueError, "positive total requests"):
            read_profile(self.path)


class WorkloadConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output_dir = self.root / "results"
        write_profile(self.root / "profile.csv", [profile_row(2, 1, 20, 10)])
        self.config = {"simulation": {"data_path": "profile.csv", "duration_seconds": 3},
                       "benchmark": {}}

    def configure(self):
        return configure_workload(self.config, self.root, self.output_dir)

    def test_duration_rate_and_custom_dataset_defaults(self):
        self.configure()
        self.assertEqual(self.config["benchmark"], {
            "dataset-name": "custom", "dataset-path": str(self.output_dir / "workload.jsonl"),
            "num-prompts": 6, "request-rate": 2.0, "seed": 0,
            "custom-output-len": -1, "skip-chat-template": True,
        })
        self.assertEqual(self.config["simulation"]["data_path"], str(self.root / "profile.csv"))
        self.assertEqual(self.config["simulation"]["arrival_window_seconds"], 3)

    def test_explicit_count_and_rate_for_burstgpt(self):
        del self.config["simulation"]["duration_seconds"]
        self.config["benchmark"] = {"dataset-name": "burstgpt", "num-prompts": 5,
                                    "request-rate": 4, "seed": 42}
        self.configure()
        self.assertEqual(self.config["benchmark"]["dataset-path"], str(self.output_dir / "workload.csv"))
        self.assertEqual(self.config["benchmark"]["num-prompts"], 5)
        self.assertEqual(self.config["benchmark"]["request-rate"], 4)
        self.assertEqual(self.config["simulation"]["arrival_window_seconds"], 1.25)
        self.assertNotIn("skip-chat-template", self.config["benchmark"])

    def test_invalid_workload_options(self):
        base = copy.deepcopy(self.config)
        for field, value in (
            ("request-rate", 0), ("request-rate", float("inf")), ("num-prompts", True),
            ("num-prompts", 0), ("seed", -1), ("seed", 2**32), ("dataset-name", "random"),
            ("output-len", 10), ("ramp-up-strategy", "linear"), ("custom-output-len", 10),
            ("extra-body", {"max_tokens": 10}), ("extra-body", '{"max_completion_tokens": 2}'),
            ("skip-tokenizer-init", True),
        ):
            with self.subTest(field=field, value=value):
                self.config = copy.deepcopy(base)
                self.config["benchmark"][field] = value
                with self.assertRaises(ValueError):
                    self.configure()
        for duration in (0, -1, float("nan"), float("inf"), 0.1, None):
            with self.subTest(duration=duration):
                self.config = copy.deepcopy(base)
                self.config["simulation"]["duration_seconds"] = duration
                with self.assertRaises(ValueError):
                    self.configure()

    def test_prefix_cache_requires_custom_dataset_and_disables_shuffle(self):
        self.config["simulation"]["prefix_cache"] = {
            "enabled": True, "num_prefixes": 1, "sampling_interval_seconds": 10,
            "hit_rate_percentiles": {0: 0, 100: 100},
        }
        self.config["benchmark"]["dataset-name"] = "burstgpt"
        with self.assertRaisesRegex(ValueError, "requires benchmark.dataset-name: custom"):
            self.configure()
        self.config["benchmark"]["dataset-name"] = "custom"
        for value in (2, "2"):
            with self.subTest(num_warmups=value):
                self.config["benchmark"]["num-warmups"] = value
                with self.assertRaisesRegex(ValueError, "cannot be combined with benchmark.num-warmups"):
                    self.configure()
        self.config["benchmark"]["num-warmups"] = "0"
        self.configure()
        self.config["benchmark"]["num-warmups"] = 0
        self.configure()
        self.assertIs(self.config["benchmark"]["disable-shuffle"], True)


class ContextLimitTests(unittest.TestCase):
    def test_selected_model_and_server_fallback(self):
        deployment = {"models": {"data": [
            {"id": "other", "max_model_len": 100},
            {"id": "served", "max_model_len": 200},
        ]}, "server_info": {"model_config": {"max_model_len": 300}}}
        self.assertEqual(deployment_context_limit({"model": "other", "served-model-name": "served"}, deployment), 200)
        self.assertEqual(deployment_context_limit({"model": "unknown"}, deployment), 300)

    def test_missing_or_invalid_limits(self):
        for limit in (None, False, 1, "1024"):
            with self.subTest(limit=limit):
                deployment = {"models": {"data": [{"id": "model", "max_model_len": limit}]},
                              "server_info": {"model_config": {"max_model_len": limit}}}
                with self.assertRaisesRegex(ValueError, "Cannot determine max_model_len"):
                    deployment_context_limit({"model": "model"}, deployment)


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Uniform quantile function on [1, 101] with analytically known moments.
        self.stats = {"mean": 51, "std": 100 / np.sqrt(12), "p50": 51, "p95": 96, "p99": 100}
        self.profile = {"input": self.stats, "output": self.stats, "input_output_correlation": 0.65}

    def test_quantile_anchors_and_moments(self):
        quantile = fit_quantiles(self.stats)
        np.testing.assert_allclose(quantile(np.array([0, .5, .95, .99])), [1, 51, 96, 100])
        samples = quantile((np.arange(10000) + .5) / 10000)
        self.assertAlmostEqual(samples.mean(), self.stats["mean"], delta=0.5)
        self.assertAlmostEqual(samples.std(), self.stats["std"], delta=0.5)
        self.assertTrue(np.all(np.diff(samples) >= 0))

    def test_constant_distribution(self):
        quantile = fit_quantiles({"mean": 7, "std": 0})
        np.testing.assert_array_equal(quantile(np.array([0., .5, 1.])), [7, 7, 7])

    def test_reproducible_workload_and_joint_distribution(self):
        first = write_workload(self.profile, 10000, 42, self.root, 1000)
        first_csv = (self.root / "workload.csv").read_bytes()
        second = write_workload(self.profile, 10000, 42, self.root, 1000)
        self.assertEqual(first, second)
        self.assertEqual(first_csv, (self.root / "workload.csv").read_bytes())
        summary = first["generated"]
        self.assertEqual(summary["num_requests"], 10000)
        for kind in ("input", "output"):
            for stat in ("mean", "std", "p50", "p95", "p99"):
                self.assertAlmostEqual(summary[kind][stat], self.stats[stat], delta=1.5)
        self.assertAlmostEqual(summary["input_output_correlation"], .65, delta=.05)
        self.assertEqual(first["rejected_pairs"], 0)
        write_workload(self.profile, 10000, 43, self.root, 1000)
        self.assertNotEqual(first_csv, (self.root / "workload.csv").read_bytes())

    def test_negative_correlation_and_context_rejection(self):
        profile = {**self.profile, "input_output_correlation": -.65}
        result = write_workload(profile, 10000, 42, self.root, 1000)
        self.assertAlmostEqual(result["generated"]["input_output_correlation"], -.65, delta=.05)
        result = write_workload(self.profile, 500, 42, self.root, 100)
        self.assertGreater(result["rejected_pairs"], 0)
        with (self.root / "workload.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 500)
        for index, row in enumerate(rows):
            self.assertEqual(row["Timestamp"], str(index))
            self.assertEqual(row["Model"], "GPT-4")
            inp, out = int(row["Request tokens"]), int(row["Response tokens"])
            self.assertGreaterEqual(min(inp, out), 1)
            self.assertLessEqual(inp + out, 100)

    def test_incompatible_context_limit(self):
        constant = {"mean": 10, "std": 0}
        profile = {"input": constant, "output": constant, "input_output_correlation": 0}
        with self.assertRaisesRegex(ValueError, "Unable to sample"):
            write_workload(profile, 2, 42, self.root, 19)
        self.assertFalse((self.root / "workload.csv").exists())

    def test_reported_lengths_filter_invalid_pairs(self):
        result = summarize_lengths([10, 20, 0, 30], [5, 10, 100, 0])
        self.assertEqual(result["num_requests"], 2)
        self.assertEqual(result["input"]["mean"], 15)
        self.assertEqual(result["output"]["max"], 10)
        self.assertAlmostEqual(result["input_output_correlation"], 1)
        self.assertEqual(summarize_lengths([0], [1]), {"num_requests": 0})
        self.assertIsNone(summarize_lengths([1, 1], [2, 3])["input_output_correlation"])
        with self.assertRaises(ValueError):
            summarize_lengths([1, 2], [1])


class PromptGenerationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tokenizer = SimpleNamespace(vocab_size=1000, all_special_ids=[0, 1])
        self.get_tokenizer = self.enterContext(patch("vllm.tokenizers.get_tokenizer", return_value=self.tokenizer))
        self.correct_length = self.enterContext(patch(
            "vllm.benchmarks.datasets.datasets.gen_prompt_decode_to_target_len",
            side_effect=lambda tokenizer, ids, length, rng: (" ".join(map(str, ids)), ids, 0),
        ))
        self.benchmark = {"model": "model", "tokenizer": "tokenizer", "seed": 42,
                          "backend": "openai-chat", "request-rate": 1}
        self.cache = {"enabled": True, "num_prefixes": 1, "sampling_interval_seconds": 10,
                      "hit_rate_percentiles": {0: 100, 100: 100}}

    def generate(self, lengths, cache=None):
        (self.root / "workload.csv").write_text(
            "Request tokens,Response tokens\n" + "".join(f"{length},{i + 1}\n" for i, length in enumerate(lengths))
        )
        summary = write_prompts(self.benchmark, self.root, cache)
        rows = [json.loads(line) for line in (self.root / "workload.jsonl").read_text().splitlines()]
        prompts = [list(map(int, row["prompt"].split())) for row in rows]
        self.assertEqual([row["output_tokens"] for row in rows], list(range(1, len(lengths) + 1)))
        return prompts, summary

    def test_cold_history_reuse_and_longer_prefix_replacement(self):
        prompts, summary = self.generate([5, 8, 8], self.cache)
        self.assertEqual(prompts[0], prompts[1][:5])
        self.assertEqual(prompts[1], prompts[2])
        self.assertEqual(summary["target_shared_token_pct"], 100)
        self.assertAlmostEqual(summary["generated_shared_token_pct"], 100 * 13 / 21)
        self.assertEqual(summary["sampled_intervals"], 1)

    def test_zero_target_and_disabled_caching(self):
        self.cache["hit_rate_percentiles"] = {0: 0, 100: 0}
        zero_prompts, summary = self.generate([8, 8, 8], self.cache)
        self.assertEqual(summary["generated_shared_token_pct"], 0)
        self.assertEqual(summary["target_shared_token_pct"], 0)
        disabled_prompts, summary = self.generate([8, 8, 8], {"enabled": False})
        self.assertIsNone(summary)
        self.assertEqual(disabled_prompts, zero_prompts)
        self.assertNotEqual(disabled_prompts[0], disabled_prompts[1])

    def test_multiple_histories_are_independent(self):
        self.cache["num_prefixes"] = 3
        prompts, summary = self.generate([8] * 30, self.cache)
        self.assertEqual(len({tuple(prompt) for prompt in prompts}), 3)
        self.assertAlmostEqual(summary["generated_shared_token_pct"], 90)
        self.assertEqual(summary["sampled_intervals"], 3)

    def test_prefix_reuse_counts_corrected_tokens(self):
        def correction(tokenizer, ids, length, rng):
            corrected = [ids[0], 999, *ids[2:]] if self.correct_length.call_count == 2 else ids
            return " ".join(map(str, corrected)), corrected, 0

        self.correct_length.side_effect = correction
        prompts, summary = self.generate([5, 5], self.cache)
        self.assertEqual(prompts[0][0], prompts[1][0])
        self.assertNotEqual(prompts[0][1], prompts[1][1])
        self.assertEqual(summary["generated_shared_token_pct"], 10)

    def test_chat_template_overhead_and_special_tokens(self):
        self.tokenizer.chat_template = "template"
        self.tokenizer.apply_chat_template = Mock(return_value="formatted")
        self.tokenizer.encode = Mock(return_value=[0, 1, 2])
        self.benchmark["extra-body"] = '{"chat_template_kwargs": {"enable_thinking": false}}'
        prompts, _ = self.generate([10, 2])
        self.assertEqual(list(map(len, prompts)), [7, 1])
        self.assertTrue(all(token not in (0, 1) for prompt in prompts for token in prompt))
        self.tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": ""}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        self.get_tokenizer.assert_called_once_with("tokenizer", tokenizer_mode="auto", trust_remote_code=False)

    def test_invalid_prefix_settings(self):
        for key, value in (
            ("num_prefixes", 0), ("sampling_interval_seconds", True),
            ("hit_rate_percentiles", {10: 0, 100: 100}),
            ("hit_rate_percentiles", {0: 50, 100: 10}),
            ("hit_rate_percentiles", {0: 0, 100: 101}),
            ("hit_rate_percentiles", {0: 0, "0": 10, 100: 100}),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    prefix_cache_quantiles({**self.cache, key: value})


class PrefixCacheWorkloadTests(unittest.TestCase):
    def test_cohort_targets_independent_of_request_rate(self):
        config = load_config(Path(__file__).resolve().parents[1] / "production.yaml")
        settings = config["simulation"]["prefix_cache"]
        tokenizer = SimpleNamespace(vocab_size=1000, all_special_ids=[])

        def correct_length(tokenizer, token_ids, length, rng):
            return " ".join(map(str, token_ids)), token_ids, 0

        targets = []
        cohort_draws = []
        with patch("vllm.tokenizers.get_tokenizer", return_value=tokenizer), patch(
            "vllm.benchmarks.datasets.datasets.gen_prompt_decode_to_target_len",
            side_effect=correct_length,
        ):
            for rate in (1, 2, 5, 0.05):
                with tempfile.TemporaryDirectory() as directory, patch(
                    "workload.np.interp", wraps=np.interp,
                ) as interpolate:
                    output_dir = Path(directory)
                    # Equal length prompts and equal cohort durations isolate the
                    # target draws from token-length and prefix history effects.
                    (output_dir / "workload.csv").write_text(
                        "Request tokens,Response tokens\n" + "100,10\n" * round(60 * rate)
                    )
                    benchmark = {**config["benchmark"], "request-rate": rate}
                    summary = write_prompts(benchmark, output_dir, settings)
                    draws = [call.args[0] for call in interpolate.call_args_list]
                    self.assertEqual(summary["sampled_intervals"], len(draws))
                    cohort_draws.append(draws)
                    if rate >= 1:
                        self.assertEqual(len(draws), 6)
                        targets.append(summary["target_shared_token_pct"])
        self.assertEqual(targets, [targets[0]] * len(targets))
        self.assertEqual(cohort_draws[:3], [cohort_draws[0]] * 3)
        self.assertEqual(cohort_draws[3], cohort_draws[0][::2])
