"""Exercise the benchmark runner without invoking vLLM or contacting MLflow."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml

from benchmark import run_benchmark


class BenchmarkExecutionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output_dir = Path(directory.name) / "run"
        self.config = {
            "target": {"api_base_url": "https://example.com/v1"},
            "benchmark": {"num-prompts": 2, "backend": "openai-chat"},
            "mlflow": {
                "tracking_uri": "https://mlflow.example.com",
                "experiment_name": "test",
                "run_name": "execution",
            },
        }
        self.deployment = {"models": {"data": [{"id": "test-model"}]}}
        self.api_key = "test-api-key"
        self.mlflow = MagicMock()
        self.mlflow.set_experiment.return_value = SimpleNamespace(experiment_id="1")
        self.mlflow.get_tracking_uri.return_value = self.config["mlflow"]["tracking_uri"]
        self.run_context = self.mlflow.start_run.return_value
        self.run_context.__enter__.return_value = SimpleNamespace(
            info=SimpleNamespace(run_id="run-id")
        )
        self.enterContext(patch.multiple("mlflow", **{
            name: getattr(self.mlflow, name)
            for name in ("set_tracking_uri", "set_experiment", "get_tracking_uri", "start_run",
                         "log_params", "log_metric", "log_metrics", "log_artifacts")
        }))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        os.environ.pop("OPENAI_API_KEY", None)
        self.which = self.enterContext(patch("benchmark.shutil.which", return_value="/usr/bin/vllm"))
        self.enterContext(patch("benchmark.version", return_value="0.21.0"))
        self.popen = MagicMock()
        self.enterContext(patch("benchmark.subprocess", SimpleNamespace(
            Popen=self.popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT,
        )))
        self.stdout = io.StringIO()
        self.enterContext(redirect_stdout(self.stdout))

    def simulate_process(self, return_code=0, result=None):
        process = self.popen.return_value.__enter__.return_value
        process.stdout = iter(["Benchmark started\n", "Benchmark finished\n"])

        def wait():
            if result is not None:
                (self.output_dir / "benchmark.json").write_text(result)
            return return_code

        process.wait.side_effect = wait
        return process

    def run_benchmark(self, workload_profile=None):
        run_benchmark(self.config, self.deployment, self.api_key, self.output_dir, workload_profile)

    def assert_artifacts_uploaded(self):
        self.mlflow.log_artifacts.assert_called_once_with(str(self.output_dir))
        self.assertTrue((self.output_dir / "benchmark.log").is_file())
        self.assertTrue((self.output_dir / "config.yaml").is_file())
        self.assertTrue((self.output_dir / "deployment.json").is_file())
        self.assertTrue((self.output_dir / "command.txt").is_file())

    def assert_run_failed(self, exception_type):
        self.run_context.__exit__.assert_called_once()
        self.assertIs(self.run_context.__exit__.call_args.args[0], exception_type)
        self.assert_artifacts_uploaded()

    def test_successful_execution(self):
        result = {"completed": 2, "failed": 0, "duration": 1.5}
        process = self.simulate_process(result=json.dumps(result))

        self.run_benchmark()

        self.popen.assert_called_once()
        command = self.popen.call_args.args[0]
        self.assertEqual(command[:3], ["vllm", "bench", "serve"])
        self.assertEqual(command[command.index("--model") + 1], "test-model")
        self.assertEqual(command[command.index("--result-dir") + 1], str(self.output_dir))
        self.assertEqual(command[command.index("--result-filename") + 1], "benchmark.json")
        self.assertIn("--save-result", command)
        kwargs = self.popen.call_args.kwargs
        self.assertEqual(kwargs["env"]["OPENAI_API_KEY"], self.api_key)
        self.assertEqual(kwargs["stdout"], subprocess.PIPE)
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        process.wait.assert_called_once_with()
        self.assertEqual((self.output_dir / "benchmark.log").read_text(),
                         "Benchmark started\nBenchmark finished\n")
        self.assertIn("Benchmark started\nBenchmark finished\n", self.stdout.getvalue())
        self.assertEqual(json.loads((self.output_dir / "benchmark.json").read_text()), result)
        self.assertEqual(yaml.safe_load((self.output_dir / "config.yaml").read_text()),
                         self.config)
        self.assertEqual(json.loads((self.output_dir / "deployment.json").read_text()),
                         self.deployment)
        self.mlflow.log_metric.assert_called_once_with("benchmark_exit_code", 0)
        self.mlflow.log_metrics.assert_called_once()
        self.run_context.__exit__.assert_called_once_with(None, None, None)
        self.assert_artifacts_uploaded()

    def test_nonzero_exit_without_result(self):
        self.simulate_process(return_code=7)

        with self.assertRaisesRegex(RuntimeError, "exited with code 7"):
            self.run_benchmark()

        self.mlflow.log_metric.assert_called_once_with("benchmark_exit_code", 7)
        self.mlflow.log_metrics.assert_not_called()
        self.assert_run_failed(RuntimeError)

    def test_nonzero_exit_with_partial_result(self):
        result = {"completed": 1, "failed": 1}
        self.simulate_process(return_code=7, result=json.dumps(result))

        with self.assertRaisesRegex(RuntimeError, "exited with code 7"):
            self.run_benchmark()

        self.mlflow.log_metric.assert_called_once_with("benchmark_exit_code", 7)
        self.mlflow.log_metrics.assert_called_once_with({"completed": 1.0, "failed": 1.0})
        self.assertEqual(json.loads((self.output_dir / "benchmark.json").read_text()), result)
        self.assert_run_failed(RuntimeError)

    def test_successful_exit_without_result(self):
        self.simulate_process()

        with self.assertRaisesRegex(RuntimeError, "without writing benchmark.json"):
            self.run_benchmark()

        self.mlflow.log_metric.assert_called_once_with("benchmark_exit_code", 0)
        self.mlflow.log_metrics.assert_not_called()
        self.assert_run_failed(RuntimeError)

    def test_malformed_result(self):
        self.simulate_process(result="{invalid json")

        with self.assertRaises(json.JSONDecodeError):
            self.run_benchmark()

        self.assertEqual((self.output_dir / "benchmark.json").read_text(), "{invalid json")
        self.mlflow.log_metric.assert_called_once_with("benchmark_exit_code", 0)
        self.mlflow.log_metrics.assert_not_called()
        self.assert_run_failed(json.JSONDecodeError)

    def test_all_requests_failed(self):
        self.simulate_process(result=json.dumps({"completed": 0, "failed": 2}))

        with self.assertRaisesRegex(RuntimeError, "All benchmark requests failed"):
            self.run_benchmark()

        self.mlflow.log_metric.assert_called_once_with("benchmark_exit_code", 0)
        self.mlflow.log_metrics.assert_called_once_with({"completed": 0.0, "failed": 2.0})
        self.assert_run_failed(RuntimeError)

    def test_process_launch_failure(self):
        self.popen.side_effect = OSError("cannot launch vllm")

        with self.assertRaisesRegex(OSError, "cannot launch vllm"):
            self.run_benchmark()

        self.mlflow.log_metric.assert_not_called()
        self.assert_run_failed(OSError)

    def test_interrupted_execution(self):
        process = self.simulate_process()
        process.wait.side_effect = KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_benchmark()

        self.popen.return_value.__exit__.assert_called_once()
        self.mlflow.log_metric.assert_not_called()
        self.assert_run_failed(KeyboardInterrupt)

    def test_failed_execution_with_artifact_upload_disabled(self):
        self.config["mlflow"]["upload_artifacts"] = False
        self.simulate_process(return_code=7)

        with self.assertRaisesRegex(RuntimeError, "exited with code 7"):
            self.run_benchmark()

        self.mlflow.log_artifacts.assert_not_called()
        self.assertTrue((self.output_dir / "benchmark.log").is_file())
        self.assertIs(self.run_context.__exit__.call_args.args[0], RuntimeError)

    def test_vllm_missing(self):
        self.which.return_value = None

        with self.assertRaisesRegex(RuntimeError, "vllm is not on PATH"):
            self.run_benchmark()

        self.popen.assert_not_called()
        self.mlflow.start_run.assert_not_called()
        self.assertFalse(self.output_dir.exists())

    def test_no_discovered_model(self):
        self.deployment = {}

        with self.assertRaisesRegex(RuntimeError, "No served model discovered"):
            self.run_benchmark()

        self.popen.assert_not_called()
        self.mlflow.start_run.assert_not_called()
        self.assertFalse(self.output_dir.exists())

    def test_explicit_model_without_discovery(self):
        self.deployment = {}
        self.config["benchmark"]["model"] = "explicit-model"
        self.simulate_process(result=json.dumps({"completed": 2, "failed": 0}))

        self.run_benchmark()

        command = self.popen.call_args.args[0]
        self.assertEqual(command[command.index("--model") + 1], "explicit-model")
        self.assert_artifacts_uploaded()

    def configure_simulation(self, dataset):
        self.config["simulation"] = {"data_path": "profile.csv"}
        self.config["benchmark"].update({
            "dataset-name": dataset, "seed": 42, "request-rate": 1,
            "dataset-path": str(self.output_dir / ("workload.jsonl" if dataset == "custom" else "workload.csv")),
        })
        self.deployment["models"]["data"][0]["max_model_len"] = 32
        return {"input": {"mean": 10, "std": 0}, "output": {"mean": 5, "std": 0},
                "input_output_correlation": 0}

    def test_burstgpt_simulation_records_generated_and_reported_lengths(self):
        profile = self.configure_simulation("burstgpt")
        self.simulate_process(result=json.dumps({
            "completed": 2, "failed": 0, "input_lens": [9, 11], "output_lens": [4, 5],
        }))

        self.run_benchmark(profile)

        summary = json.loads((self.output_dir / "workload_stats.json").read_text())
        self.assertEqual(summary["source"], profile)
        self.assertEqual(summary["max_model_len"], 32)
        self.assertEqual(summary["generated"]["input"]["mean"], 10)
        self.assertEqual(summary["generated"]["output"]["mean"], 5)
        self.assertEqual(summary["reported"]["input"]["mean"], 10)
        self.assertEqual(summary["reported"]["output"]["mean"], 4.5)
        self.assertTrue((self.output_dir / "workload.csv").is_file())
        self.assertFalse((self.output_dir / "workload.jsonl").exists())
        self.assertEqual(self.config["simulation"]["max_model_len"], 32)
        self.assert_artifacts_uploaded()

    def test_custom_simulation_records_prefix_cache_summary(self):
        profile = self.configure_simulation("custom")
        self.config["simulation"]["prefix_cache"] = {
            "enabled": True, "num_prefixes": 1, "sampling_interval_seconds": 10,
            "hit_rate_percentiles": {0: 100, 100: 100},
        }
        tokenizer = SimpleNamespace(vocab_size=1000, all_special_ids=[])
        self.simulate_process(result=json.dumps({"completed": 2, "failed": 0}))
        with patch("vllm.tokenizers.get_tokenizer", return_value=tokenizer), patch(
            "vllm.benchmarks.datasets.datasets.gen_prompt_decode_to_target_len",
            side_effect=lambda tokenizer, ids, length, rng: (" ".join(map(str, ids)), ids, 0),
        ):
            self.run_benchmark(profile)

        summary = json.loads((self.output_dir / "workload_stats.json").read_text())
        self.assertEqual(summary["prefix_cache"]["target_shared_token_pct"], 100)
        self.assertEqual(summary["prefix_cache"]["generated_shared_token_pct"], 50)
        self.assertTrue((self.output_dir / "workload.csv").is_file())
        self.assertTrue((self.output_dir / "workload.jsonl").is_file())
        self.assert_artifacts_uploaded()

    def test_simulation_context_limit_failure_prevents_execution(self):
        profile = self.configure_simulation("burstgpt")
        self.deployment["models"]["data"][0]["max_model_len"] = 8
        with self.assertRaisesRegex(ValueError, "Unable to sample"):
            self.run_benchmark(profile)
        self.popen.assert_not_called()
        self.mlflow.start_run.assert_not_called()

    def test_missing_tracking_uri(self):
        del self.config["mlflow"]["tracking_uri"]

        with self.assertRaisesRegex(ValueError, "Set mlflow.tracking_uri"):
            self.run_benchmark()

        self.popen.assert_not_called()
        self.mlflow.start_run.assert_not_called()
        self.assertFalse(self.output_dir.exists())

    def test_isolated_warmup_sends_unique_chat_prompts_before_vllm(self):
        self.config["warmup"] = {"num_requests": 3, "input_tokens": 32, "output_tokens": 12}
        self.config["benchmark"].update({
            "endpoint": "/v1/chat/completions",
            "ignore-eos": True,
            "extra-body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "max_completion_tokens": 99,
                "stream_options": {"include_usage": True},
            },
        })
        self.simulate_process(result=json.dumps({"completed": 2, "failed": 0}))
        events = []
        captured = []

        def fake_urlopen(request, timeout, context):
            events.append("warmup")
            captured.append((request.full_url, dict(request.header_items()), json.loads(request.data.decode())))
            response = MagicMock()
            response.__enter__.return_value.read.return_value = b'{"choices":[]}'
            return response

        popen_return = self.popen.return_value

        def record_popen(*args, **kwargs):
            events.append("vllm")
            return popen_return

        self.popen.side_effect = record_popen
        with patch("benchmark.urlopen", side_effect=fake_urlopen):
            self.run_benchmark()

        self.assertEqual(events, ["warmup", "warmup", "warmup", "vllm"])
        self.assertEqual(len(captured), 3)
        prompts = []
        for url, headers, payload in captured:
            self.assertEqual(url, "https://example.com/v1/chat/completions")
            self.assertEqual(headers["Authorization"], f"Bearer {self.api_key}")
            self.assertEqual(payload["model"], "test-model")
            self.assertEqual(payload["max_tokens"], 12)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertNotIn("stream_options", payload)
            self.assertIs(payload["stream"], False)
            self.assertIs(payload["ignore_eos"], True)
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
            prompt = payload["messages"][0]["content"]
            self.assertTrue(prompt.startswith("warmup-"))
            prompts.append(prompt)
        # Each warmup prompt gets a unique nonce so block 0 cannot collide in prefix cache.
        self.assertEqual(len(set(prompts)), 3)
        # Original extra-body is not mutated.
        self.assertEqual(self.config["benchmark"]["extra-body"]["max_completion_tokens"], 99)
        self.assertEqual(self.config["benchmark"]["extra-body"]["stream_options"], {"include_usage": True})
        log_text = (self.output_dir / "benchmark.log").read_text()
        self.assertIn("Running 3 isolated warmup request(s)", log_text)
        self.assertIn("Isolated warmup completed (3/3)", log_text)
        self.assert_artifacts_uploaded()

    def test_isolated_warmup_completions_endpoint_and_disabled(self):
        self.config["warmup"] = {"num_requests": 0, "input_tokens": 32, "output_tokens": 8}
        self.simulate_process(result=json.dumps({"completed": 2, "failed": 0}))
        with patch("benchmark.urlopen") as mock_urlopen:
            self.run_benchmark()
        mock_urlopen.assert_not_called()

        self.output_dir = self.output_dir.parent / "run-completions"
        self.config["warmup"] = {"num_requests": 1, "input_tokens": 10, "output_tokens": 8}
        self.config["benchmark"].update({"backend": "openai", "endpoint": "/v1/completions"})
        captured = []

        def fake_urlopen(request, timeout, context):
            captured.append((request.full_url, json.loads(request.data.decode())))
            response = MagicMock()
            response.__enter__.return_value.read.return_value = b'{"choices":[]}'
            return response

        self.simulate_process(result=json.dumps({"completed": 2, "failed": 0}))
        with patch("benchmark.urlopen", side_effect=fake_urlopen):
            self.run_benchmark()
        self.assertEqual(captured[0][0], "https://example.com/v1/completions")
        self.assertIn("prompt", captured[0][1])
        self.assertNotIn("messages", captured[0][1])

    def test_isolated_warmup_failure_aborts_before_vllm_and_redacts_key(self):
        self.config["warmup"] = {"num_requests": 2, "input_tokens": 32, "output_tokens": 8}
        with patch("benchmark.urlopen", side_effect=OSError(f"boom {self.api_key}")):
            with self.assertRaisesRegex(RuntimeError, r"Isolated warmup failed: boom \[REDACTED\]"):
                self.run_benchmark()
        self.popen.assert_not_called()
        log_text = (self.output_dir / "benchmark.log").read_text()
        self.assertNotIn(self.api_key, log_text)
        self.assertIn("[REDACTED]", log_text)
        self.assert_run_failed(RuntimeError)
