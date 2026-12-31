"""Validate result metrics and MLflow tracking with a local artifact store."""

import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmark import redact, redact_server_info, result_metrics, run_benchmark


class ResultMetricsTests(unittest.TestCase):
    def test_only_finite_numeric_aggregate_metrics(self):
        result = {
            "num_prompts": 3, "seed": 42, "request_rate": 2,
            "completed": 2, "failed": 1, "mean_ttft_ms": 25.5,
            "nested": {"p99": 30, "enabled": True},
            "input_lens": [1, 2, 3], "label": "test", "missing": None,
            "nan": math.nan, "infinity": math.inf, "negative_infinity": -math.inf,
        }
        self.assertEqual(result_metrics(result), {
            "completed": 2.0, "failed": 1.0, "mean_ttft_ms": 25.5, "nested.p99": 30.0,
        })

    def test_goodput_attainment_includes_failed_requests(self):
        result = {"request_goodput": 0.6666666667, "duration": 3, "completed": 3, "failed": 1}
        self.assertEqual(result_metrics(result)["goodput_attainment_pct"], 50.0)

    def test_goodput_zero_and_full_attainment(self):
        for goodput, expected in ((0, 0), (2, 100)):
            with self.subTest(goodput=goodput):
                result = {"request_goodput": goodput, "duration": 2, "completed": 4, "failed": 0}
                self.assertEqual(result_metrics(result)["goodput_attainment_pct"], expected)

    def test_goodput_requires_complete_valid_denominator(self):
        for result in (
            {"request_goodput": 1, "duration": 0, "completed": 1, "failed": 0},
            {"request_goodput": 1, "duration": 1, "completed": 0, "failed": 0},
            {"request_goodput": 1, "duration": 1, "completed": 1},
            {"duration": 1, "completed": 1, "failed": 0},
            {"request_goodput": math.nan, "duration": 1, "completed": 1, "failed": 0},
        ):
            with self.subTest(result=result):
                self.assertNotIn("goodput_attainment_pct", result_metrics(result))


class RedactionTests(unittest.TestCase):
    def test_nested_server_credentials(self):
        self.assertEqual(redact_server_info({
            "API-KEY": "secret", "auth": [{"hf_token": "secret", "block_size": 16}],
            "VLLM_ACCESS_TOKEN": "secret", "token": "secret", "private_key": {"value": "secret"},
            "password": None, "api_key": False, "max_tokens": 128,
        }), {
            "API-KEY": "[REDACTED]", "auth": [{"hf_token": "[REDACTED]", "block_size": 16}],
            "VLLM_ACCESS_TOKEN": "[REDACTED]", "token": "[REDACTED]", "private_key": "[REDACTED]",
            "password": None, "api_key": False, "max_tokens": 128,
        })

    def test_redaction_of_literal_key(self):
        self.assertEqual(redact("a key b key", "key"), "a [REDACTED] b [REDACTED]")
        self.assertEqual(redact("no key configured", ""), "no key configured")


class MLflowTrackingTests(unittest.TestCase):
    def setUp(self):
        import mlflow

        self.mlflow = mlflow
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.directory)
        self.output_dir = self.root / "results"
        self.tracking_uri = (self.root / "mlruns").as_uri()
        self.addCleanup(mlflow.set_tracking_uri, mlflow.get_tracking_uri())
        self.enterContext(patch.dict(os.environ, {
            "MLFLOW_TRACKING_URI": self.tracking_uri,
            "MLFLOW_ALLOW_FILE_STORE": "true",
        }))
        self.enterContext(patch("benchmark.shutil.which", return_value="/usr/bin/vllm"))
        self.enterContext(patch("benchmark.version", return_value="0.21.0"))
        self.popen = self.enterContext(patch("benchmark.subprocess.Popen"))
        self.stdout = io.StringIO()
        self.enterContext(redirect_stdout(self.stdout))
        self.key = "test-ingress-key"
        self.config = {
            "target": {"api_base_url": "https://example.com/v1"},
            "benchmark": {"model": "test-model", "num-prompts": 2, "label": self.key},
            "mlflow": {
                "tracking_uri": "https://unused.example.com",
                "experiment_name": "test",
                "run_name": "workload",
                "run_type": "smoke",
                "tags": {"study": "qwen3-6-goodput", "xp": "A2", "secret_note": f"key={self.key}"},
            },
        }
        self.deployment = {
            "models": {"data": [{"id": "other-model", "max_model_len": 32},
                                {"id": "test-model", "max_model_len": 1024}]},
            "version": "0.21.0",
            "server_info": {"model_config": {"max_model_len": 1024}, "value": self.key},
            "vllm_env": {"VLLM_TEST": "enabled"},
            "system_env": {"platform": "linux"},
            "cache_config": {"engine_0": {"block_size": "16"}},
        }

    def execute(self, return_code=0, result=None):
        process = self.popen.return_value.__enter__.return_value
        process.stdout = iter([f"output {self.key}\n"])

        def wait():
            if result is not None:
                (self.output_dir / "benchmark.json").write_text(json.dumps(result))
            return return_code

        process.wait.side_effect = wait
        run_benchmark(self.config, self.deployment, self.key, self.output_dir)

    def get_run(self):
        client = self.mlflow.tracking.MlflowClient(tracking_uri=self.tracking_uri)
        experiment = client.get_experiment_by_name("test")
        runs = client.search_runs([experiment.experiment_id])
        self.assertEqual(len(runs), 1)
        return client, runs[0]

    def test_successful_run_records_metadata_metrics_and_artifacts(self):
        self.execute(result={"completed": 2, "failed": 0, "duration": 2,
                             "request_goodput": 0.5, "num_prompts": 2, "label": self.key})
        client, run = self.get_run()
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.info.run_name, "test-model - workload")
        self.assertEqual(run.data.tags["run_type"], "smoke")
        self.assertEqual(run.data.tags["study"], "qwen3-6-goodput")
        self.assertEqual(run.data.tags["xp"], "A2")
        self.assertEqual(run.data.tags["secret_note"], "key=[REDACTED]")
        self.assertNotIn(self.key, str(run.data.tags))
        for key, value in {
            "mlflow.tracking_uri": self.tracking_uri, "benchmark.num-prompts": "2",
            "benchmark.label": "[REDACTED]", "deployment.model.id": "test-model",
            "deployment.model.max_model_len": "1024", "deployment.version": "0.21.0",
            "deployment.server_info.model_config.max_model_len": "1024",
            "deployment.server_info.value": "[REDACTED]",
            "deployment.vllm_env.VLLM_TEST": "enabled", "deployment.system_env.platform": "linux",
            "deployment.cache_config.engine_0.block_size": "16", "vllm_version": "0.21.0",
            "vllm_base_url": "https://example.com", "result.num_prompts": "2",
            "result.label": "[REDACTED]",
        }.items():
            with self.subTest(parameter=key):
                self.assertEqual(run.data.params[key], value)
        self.assertEqual(run.data.metrics, {
            "benchmark_exit_code": 0.0, "completed": 2.0, "failed": 0.0,
            "duration": 2.0, "request_goodput": 0.5, "goodput_attainment_pct": 50.0,
        })
        artifacts = {artifact.path for artifact in client.list_artifacts(run.info.run_id)}
        self.assertEqual(artifacts, {
            "benchmark.json", "benchmark.log", "config.yaml", "deployment.json", "command.txt",
        })
        for artifact in artifacts:
            with self.subTest(artifact=artifact):
                downloaded = Path(client.download_artifacts(run.info.run_id, artifact))
                self.assertEqual(downloaded.read_bytes(), (self.output_dir / artifact).read_bytes())
                self.assertNotIn(self.key, downloaded.read_text())
        self.assertNotIn(self.key, self.stdout.getvalue())
        self.assertNotIn(self.key, str(run.data.params))

    def test_failed_run_retains_artifacts_and_exit_metric(self):
        with self.assertRaisesRegex(RuntimeError, "exited with code 4"):
            self.execute(return_code=4)
        client, run = self.get_run()
        self.assertEqual(run.info.status, "FAILED")
        self.assertEqual(run.data.metrics["benchmark_exit_code"], 4.0)
        self.assertEqual({artifact.path for artifact in client.list_artifacts(run.info.run_id)}, {
            "benchmark.log", "config.yaml", "deployment.json", "command.txt",
        })

    def test_default_tag_served_model_name_and_upload_opt_out(self):
        del self.config["mlflow"]["run_type"]
        del self.config["mlflow"]["run_name"]
        del self.config["mlflow"]["tags"]
        self.config["benchmark"]["served-model-name"] = "served-model"
        self.config["mlflow"]["upload_artifacts"] = False
        self.execute(result={"completed": 2, "failed": 0})
        client, run = self.get_run()
        self.assertEqual(run.info.run_name, "served-model")
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.data.tags["run_type"], "benchmark")
        self.assertNotIn("study", run.data.tags)
        self.assertEqual(client.list_artifacts(run.info.run_id), [])
        self.assertTrue((self.output_dir / "benchmark.json").exists())
