"""Verify command serialization and the runner's public CLI modes."""

import io
import os
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import yaml

from benchmark import build_command, load_config, main


class CommandTests(unittest.TestCase):
    def test_native_flag_serialization(self):
        config = {
            "target": {"api_base_url": "https://example.com/model/v1", "insecure": True},
            "benchmark": {
                "model": "served", "ignore-eos": True, "disable-tqdm": False,
                "num-prompts": 0, "label": "two words", "tokenizer": None,
                "goodput": ["ttft:5000", "tpot:33.33"],
                "extra-body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
        }
        command = build_command(config, Path("/tmp/results with spaces"))
        self.assertEqual(command, [
            "vllm", "bench", "serve", "--base-url", "https://example.com/model", "--insecure",
            "--model", "served", "--ignore-eos", "--num-prompts", "0", "--label", "two words",
            "--goodput", "ttft:5000", "tpot:33.33",
            "--extra-body", '{"chat_template_kwargs":{"enable_thinking":false}}',
            "--save-result", "--result-dir", "/tmp/results with spaces", "--result-filename",
            "benchmark.json",
        ])
        self.assertEqual(shlex.split(shlex.join(command)), command)


class CLIAndHydraTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "benchmark.yaml"
        self.config = {
            "target": {"api_base_url": "https://example.com/v1/", "api_key_env": "TEST_INGRESS_KEY"},
            "benchmark": {"num-prompts": 2},
            "mlflow": {"experiment_name": "test"},
            "output_dir": "custom results",
        }
        self.inspection = self.enterContext(patch("benchmark.inspect_deployment", return_value={"version": "test"}))
        self.execution = self.enterContext(patch("benchmark.run_benchmark"))
        self.dotenv = self.enterContext(patch("dotenv.load_dotenv"))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.stdout = io.StringIO()
        self.enterContext(redirect_stdout(self.stdout))
        self.enterContext(redirect_stderr(io.StringIO()))

    def write_config(self):
        self.path.write_text(yaml.safe_dump(self.config))

    def invoke(self, *args):
        self.write_config()
        with patch.object(sys, "argv", ["benchmark.py", "--config", str(self.path), *args]):
            main()

    def test_dry_run_uses_overrides_without_network_or_credentials(self):
        self.invoke("benchmark.num-prompts=3", "--dry-run", "+benchmark.label=two words")
        command = shlex.split(self.stdout.getvalue())
        self.assertEqual(command[command.index("--num-prompts") + 1], "3")
        self.assertEqual(command[command.index("--label") + 1], "two words")
        self.assertEqual(command[command.index("--base-url") + 1], "https://example.com")
        result_dir = Path(command[command.index("--result-dir") + 1])
        self.assertEqual(result_dir.parent, self.root / "custom results")
        self.assertFalse(result_dir.exists())
        self.dotenv.assert_not_called()
        self.inspection.assert_not_called()
        self.execution.assert_not_called()

    def test_inspect_skips_workload_and_execution(self):
        self.config["simulation"] = {"data_path": "missing.csv"}
        os.environ["TEST_INGRESS_KEY"] = "test-key"
        self.invoke("--inspect")
        self.inspection.assert_called_once()
        self.assertEqual(self.inspection.call_args.args[1], "test-key")
        self.assertIn('"version": "test"', self.stdout.getvalue())
        self.execution.assert_not_called()

    def test_normal_execution_passes_resolved_configuration(self):
        os.environ["TEST_INGRESS_KEY"] = "test-key"
        self.invoke("benchmark.num-prompts=3")
        self.execution.assert_called_once()
        config, deployment, api_key, output_dir, workload_profile = self.execution.call_args.args
        self.assertEqual(config["benchmark"]["num-prompts"], 3)
        self.assertEqual(deployment, {"version": "test"})
        self.assertEqual(api_key, "test-key")
        self.assertEqual(output_dir.parent, self.root / "custom results")
        self.assertIsNone(workload_profile)

    def test_missing_key_prevents_network_access(self):
        with self.assertRaisesRegex(RuntimeError, "Set TEST_INGRESS_KEY"):
            self.invoke()
        self.inspection.assert_not_called()
        self.execution.assert_not_called()

    def test_modes_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit) as error:
            self.invoke("--inspect", "--dry-run")
        self.assertEqual(error.exception.code, 2)
        self.inspection.assert_not_called()

    def test_hydra_escaping_and_unresolved_interpolations(self):
        self.write_config()
        config = load_config(self.path, (
            r"+benchmark.label=hello\,world", "+benchmark.reference=${benchmark.num-prompts}",
        ))
        self.assertEqual(config["benchmark"]["label"], "hello,world")
        self.assertEqual(config["benchmark"]["reference"], "${benchmark.num-prompts}")
        with self.assertRaises(ValueError):
            load_config(self.path, ("+benchmark.reference=${benchmark.num-prompts",))

    def test_hydra_conditional_deletion(self):
        self.write_config()
        config = load_config(self.path, ("~benchmark.num-prompts=2",))
        self.assertNotIn("num-prompts", config["benchmark"])
        with self.assertRaises(ValueError):
            load_config(self.path, ("~benchmark.num-prompts=3",))

    def test_hydra_reserved_keys(self):
        for key in ("hydra", "defaults"):
            with self.subTest(key=key):
                self.config[key] = {}
                self.write_config()
                with self.assertRaises(ValueError):
                    load_config(self.path, ("benchmark.num-prompts=3",))
                del self.config[key]
