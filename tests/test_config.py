import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

import yaml

from benchmark import build_command, load_config


class ConfigOverrideTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "benchmark.yaml"
        self.config = {
            "target": {"api_base_url": "https://example.com/v1", "insecure": True},
            "mlflow": {"experiment_name": "test", "run_name": "default", "upload_artifacts": True},
            "benchmark": {
                "num_prompts": 100,
                "goodput": ["ttft:5000", "tpot:33.33"],
                "extra-body": {
                    "temperature": 0.2,
                    "chat_template_kwargs": {"enable_thinking": False, "other": True},
                },
            },
        }

    def load(self, *overrides):
        self.path.write_text(yaml.safe_dump(self.config))
        return load_config(self.path, overrides)

    def test_unknown_runner_keys(self):
        for override in (
            "benchamrk.num-prompts=500",
            "target.inseucre=false",
            "mlflow.upload_artifcats=false",
            "+simulation.duration_second=60",
            "target={inseucre: false}",
            "+target.inseucre=false",
            "++mlflow.upload_artifcats=false",
        ):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    self.load(override)

    def test_supported_runner_keys_and_optional_flags(self):
        config = self.load(
            "target.insecure=false",
            "mlflow.run_name=load-test",
            "+simulation.data_path=data.csv",
            "+simulation.duration_seconds=60",
            "+benchmark.max_concurrency=8",
            "benchmark.num_prompts=50",
            "benchmark.num-prompts=60",
            'benchmark.goodput=["ttft:200"]',
        )
        self.assertFalse(config["target"]["insecure"])
        self.assertEqual(config["mlflow"]["run_name"], "load-test")
        self.assertEqual(config["simulation"]["duration_seconds"], 60)
        self.assertEqual(config["benchmark"]["max-concurrency"], 8)
        self.assertEqual(config["benchmark"]["num-prompts"], 60)
        self.assertEqual(config["benchmark"]["goodput"], ["ttft:200"])

    def test_unrelated_overrides_preserve_native_yaml_scalars(self):
        for label in (date(2026, 12, 24), datetime(2026, 12, 24, 10, 30)):
            with self.subTest(label=label):
                self.config["benchmark"]["label"] = label
                config = self.load("benchmark.num-prompts=2", "++mlflow.run_type=smoke")
                self.assertEqual(config["benchmark"]["label"], label)
                self.assertEqual(config["benchmark"]["num-prompts"], 2)
                command = build_command(config, self.path.parent)
                self.assertEqual(command[command.index("--label") + 1], str(label))
                self.assertEqual(
                    self.load("benchmark.label=updated")["benchmark"]["label"], "updated"
                )

    def test_nested_extra_body_preserves_siblings(self):
        for json_string in (False, True):
            with self.subTest(json_string=json_string):
                if json_string:
                    self.config["benchmark"]["extra-body"] = json.dumps(
                        self.config["benchmark"]["extra-body"]
                    )
                config = self.load(
                    "benchmark.extra_body.chat_template_kwargs.enable_thinking=true"
                )
                command = build_command(config, self.path.parent)
                extra_body = json.loads(command[command.index("--extra-body") + 1])
                self.assertEqual(extra_body, {
                    "temperature": 0.2,
                    "chat_template_kwargs": {"enable_thinking": True, "other": True},
                })

    def test_nested_extra_body_after_string_override(self):
        config = self.load(
            'benchmark.extra-body=\'{"temperature":0.4,"chat_template_kwargs":{"other":true}}\'',
            "+benchmark.extra-body.chat_template_kwargs.enable_thinking=true",
        )
        self.assertEqual(config["benchmark"]["extra-body"], {
            "temperature": 0.4,
            "chat_template_kwargs": {"other": True, "enable_thinking": True},
        })

    def test_invalid_extra_body_rejected(self):
        self.config["benchmark"]["extra-body"] = "not JSON"
        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            self.load("benchmark.extra-body.chat_template_kwargs.enable_thinking=true")

    def test_incompatible_container_types(self):
        for override in ("benchmark.goodput.bad=ttft:200", "benchmark.extra-body=[1,2]"):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    self.load(override)

    def test_hydra_add_update_delete(self):
        for override in ("benchmark.max-concurrency=8", "+benchmark.num-prompts=2"):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, "Invalid configuration override"):
                    self.load(override)
        config = self.load(
            "+benchmark.max_concurrency=8",
            "++benchmark.max-concurrency=16",
            "++benchmark.num-prompts=2",
            "~benchmark.goodput",
            "~benchmark.extra-body",
            "+benchmark.extra-body={temperature:0.7}",
        )
        self.assertEqual(config["benchmark"]["max-concurrency"], 16)
        self.assertEqual(config["benchmark"]["num-prompts"], 2)
        self.assertNotIn("goodput", config["benchmark"])
        self.assertEqual(config["benchmark"]["extra-body"], {"temperature": 0.7})
        with self.assertRaisesRegex(ValueError, "target.api_base_url"):
            self.load("~target.api_base_url")

    def test_hydra_mapping_merge_and_list_replacement(self):
        config = self.load(
            "benchmark.extra-body={temperature:0.7}",
            "benchmark.goodput=[ttft:200]",
        )
        self.assertEqual(config["benchmark"]["extra-body"], {
            "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False, "other": True},
        })
        self.assertEqual(config["benchmark"]["goodput"], ["ttft:200"])

    def test_hydra_list_index_override(self):
        self.assertEqual(self.load("benchmark.goodput.0=ttft:200")["benchmark"]["goodput"],
                         ["ttft:200", "tpot:33.33"])

    def test_hydra_missing_value_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing mandatory value"):
            self.load("benchmark.num-prompts=???")

    def test_hydra_comma_strings_and_sweep_rejection(self):
        config = self.load('+benchmark.metric-percentiles="50,90,95,99"')
        self.assertEqual(config["benchmark"]["metric-percentiles"], "50,90,95,99")
        with self.assertRaisesRegex(ValueError, "Ambiguous value"):
            self.load("benchmark.num-prompts=2,3")

    def test_runner_managed_flag_rejected(self):
        with self.assertRaisesRegex(ValueError, "Runner-managed flags"):
            self.load("+benchmark.result_dir=/tmp/output")
        for override in ("+simulation.max_model_len=100", "+simulation={data_path:data.csv,max_model_len:100}"):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, "Runner-managed configuration override"):
                    self.load(override)

    def test_run_type(self):
        self.assertEqual(self.load()["mlflow"]["run_type"], "benchmark")
        self.assertEqual(self.load("++mlflow.run_type=smoke")["mlflow"]["run_type"], "smoke")
        with self.assertRaisesRegex(ValueError, "mlflow.run_type"):
            self.load("++mlflow.run_type=typo")

    def test_mlflow_tags_defaults_and_overrides(self):
        self.assertEqual(self.load()["mlflow"]["tags"], {})
        config = self.load(
            "+mlflow.tags.study=qwen3-6-goodput",
            "++mlflow.tags.xp=A2",
            "++mlflow.tags.stage=micro",
            "mlflow.tags.xp=B1",
            "~mlflow.tags.stage",
        )
        self.assertEqual(config["mlflow"]["tags"], {"study": "qwen3-6-goodput", "xp": "B1"})
        self.assertEqual(
            self.load("+mlflow.tags.study=qwen3-6-goodput", "~mlflow.tags")["mlflow"]["tags"],
            {},
        )
        self.config["mlflow"]["tags"] = {"mlflow.note.content": "baseline note"}
        self.assertEqual(
            self.load("benchmark.num-prompts=2")["mlflow"]["tags"],
            {"mlflow.note.content": "baseline note"},
        )

    def test_mlflow_tags_validation(self):
        for override in (
            "+mlflow.tags.run_type=smoke",
            "+mlflow.tags.count=42",
            "+mlflow.tags.flag=true",
            "+mlflow.tags.empty=null",
            "+mlflow.tags=null",
            "+mlflow.tags=[a,b]",
        ):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, "mlflow.tags"):
                    self.load(override)
        self.config["mlflow"]["tags"] = {" ": "value"}
        with self.assertRaisesRegex(ValueError, "mlflow.tags"):
            self.load()

    def test_production_yaml_tags_and_overrides(self):
        path = Path(__file__).resolve().parents[1] / "production.yaml"
        config = load_config(path)
        self.assertEqual(config["mlflow"]["tags"], {
            "study": "qwen3-6-goodput",
            "xp": "baseline",
            "stage": "prod",
            "hardware": "2xL4",
        })
        overridden = load_config(path, ("mlflow.tags.xp=B1", "mlflow.tags.hardware=4xL4"))
        self.assertEqual(overridden["mlflow"]["tags"], {
            "study": "qwen3-6-goodput",
            "xp": "B1",
            "stage": "prod",
            "hardware": "4xL4",
        })

    def test_boolean_overrides_require_booleans(self):
        for key in ("target.insecure", "mlflow.upload_artifacts"):
            for value in ('"false"', '"true"', "flase", "0", "1", "null"):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        self.load(f"{key}={value}")
        config = self.load("target.insecure=false", "mlflow.upload_artifacts=false")
        self.assertIs(config["target"]["insecure"], False)
        self.assertIs(config["mlflow"]["upload_artifacts"], False)
        self.assertNotIn("--insecure", build_command(config, self.path.parent))

    def test_yaml_uses_same_schema_and_overrides_can_correct_values(self):
        self.config["target"]["insecure"] = "false"
        self.config["mlflow"]["upload_artifacts"] = "false"
        with self.assertRaisesRegex(ValueError, "target.insecure"):
            self.load()
        config = self.load("target.insecure=false", "mlflow.upload_artifacts=false")
        self.assertIs(config["target"]["insecure"], False)
        self.assertIs(config["mlflow"]["upload_artifacts"], False)

    def test_runner_schema_rejects_invalid_types(self):
        for override, field in (
            ("+target.api_key_env=42", "target.api_key_env"),
            ("mlflow.run_name=42", "mlflow.run_name"),
            ("mlflow.experiment_name=null", "mlflow.experiment_name"),
            ("+simulation={data_path: data.csv, duration_seconds: false}", "simulation.duration_seconds"),
        ):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, field):
                    self.load(override)

    def test_prefix_cache_settings_and_overrides(self):
        path = Path(__file__).resolve().parents[1] / "production.yaml"
        default_config = load_config(path)
        self.assertEqual(default_config["simulation"]["prefix_cache"]["num_prefixes"], 3)
        config = load_config(path, ("simulation.prefix_cache.num_prefixes=4", "benchmark.request-rate=2"))
        prefix_cache = config["simulation"]["prefix_cache"]
        self.assertEqual(prefix_cache["num_prefixes"], 4)
        self.assertEqual(prefix_cache["hit_rate_percentiles"][42.75], 0.0)
        self.assertEqual(config["benchmark"]["request-rate"], 2)
        config = load_config(path, ("simulation.prefix_cache.enabled=false",))
        self.assertFalse(config["simulation"]["prefix_cache"]["enabled"])
        for override in ("+simulation.prefix_cache.typo=1", "simulation.prefix_cache.enabled=1"):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    load_config(path, (override,))

    def test_unknown_yaml_runner_keys(self):
        self.config["target"]["inseucre"] = False
        with self.assertRaisesRegex(ValueError, "target.inseucre"):
            self.load()

    def test_invalid_api_base_url(self):
        with self.assertRaisesRegex(ValueError, "target.api_base_url"):
            self.load("target.api_base_url=null")

    def test_warmup_settings_defaults_and_validation(self):
        root = Path(__file__).resolve().parents[1]
        for filename in ("benchmark.yaml", "production.yaml"):
            with self.subTest(filename=filename):
                config = load_config(root / filename)
                self.assertEqual(config["warmup"], {"num_requests": 3, "input_tokens": 64, "output_tokens": 16})
                self.assertEqual(config["benchmark"]["num-warmups"], 0)
        config = self.load("+warmup={num_requests: 2}")
        self.assertEqual(config["warmup"], {"num_requests": 2, "input_tokens": 64, "output_tokens": 16})
        disabled = load_config(root / "benchmark.yaml", ("warmup.num_requests=0",))
        self.assertEqual(disabled["warmup"]["num_requests"], 0)
        removed = load_config(root / "benchmark.yaml", ("~warmup",))
        self.assertNotIn("warmup", removed)
        for override in (
            "+warmup.num_requests=-1",
            "+warmup.num_requests=true",
            "+warmup.input_tokens=0",
            "+warmup.output_tokens=0",
            "+warmup.unknown=1",
        ):
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    self.load(override)

    def test_vllm_num_warmups_conflicts(self):
        root = Path(__file__).resolve().parents[1]
        for override in ("benchmark.num-warmups=2", 'benchmark.num-warmups="2"'):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, "Cannot combine runner warmup"):
                    load_config(root / "benchmark.yaml", (override,))
        allowed = load_config(root / "benchmark.yaml", ("warmup.num_requests=0", "benchmark.num-warmups=2"))
        self.assertEqual(allowed["benchmark"]["num-warmups"], 2)
        zero_str = load_config(root / "benchmark.yaml", ('benchmark.num-warmups="0"',))
        self.assertEqual(zero_str["benchmark"]["num-warmups"], "0")
        for override in ("benchmark.num-warmups=2", 'benchmark.num-warmups="2"'):
            with self.subTest(prefix_cache_override=override):
                with self.assertRaisesRegex(ValueError, "simulation.prefix_cache cannot be combined"):
                    load_config(root / "production.yaml", ("warmup.num_requests=0", override))
        allowed_no_cache = load_config(
            root / "production.yaml",
            ("warmup.num_requests=0", "simulation.prefix_cache.enabled=false", "benchmark.num-warmups=2"),
        )
        self.assertEqual(allowed_no_cache["benchmark"]["num-warmups"], 2)
