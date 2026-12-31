"""Exercise metadata discovery against simulated HTTP responses."""

import io
import json
import ssl
import unittest
from contextlib import redirect_stderr
from urllib.error import URLError
from unittest.mock import patch

from benchmark import get_json, inspect_deployment


class DeploymentInspectionTests(unittest.TestCase):
    def setUp(self):
        self.config = {"target": {"api_base_url": "https://example.com/model/v1"}}
        self.key = "test-api-key"
        self.get_json = self.enterContext(patch("benchmark.get_json"))
        self.urlopen = self.enterContext(patch("benchmark.urlopen"))
        self.enterContext(redirect_stderr(io.StringIO()))
        exposition = (
            '# TYPE vllm:cache_config_info gauge\n'
            'vllm:cache_config_info{engine="0",block_size="16",enable_prefix_caching="True",ignored="x"} 1\n'
            'vllm:cache_config_info{engine="1",block_size="32"} 1\n'
        )
        self.urlopen.return_value.__enter__.return_value.read.return_value = exposition.encode()

    def test_server_info_json_and_environment(self):
        settings = {"model_config": {"max_model_len": 1024}, "api_key": self.key}
        self.get_json.side_effect = [
            {"data": [{"id": "model", "root": "root", "max_model_len": 1024, "ignored": 1}]},
            {"version": "0.21.0"},
            {"vllm_config": json.dumps(settings), "vllm_env": {"HF_TOKEN": self.key},
             "system_env": {"platform": "linux"}},
        ]
        info = inspect_deployment(self.config, self.key)
        self.assertEqual(info, {
            "models": {"data": [{"id": "model", "root": "root", "max_model_len": 1024}]},
            "version": "0.21.0",
            "server_info": {"model_config": {"max_model_len": 1024}, "api_key": "[REDACTED]"},
            "vllm_env": {"HF_TOKEN": "[REDACTED]"}, "system_env": {"platform": "linux"},
            "cache_config": {
                "engine_0": {"block_size": "16", "enable_prefix_caching": "True"},
                "engine_1": {"block_size": "32"},
            },
        })
        calls = self.get_json.call_args_list
        self.assertEqual([call.args[0] for call in calls], [
            "https://example.com/model/v1/models", "https://example.com/model/version",
            "https://example.com/model/server_info?config_format=json",
        ])
        for call in calls:
            self.assertEqual(call.args[1], self.key)
            self.assertTrue(call.args[2].check_hostname)
            self.assertEqual(call.args[2].verify_mode, ssl.CERT_REQUIRED)
        request = self.urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.com/model/metrics")
        self.assertEqual(request.get_header("Authorization"), f"Bearer {self.key}")

    def test_server_info_unavailable_uses_metrics_fallback(self):
        self.config["target"]["insecure"] = True
        self.get_json.side_effect = [{"data": [{"id": "model"}]}, {"version": "0.21.0"},
                                     URLError("disabled")]
        info = inspect_deployment(self.config, self.key)
        self.assertNotIn("server_info", info)
        self.assertIn("disabled", info["server_info_error"])
        self.assertEqual(info["cache_config"]["engine_0"]["block_size"], "16")
        context = self.urlopen.call_args.kwargs["context"]
        self.assertFalse(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_NONE)

    def test_malformed_and_unreachable_endpoints(self):
        self.get_json.side_effect = [{"unexpected": []}, TimeoutError("timeout"),
                                     {"vllm_config": "invalid JSON"}]
        self.urlopen.side_effect = URLError("unavailable")
        info = inspect_deployment(self.config, self.key)
        self.assertEqual(set(info), {"models_error", "version_error", "server_info_error", "metrics_error"})

    def test_get_json_passes_authorization_and_timeout(self):
        self.urlopen.return_value.__enter__.return_value = io.StringIO('{"value": 1}')
        context = ssl.create_default_context()
        self.assertEqual(get_json("https://example.com/v1/models", self.key, context), {"value": 1})
        request = self.urlopen.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), f"Bearer {self.key}")
        self.assertEqual(self.urlopen.call_args.kwargs, {"timeout": 15, "context": context})
