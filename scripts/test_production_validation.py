#!/usr/bin/env python3
"""Unit tests for the resumable RTX 5090 production campaign."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/run_production_validation_5090.py"
SPEC = importlib.util.spec_from_file_location("production_validation", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ProductionValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = json.loads(
            (ROOT / "configs/campaign-production-5090.json").read_text(
                encoding="utf-8"
            )
        )
        # The campaign names the vLLM environment by placeholder; these tests
        # substitute a synthetic environment that has the files the runner checks
        # for, so they pass on any host.
        self._scratch = tempfile.TemporaryDirectory(prefix="ultravec-kv-test-env-")
        self.addCleanup(self._scratch.cleanup)
        base = Path(self._scratch.name)
        venv = base / "venv"
        source = base / "vllm"
        for relative in ("bin/python", "bin/vllm", "lib/python3.12/site-packages/torch/lib/keep"):
            (venv / relative).parent.mkdir(parents=True, exist_ok=True)
            (venv / relative).write_bytes(b"")
        (source / "vllm").mkdir(parents=True, exist_ok=True)
        (source / "vllm/_C.abi3.so").write_bytes(b"")
        (source / "vllm/__init__.py").write_bytes(b"")
        self.vllm_source = source
        nvidia = base / "nvidia"
        for component in ("cudnn", "cusparselt", "nccl", "nvshmem"):
            (nvidia / component / "lib").mkdir(parents=True, exist_ok=True)
        hub = base / "hub"
        for model in self.config["models"].values():
            snapshot = hub / model["source_cache_repo"] / "snapshots" / model["revision"]
            snapshot.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "tokenizer.json"):
                (snapshot / name).write_bytes(b"{}")
        env = mock.patch.dict(
            os.environ,
            {"ULTRAVEC_VLLM_VENV": str(venv), "ULTRAVEC_VLLM_SOURCE": str(source),
             "ULTRAVEC_NVIDIA_PACKAGES": str(nvidia), "HF_HUB_CACHE": str(hub)},
        )
        env.start()
        self.addCleanup(env.stop)

    def test_frozen_campaign_expands_exact_matrix(self) -> None:
        MODULE.validate_campaign(self.config)
        points = MODULE.matrix_points(self.config)
        self.assertEqual(len(points), 45)
        self.assertEqual(sum(point.layout == "shared" for point in points), 12)
        self.assertEqual(sum(point.layout == "unique" for point in points), 33)
        self.assertEqual({point.seed for point in points}, {5090, 5091, 5092})
        saturation_c32 = [
            point for point in points
            if point.family.endswith("unique-saturation")
            and point.concurrency == 32
        ]
        self.assertEqual(len(saturation_c32), 3)
        self.assertTrue(all(point.requests == 64 for point in saturation_c32))

    def test_matrix_summary_pairs_the_configured_backends(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = MODULE.CampaignRunner.__new__(MODULE.CampaignRunner)
            runner.output = Path(directory)
            runner.identity = {"campaign_id": "test"}
            runner.config = {
                "backends": ["bf16", "ultravec"],
                "gates": self.config["gates"],
            }
            point = {
                "family": "p16-o1",
                "layout": "shared",
                "prompt_tokens": 16,
                "output_tokens": 1,
                "concurrency": 8,
            }
            for backend, throughput in (("bf16", 10.0), ("ultravec", 11.0)):
                path = (
                    runner.output / "checkpoints" / "matrix" / backend
                    / "point.json"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({
                    "point": point,
                    "metrics": {"output_throughput": throughput},
                    "nvml": {"energy_joules": 1.0},
                }), encoding="utf-8")
                summary_path = (
                    runner.output / "servers" / "matrix" / "model" / backend
                    / "summary.json"
                )
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(json.dumps({
                    "kv_cache_capacity_tokens": (
                        240 if backend == "ultravec" else 100
                    ),
                }), encoding="utf-8")
            summary = runner.summarize_matrix()
            self.assertEqual(len(summary["pairs"]), 1)
            self.assertAlmostEqual(summary["pairs"][0]["throughput_ratio"], 1.1)
            self.assertEqual(summary["capacity_tokens"], {
                "bf16": 100, "ultravec": 240,
            })
            self.assertAlmostEqual(summary["capacity_ratio"], 2.4)

    def test_campaign_rejects_context_overflow(self) -> None:
        self.config["matrix"]["long_generation"][0]["output_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "exceeds model window"):
            MODULE.validate_campaign(self.config)

    def test_quality_reserves_more_headroom_than_performance_runs(self) -> None:
        MODULE.validate_campaign(self.config)
        self.assertLess(
            self.config["quality"]["gpu_memory_utilization"],
            self.config["runtime"]["gpu_memory_utilization"],
        )
        self.config["quality"]["gpu_memory_utilization"] = 0.91
        with self.assertRaisesRegex(ValueError, "quality gpu memory"):
            MODULE.validate_campaign(self.config)

    def test_quality_windows_respect_model_specific_context(self) -> None:
        MODULE.validate_campaign(self.config)
        self.assertEqual(self.config["models"]["mistral7"]["max_model_len"], 4096)
        self.assertEqual(self.config["models"]["mistral7"]["quality_tokens"], 4095)
        self.config["models"]["mistral7"]["quality_tokens"] = 4096
        with self.assertRaisesRegex(ValueError, "quality window"):
            MODULE.validate_campaign(self.config)

    def test_target_prompt_logprobs_are_token_aligned(self) -> None:
        rows = [
            None,
            {"11": {"logprob": -0.5}, "7": {"logprob": -2.0}},
            {"12": {"logprob": -0.25}},
        ]
        self.assertEqual(
            MODULE.CampaignRunner.target_prompt_logprobs([10, 11, 12], rows),
            [-0.5, -0.25],
        )
        with self.assertRaisesRegex(RuntimeError, "absent"):
            MODULE.CampaignRunner.target_prompt_logprobs(
                [10, 99, 12], rows
            )

    def test_sanitizer_summaries_are_tool_specific(self) -> None:
        self.assertTrue(MODULE.CampaignRunner.sanitizer_clean(
            "memcheck", "========= ERROR SUMMARY: 0 errors"
        ))
        self.assertTrue(MODULE.CampaignRunner.sanitizer_clean(
            "racecheck", "========= RACECHECK SUMMARY: 0 hazards displayed"
        ))
        self.assertFalse(MODULE.CampaignRunner.sanitizer_clean(
            "memcheck", "========= ERROR SUMMARY: 2 errors"
        ))

    def test_all_auto_dispatch_profiles_are_required(self) -> None:
        self.assertEqual(MODULE.AUTO_DISPATCH_SPLITS, {1, 2, 4, 8, 16, 32})

    def test_uniform_layout_selection_is_versioned_and_fail_closed(self) -> None:
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["g128"]["cache_dtype"],
            "ultravec_k8v4g128_v3",
        )
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["g16"]["cache_dtype"],
            "ultravec_k8v4g16_v4",
        )
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["h128"]["cache_dtype"],
            "ultravec_k8v4h128_v5",
        )
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["h128k"]["cache_dtype"],
            "ultravec_k8v4h128k_v6",
        )
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["sh128k"]["cache_dtype"],
            "ultravec_k8v4sh128k_v7",
        )
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["h128s8"]["cache_dtype"],
            "ultravec_k8v4h128s8_v8",
        )
        self.assertEqual(
            MODULE.ULTRAVEC_LAYOUTS["h128s8i5"]["cache_dtype"],
            "ultravec_k8v4h128s8i5_v10",
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unknown UltraVec layout"):
                MODULE.CampaignRunner(
                    ROOT / "configs/campaign-production-5090.json",
                    Path(directory),
                    resume=False,
                    dry_run=True,
                    soak_seconds_override=None,
                    ultravec_layout="g32",
                )

    def test_g16_environment_identity_records_layout(self) -> None:
        with mock.patch.object(MODULE, "run_text") as run_text, mock.patch.object(
            MODULE.subprocess, "run"
        ) as run:
            run_text.side_effect = [
                "2.11.0+cu128\n" + str(self.vllm_source / "vllm/__init__.py"),
                "revision",
                "nvcc",
                "NVIDIA GeForce RTX 5090, 570.124.04",
            ]
            run.return_value.stdout = b""
            environment, details = MODULE.runtime_environment(self.config, "g16")
        self.assertEqual(environment["ULTRAVEC_KV_VALUE_GROUP_SIZE"], "16")
        self.assertEqual(details["ultravec_layout"], "g16")
        self.assertEqual(details["ultravec_cache_dtype"], "ultravec_k8v4g16_v4")

    def test_h128_environment_identity_records_transform(self) -> None:
        with mock.patch.object(MODULE, "run_text") as run_text, mock.patch.object(
            MODULE.subprocess, "run"
        ) as run:
            run_text.side_effect = [
                "2.11.0+cu128\n" + str(self.vllm_source / "vllm/__init__.py"),
                "revision",
                "nvcc",
                "NVIDIA GeForce RTX 5090, 570.124.04",
            ]
            run.return_value.stdout = b""
            environment, details = MODULE.runtime_environment(self.config, "h128")
        self.assertEqual(environment["ULTRAVEC_KV_VALUE_GROUP_SIZE"], "128")
        self.assertEqual(environment["ULTRAVEC_KV_TRANSFORM"], "h128")
        self.assertEqual(details["ultravec_layout"], "h128")
        self.assertEqual(details["ultravec_cache_dtype"], "ultravec_k8v4h128_v5")

    def test_h128s8_environment_identity_records_transform(self) -> None:
        with mock.patch.object(MODULE, "run_text") as run_text, mock.patch.object(
            MODULE.subprocess, "run"
        ) as run:
            run_text.side_effect = [
                "2.11.0+cu128\n" + str(self.vllm_source / "vllm/__init__.py"),
                "revision",
                "nvcc",
                "NVIDIA GeForce RTX 5090, 570.124.04",
            ]
            run.return_value.stdout = b""
            environment, details = MODULE.runtime_environment(self.config, "h128s8")
        self.assertEqual(environment["ULTRAVEC_KV_VALUE_GROUP_SIZE"], "128")
        self.assertEqual(environment["ULTRAVEC_KV_TRANSFORM"], "h128s8")
        self.assertEqual(details["ultravec_layout"], "h128s8")
        self.assertEqual(
            details["ultravec_cache_dtype"], "ultravec_k8v4h128s8_v8"
        )

    def test_h128s8i5_environment_identity_records_transform(self) -> None:
        with mock.patch.object(MODULE, "run_text") as run_text, mock.patch.object(
            MODULE.subprocess, "run"
        ) as run:
            run_text.side_effect = [
                "2.11.0+cu128\n" + str(self.vllm_source / "vllm/__init__.py"),
                "revision",
                "nvcc",
                "NVIDIA GeForce RTX 5090, 570.124.04",
            ]
            run.return_value.stdout = b""
            environment, details = MODULE.runtime_environment(
                self.config, "h128s8i5"
            )
        self.assertEqual(environment["ULTRAVEC_KV_VALUE_GROUP_SIZE"], "128")
        self.assertEqual(environment["ULTRAVEC_KV_TRANSFORM"], "h128s8i5")
        self.assertEqual(details["ultravec_layout"], "h128s8i5")
        self.assertEqual(
            details["ultravec_cache_dtype"], "ultravec_k8v4h128s8i5_v10"
        )

    def test_skip_layers_are_model_qualified_and_deduplicated(self) -> None:
        self.assertEqual(
            MODULE.parse_skip_layer_specs(
                ["qwen7:27", "mistral7:31", "qwen7:27", "qwen7:0"]
            ),
            {"mistral7": (31,), "qwen7": (0, 27)},
        )
        with self.assertRaisesRegex(ValueError, "MODEL:LAYER"):
            MODULE.parse_skip_layer_specs(["27"])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            MODULE.parse_skip_layer_specs(["qwen7:-1"])

    def test_percentile_uses_nearest_observation(self) -> None:
        self.assertEqual(MODULE.percentile([3.0, 1.0, 2.0], 0.5), 2.0)
        self.assertEqual(MODULE.percentile([], 0.99), None)

    def test_repeated_soak_prompts_preserve_only_the_shared_prefix(self) -> None:
        prompt = list(range(64))
        unchanged = MODULE.repeated_prompt_variant(prompt, 0, 32, 1000)
        repeated = MODULE.repeated_prompt_variant(prompt, 1, 32, 1000)
        self.assertIs(unchanged, prompt)
        self.assertEqual(repeated[:32], prompt[:32])
        self.assertNotEqual(repeated[32], prompt[32])
        self.assertNotEqual(repeated[48], prompt[48])
        self.assertEqual(repeated[33:48], prompt[33:48])

    @unittest.skipUnless(importlib.util.find_spec("aiohttp") is not None, "the soak client needs aiohttp")
    def test_soak_client_accepts_32k_prompt_token_sse_line(self) -> None:
        runner = MODULE.CampaignRunner.__new__(MODULE.CampaignRunner)
        runner.base_url = "http://test"
        session_context = mock.MagicMock()
        session_context.__aenter__ = mock.AsyncMock(return_value=mock.MagicMock())
        session_context.__aexit__ = mock.AsyncMock(return_value=None)
        with mock.patch(
            "aiohttp.ClientSession", return_value=session_context
        ) as client_session:
            rows = asyncio.run(
                runner.stream_soak(
                    "model", [[1] * 32_256], 512, 1, 0, 5090, 0, 128_000
                )
            )
        self.assertEqual(rows, [])
        self.assertGreater(MODULE.SOAK_STREAM_READ_BUFSIZE, 128 * 1024)
        self.assertEqual(
            client_session.call_args.kwargs["read_bufsize"],
            MODULE.SOAK_STREAM_READ_BUFSIZE,
        )

    def test_empty_json_response_is_only_accepted_when_requested(self) -> None:
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b""
        with mock.patch.object(MODULE.request, "urlopen", return_value=response):
            self.assertEqual(
                MODULE.fetch_json("http://test/reset", allow_empty=True), {}
            )
            with self.assertRaises(json.JSONDecodeError):
                MODULE.fetch_json("http://test/completions")

    def test_resume_rejects_checkpoint_artifact_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner = MODULE.CampaignRunner(
                ROOT / "configs/campaign-production-5090.json",
                output,
                resume=True,
                dry_run=False,
                soak_seconds_override=None,
            )
            runner.identity = {"test": "identity"}
            raw = output / "raw.json"
            raw.write_text("first", encoding="utf-8")
            runner.save_checkpoint(
                "matrix", "bf16", "point",
                {
                    "status": "pass", "raw_result": "raw.json",
                    "raw_result_sha256": MODULE.sha256_file(raw),
                },
            )
            self.assertTrue(runner.checkpoint_done("matrix", "bf16", "point"))
            raw.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "artifact drift"):
                runner.checkpoint_done("matrix", "bf16", "point")

    def test_server_attempt_logs_are_monotonic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            server_dir = Path(directory)
            (server_dir / "server-attempt-001.log").touch()
            (server_dir / "server-attempt-not-a-number.log").touch()
            self.assertEqual(MODULE.next_server_attempt(server_dir), 2)


if __name__ == "__main__":
    unittest.main()
