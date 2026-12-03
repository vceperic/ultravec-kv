#!/usr/bin/env python3
"""The TurboQuant replay arm: preset accounting and codec properties on the CPU, and the
port against vLLM 0.20.0's own store and dequant kernels when ULTRAVEC_VLLM_SOURCE names
the vLLM 0.20.0 source tree (natively on CUDA, else under Triton's CPU interpreter)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import turboquant_port as tq  # noqa: E402


class Presets(unittest.TestCase):
    def test_slot_bytes_are_vllms(self) -> None:
        # vLLM 0.20.0's tests/quantization/test_turboquant.py (PRESET_EXPECTED) at head_dim=128
        self.assertEqual((tq.PRESETS["turboquant_k8v4"].key_bytes(128), tq.PRESETS["turboquant_k8v4"].slot_bytes(128)), (128, 196))
        self.assertEqual((tq.PRESETS["turboquant_4bit_nc"].key_bytes(128), tq.PRESETS["turboquant_4bit_nc"].slot_bytes(128)), (66, 134))

    def test_boundary_layers_are_the_first_and_last_two(self) -> None:
        self.assertEqual(tq.boundary_layers(28), [0, 1, 26, 27])
        self.assertEqual(tq.boundary_layers(32), [0, 1, 30, 31])

    def test_centroids_are_sorted_and_symmetric(self) -> None:
        c = tq.lloyd_max_centroids(128, 4)
        self.assertEqual(len(c), 16)
        self.assertTrue(all(a < b for a, b in zip(c, c[1:])))
        for a, b in zip(c, reversed(c)):
            self.assertAlmostEqual(a, -b, places=12)


class Codec(unittest.TestCase):
    def setUp(self) -> None:
        g = torch.Generator().manual_seed(5)
        self.k = (torch.randn(512, 128, generator=g) * 3).to(torch.bfloat16)
        self.v = torch.randn(512, 128, generator=g).to(torch.bfloat16)

    def test_values_land_within_half_a_step(self) -> None:
        for preset in tq.PRESETS.values():
            codes = tq.encode(self.k, self.v, preset)
            _, values = tq.decode(codes, preset, 128)
            step = codes.value_scale16.float()[:, None]
            err = (values - self.v.float()).abs()
            # half a step, plus the fp16 rounding of the stored scale and minimum
            self.assertTrue(bool((err <= 0.5 * step + 15 * step * 2**-10 + self.v.float().abs().amax() * 2**-10).all()))

    def test_mse_keys_keep_their_norm(self) -> None:
        preset = tq.PRESETS["turboquant_4bit_nc"]
        keys, _ = tq.roundtrip(self.k, self.v, preset)
        torch.testing.assert_close(keys.norm(dim=1), self.k.float().norm(dim=1), rtol=2e-3, atol=0)

    def test_fp8_keys_saturate(self) -> None:
        preset = tq.PRESETS["turboquant_k8v4"]
        k = torch.tensor([[1000.0, -700.0] + [0.5] * 126], dtype=torch.bfloat16)
        keys, _ = tq.roundtrip(k, k, preset)
        self.assertEqual(keys[0, :2].tolist(), [448.0, -448.0])

    def test_pack_layout(self) -> None:
        preset = tq.PRESETS["turboquant_4bit_nc"]
        codes = tq.encode(self.k[:1], self.v[:1], preset)
        slot = tq.pack(codes, preset, 128)[0]
        self.assertEqual(slot.numel(), 134)
        self.assertEqual(int(slot[0]) & 0xF, int(codes.key_idx[0, 0]))
        self.assertEqual(int(slot[0]) >> 4, int(codes.key_idx[0, 1]))
        norm = int(slot[64]) | (int(slot[65]) << 8)
        self.assertEqual(norm, int(codes.key_norm16.view(torch.int16)[0]) & 0xFFFF)


@unittest.skipUnless(os.environ.get("ULTRAVEC_VLLM_SOURCE"), "set ULTRAVEC_VLLM_SOURCE to the vLLM 0.20.0 source tree")
class AgainstVllm(unittest.TestCase):
    def test_port_matches_vllm_kernels(self) -> None:
        if importlib.util.find_spec("triton") is None:
            self.skipTest("the vLLM kernels need triton")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            subprocess.run([sys.executable, str(HERE / "check_turboquant_port.py"), "--device", device,
                            "--tokens", "512" if device == "cpu" else "4096", "--output", str(out)],
                           check=True, capture_output=True, text=True)
            report = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(report["presets"])
        for name, result in report["presets"].items():
            self.assertTrue(report["within_stated_tolerance"][name], (name, result))
            if device == "cpu":  # the interpreter divides in IEEE f32, as the port does
                self.assertEqual(result["cache_byte_mismatches"], 0, name)


if __name__ == "__main__":
    unittest.main()
