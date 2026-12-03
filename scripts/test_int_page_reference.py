#!/usr/bin/env python3
"""The int pages' two serializers agree byte for byte.

The kernel probe checks the CUDA writers of the K8V4, G16, H128, S8 and I5 pages against
the reference serializer in `kernels/k8v4_reference.py`; this test checks that reference
against the normative Rust serializers (`ultravec-kv encode-int-pages`) on random rows plus
zero, one-hot spike, tied, large-magnitude and alternating-sign rows over a partial page,
so the kernels' byte parity holds against the Rust serializer as well.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAVE_TORCH = importlib.util.find_spec("torch") is not None
# mode -> (value group size, transform) as the kernel probe passes them
PAGES = {"k8v4": (128, "none"), "g16": (16, "none"), "h128": (128, "h128"),
         "h128s8": (128, "h128s8"), "h128s8i5": (128, "h128s8i5")}


@unittest.skipUnless(HAVE_TORCH and shutil.which("cargo"), "needs torch and cargo")
class IntPageReference(unittest.TestCase):
    def test_reference_pages_equal_the_rust_serializers(self) -> None:
        import torch
        sys.path.insert(0, str(ROOT / "kernels"))
        from k8v4_reference import reference_bytes

        generator = torch.Generator().manual_seed(5090)
        tokens, heads = 40, 3   # two full pages and a partial one
        key = torch.randn(tokens, heads, 128, generator=generator) * 3
        value = torch.randn(tokens, heads, 128, generator=generator) * 2
        key[1] = 0
        value[1] = 0
        value[2] = 0
        value[2, :, 5] = 50.0
        value[3] = 1.0
        key[3] = -1.0
        value[4] *= 300
        key[4] *= 300
        value[5] = torch.tensor([(-1) ** i * (i % 7) for i in range(128)], dtype=torch.float32)
        key, value = key.bfloat16(), value.bfloat16()
        interleaved = torch.stack([key, value], dim=2).reshape(tokens, heads, 256).contiguous()
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "input.bin"
            source.write_bytes(interleaved.view(torch.int16).numpy().tobytes())
            for mode, (group, transform) in PAGES.items():
                with self.subTest(page=mode):
                    target = Path(work) / f"{mode}.bin"
                    subprocess.run(["cargo", "run", "--locked", "--quiet", "--", "encode-int-pages", mode,
                                    str(tokens), str(heads), str(source), str(target)], cwd=ROOT, check=True)
                    rust = target.read_bytes()
                    reference = bytes(reference_bytes(key, value, group, transform))
                    self.assertEqual(len(rust), len(reference))
                    mismatches = sum(a != b for a, b in zip(rust, reference))
                    self.assertEqual(mismatches, 0, f"{mode}: {mismatches} of {len(rust)} bytes differ")


if __name__ == "__main__":
    unittest.main()
