from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "integrations/reference_attention.py"
SPEC = importlib.util.spec_from_file_location("reference_attention", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ReferenceAttentionTests(unittest.TestCase):
    def test_online_matches_two_pass(self) -> None:
        rng = random.Random(91)
        query = [rng.uniform(-2, 2) for _ in range(8)]
        keys = [[rng.uniform(-2, 2) for _ in range(8)] for _ in range(13)]
        values = [[rng.uniform(-2, 2) for _ in range(5)] for _ in range(13)]
        expected = MODULE.attention(query, keys, values)
        actual = MODULE.online_attention(query, keys, values)
        self.assertLess(max(abs(a - b) for a, b in zip(expected, actual, strict=True)), 2e-15)

    def test_rejects_mismatched_cache_lengths(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.attention([1.0], [[1.0]], [])


if __name__ == "__main__":
    unittest.main()
