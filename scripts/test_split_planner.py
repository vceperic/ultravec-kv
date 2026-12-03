#!/usr/bin/env python3
"""Dependency-free tests for the adaptive decode split planner."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from integrations.vllm.ultravec_vllm.planner import plan_dense_prefix, plan_splits  # noqa: E402


class SplitPlannerTests(unittest.TestCase):
    def test_qwen_long_context_keeps_split32(self) -> None:
        expected = {1: 32, 2: 32, 4: 32, 8: 32, 16: 32}
        for batch, splits in expected.items():
            self.assertEqual(
                plan_splits(
                    batch_size=batch,
                    kv_heads=4,
                    max_seq_len=32768,
                    sm_count=170,
                ).splits,
                splits,
            )

    def test_mistral_single_request_keeps_s32(self) -> None:
        plan = plan_splits(
            batch_size=1,
            kv_heads=8,
            max_seq_len=16384,
            sm_count=170,
        )
        self.assertEqual(plan.splits, 32)
        self.assertEqual(plan.active_ctas, 256)

    def test_short_context_caps_fragmentation(self) -> None:
        self.assertEqual(
            plan_splits(
                batch_size=1,
                kv_heads=4,
                max_seq_len=257,
                sm_count=170,
            ).splits,
            4,
        )

    def test_rejects_nonpositive_inputs(self) -> None:
        with self.assertRaises(ValueError):
            plan_splits(batch_size=0, kv_heads=4, max_seq_len=1, sm_count=170)

    def test_dense_prefix_is_bounded_aligned_and_memory_charged(self) -> None:
        plan = plan_dense_prefix(
            common_prefix_len=32_511,
            max_tokens=16_384,
            min_tokens=4_096,
            kv_heads=4,
        )
        self.assertEqual(plan.active_tokens, 16_384)
        self.assertEqual(plan.promoted_blocks, 1_024)
        self.assertEqual(plan.persistent_bytes_per_layer, 32 * 1024 * 1024)

    def test_dense_prefix_fails_closed_below_threshold(self) -> None:
        plan = plan_dense_prefix(
            common_prefix_len=4_095,
            max_tokens=32_768,
            min_tokens=4_096,
            kv_heads=4,
        )
        self.assertEqual(plan.active_tokens, 0)

    def test_dense_prefix_rejects_unaligned_capacity(self) -> None:
        with self.assertRaises(ValueError):
            plan_dense_prefix(
                common_prefix_len=8_192,
                max_tokens=8_191,
                min_tokens=4_096,
                kv_heads=4,
            )


if __name__ == "__main__":
    unittest.main()
