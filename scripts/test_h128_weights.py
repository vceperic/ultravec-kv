#!/usr/bin/env python3
"""Unit tests for the fail-closed H128 projection fold."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrations/vllm"))

from ultravec_vllm.h128_weights import (  # noqa: E402
    CACHE_DTYPE_H128,
    TRANSFORM_VERSION,
    _fwht_axis,
    fold_model_h128,
)


class Projection(torch.nn.Module):
    def __init__(self, rows: int, columns: int, *, bias: bool) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(rows, columns, dtype=torch.bfloat16)
        )
        self.bias = (
            torch.nn.Parameter(torch.randn(rows, dtype=torch.bfloat16))
            if bias
            else None
        )


class CacheAttention:
    def __init__(self, dtype: str) -> None:
        self.kv_cache_dtype = dtype


class Qwen2Attention(torch.nn.Module):
    def __init__(self, dtype: str = CACHE_DTYPE_H128) -> None:
        super().__init__()
        self.head_dim = 128
        self.num_heads = 4
        self.num_kv_heads = 2
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = Projection(
            self.q_size + self.kv_size * 2, 192, bias=True
        )
        self.o_proj = Projection(160, self.q_size, bias=False)
        self.attn = CacheAttention(dtype)


class Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.compressed = Qwen2Attention()
        self.native = Qwen2Attention("auto")


class H128WeightFoldTests(unittest.TestCase):
    def test_folds_only_v5_layers_and_is_idempotent(self) -> None:
        torch.manual_seed(128)
        model = Model()
        q_size = model.compressed.q_size
        kv_size = model.compressed.kv_size
        value_begin = q_size + kv_size
        original_qkv = model.compressed.qkv_proj.weight.detach().clone()
        original_output = model.compressed.o_proj.weight.detach().clone()
        native_qkv = model.native.qkv_proj.weight.detach().clone()

        self.assertEqual(fold_model_h128(model, tensor_parallel_size=1), 1)
        expected_value = _fwht_axis(
            original_qkv[value_begin:].view(2, 128, 192), 1
        ).to(torch.bfloat16)
        expected_output = _fwht_axis(
            original_output.view(160, 4, 128), 2
        ).to(torch.bfloat16)
        self.assertTrue(torch.equal(
            model.compressed.qkv_proj.weight[value_begin:].view(2, 128, 192),
            expected_value,
        ))
        self.assertTrue(torch.equal(
            model.compressed.o_proj.weight.view(160, 4, 128), expected_output
        ))
        self.assertTrue(torch.equal(model.native.qkv_proj.weight, native_qkv))
        once = model.compressed.qkv_proj.weight.detach().clone()
        self.assertEqual(fold_model_h128(model, tensor_parallel_size=1), 1)
        self.assertTrue(torch.equal(model.compressed.qkv_proj.weight, once))
        self.assertEqual(
            model._ultravec_h128_fold_version, TRANSFORM_VERSION
        )

    def test_rejects_tp_and_mixed_compressed_layouts(self) -> None:
        with self.assertRaisesRegex(ValueError, "tensor_parallel_size=1"):
            fold_model_h128(Model(), tensor_parallel_size=2)
        model = Model()
        model.native.attn.kv_cache_dtype = "ultravec_k8v4g128_v3"
        with self.assertRaisesRegex(ValueError, "cannot coexist"):
            fold_model_h128(model, tensor_parallel_size=1)


if __name__ == "__main__":
    unittest.main()
