"""One-time H128 value/output weight fold for supported vLLM models."""
from __future__ import annotations

import math
from typing import Any

import torch


CACHE_DTYPE_H128 = "ultravec_k8v4h128_v5"
TRANSFORM_VERSION = "normalized_sylvester_h128_v1"
SUPPORTED_ATTENTION_CLASSES = frozenset(
    ("Qwen2Attention", "LlamaAttention", "MistralAttention")
)


def _fwht_axis(values: torch.Tensor, axis: int) -> torch.Tensor:
    """Apply normalized H128 in the fixed seven-stage butterfly order."""
    if values.shape[axis] != 128:
        raise ValueError("H128 weight fold requires a 128-dimensional head")
    transformed = values.float().movedim(axis, -1).contiguous()
    stride = 1
    while stride < 128:
        stage = transformed.view(*transformed.shape[:-1], -1, stride * 2)
        left = stage[..., :stride].clone()
        right = stage[..., stride:].clone()
        stage[..., :stride] = left + right
        stage[..., stride:] = left - right
        stride *= 2
    transformed.mul_(1.0 / math.sqrt(128.0))
    return transformed.movedim(-1, axis)


def _candidate_dtype(module: torch.nn.Module) -> str | None:
    attention = getattr(module, "attn", None)
    value = getattr(attention, "kv_cache_dtype", None)
    return value if isinstance(value, str) else None


def _fold_attention(module: torch.nn.Module) -> None:
    if getattr(module, "_ultravec_h128_fold_version", None) == TRANSFORM_VERSION:
        return
    head_dim = int(getattr(module, "head_dim", 0))
    q_size = int(getattr(module, "q_size", 0))
    kv_size = int(getattr(module, "kv_size", 0))
    num_heads = int(getattr(module, "num_heads", 0))
    num_kv_heads = int(getattr(module, "num_kv_heads", 0))
    if (
        head_dim != 128
        or q_size != num_heads * head_dim
        or kv_size != num_kv_heads * head_dim
    ):
        raise ValueError(
            "H128 supports only d=128 fused-QKV attention with integral local heads"
        )
    qkv_proj = getattr(module, "qkv_proj", None)
    o_proj = getattr(module, "o_proj", None)
    qkv_weight = getattr(qkv_proj, "weight", None)
    o_weight = getattr(o_proj, "weight", None)
    if not isinstance(qkv_weight, torch.nn.Parameter) or not isinstance(
        o_weight, torch.nn.Parameter
    ):
        raise ValueError("H128 requires ordinary fused QKV and output weights")
    expected_qkv_rows = q_size + kv_size * 2
    if qkv_weight.ndim != 2 or qkv_weight.shape[0] != expected_qkv_rows:
        raise ValueError(
            f"H128 fused QKV shape mismatch: {tuple(qkv_weight.shape)}"
        )
    if o_weight.ndim != 2 or o_weight.shape[1] != q_size:
        raise ValueError(f"H128 output shape mismatch: {tuple(o_weight.shape)}")
    if qkv_weight.dtype != torch.bfloat16 or o_weight.dtype != torch.bfloat16:
        raise ValueError("H128 requires unquantized BF16 model weights")
    qkv_bias = getattr(qkv_proj, "bias", None)
    if qkv_bias is not None and (
        not isinstance(qkv_bias, torch.nn.Parameter)
        or qkv_bias.dtype != torch.bfloat16
        or qkv_bias.shape != (expected_qkv_rows,)
    ):
        raise ValueError("H128 fused QKV bias must be an ordinary BF16 vector")

    value_begin = q_size + kv_size
    value_end = value_begin + kv_size
    with torch.no_grad():
        value_weight = qkv_weight[value_begin:value_end].view(
            num_kv_heads, head_dim, qkv_weight.shape[1]
        )
        value_weight.copy_(_fwht_axis(value_weight, 1).to(qkv_weight.dtype))
        if qkv_bias is not None:
            value_bias = qkv_bias[value_begin:value_end].view(
                num_kv_heads, head_dim
            )
            value_bias.copy_(_fwht_axis(value_bias, 1).to(qkv_bias.dtype))
        output_weight = o_weight.view(
            o_weight.shape[0], num_heads, head_dim
        )
        output_weight.copy_(_fwht_axis(output_weight, 2).to(o_weight.dtype))
    setattr(module, "_ultravec_h128_fold_version", TRANSFORM_VERSION)


def fold_model_h128(
    model: torch.nn.Module,
    *,
    tensor_parallel_size: int,
    cache_dtype: str = CACHE_DTYPE_H128,
) -> int:
    """Fold H128 into every V/O projection of an H128 layout (formats v5, v8, v10); return the layer count."""
    if tensor_parallel_size != 1:
        raise ValueError("the H128 weight fold requires tensor_parallel_size=1")
    marker = getattr(model, "_ultravec_h128_fold_version", None)
    if marker == TRANSFORM_VERSION:
        return int(getattr(model, "_ultravec_h128_fold_layers"))
    compressed_dtypes = {
        dtype
        for module in model.modules()
        if (dtype := _candidate_dtype(module)) is not None
        and dtype.startswith("ultravec_")
    }
    incompatible = compressed_dtypes - {cache_dtype}
    if incompatible:
        raise ValueError(
            "the H128 weight fold cannot coexist with other compressed cache layouts: "
            f"{sorted(incompatible)}"
        )
    candidates = [
        module for module in model.modules()
        if _candidate_dtype(module) == cache_dtype
    ]
    if not candidates:
        raise ValueError("H128 layout selected but no matching attention layers were found")
    unsupported = sorted(
        {module.__class__.__name__ for module in candidates}
        - SUPPORTED_ATTENTION_CLASSES
    )
    if unsupported:
        raise ValueError(
            "the H128 weight fold supports only Qwen2/Llama/Mistral attention, got "
            f"{unsupported}"
        )
    for module in candidates:
        _fold_attention(module)
    setattr(model, "_ultravec_h128_fold_version", TRANSFORM_VERSION)
    setattr(model, "_ultravec_h128_fold_layers", len(candidates))
    return len(candidates)

