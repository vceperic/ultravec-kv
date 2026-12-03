# SPDX-License-Identifier: MIT
# Re-expresses the quantizer arithmetic and cache-window rule of KIVI
# (https://github.com/jy-yuan/KIVI), Copyright (c) 2024 jiayi yuan, MIT License
# (LICENSES/KIVI-MIT.txt).
"""KIVI's KV-cache quantizer and cache state, ported to torch for the offline replay.

KIVI (Liu et al., ICML 2024) quantizes keys per channel in groups of G tokens and values
per token in groups of G channels, asymmetric min/max at 2 or 4 bits, and keeps the
most recent tokens in full precision. Pinned implementation: github.com/jy-yuan/KIVI at
876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6 (MIT; see baselines/manifest.toml):

  quantizer   quant/new_pack.py `triton_quantize_and_pack_along_last_dim`: in the cache
              dtype (fp16), mn = min and mx = max per group, scale = (mx - mn)/(2^b - 1),
              codes = round(clamp((x - mn)/scale, 0, 2^b - 1)); scale and mn stored fp16.
              Dequantization (quant/csrc/gemv_cuda.cu) is scale * code + mn in f32.
  cache state models/llama_kivi.py: a decode step appends its key to the full-precision
              key buffer, attends, and only then quantizes the buffer if it holds R
              tokens; it appends its value to the value buffer, attends, and then
              quantizes the oldest value if the buffer holds R + 1. Prefill quantizes
              keys up to the last multiple of R and values up to the last R tokens.
              Either way, the step at position i reads the key of token j quantized iff
              j < floor(i/R) * R and its value quantized iff j < i - R.

Paper configuration (KIVI Sec. 4.1): G = 32 in every experiment, R = 128.

The replay protocol scores every position against the cache that position would read,
so a KIVI arm cannot be one quantized copy of the cache: `TieredRows` carries the
quantized rows together with the two windows, and `tiered_attention` attends each query
to the quantized or the original row of each earlier token as the rule above selects.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

GROUP = 32
RESIDUAL = 128
REVISION = "876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6"


def group_quantize(x16: torch.Tensor, bits: int, dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KIVI's group quantizer on fp16 groups laid along `dim`: (int32 codes, fp16 scale,
    fp16 mn), every step in fp16 as `quant_and_pack_*` and the Triton path compute it."""
    max_int = 2**bits - 1
    mn = x16.amin(dim=dim, keepdim=True)
    mx = x16.amax(dim=dim, keepdim=True)
    scale = (mx - mn) / max_int
    code = ((x16 - mn) / scale).clamp(0, max_int).round()
    # A constant group has a zero scale, which KIVI's quantizer divides by; its dequant
    # reads scale * code + mn = mn for any code, so the port sets that code to zero explicitly.
    code = torch.where(scale > 0, code, torch.zeros_like(code))
    return code.to(torch.int32), scale, mn


def _group_dequant(x16: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Quantize, then dequantize as KIVI's attention kernels do: f32 scale * code + mn."""
    code, scale, mn = group_quantize(x16, bits, dim)
    return code.float() * scale.float() + mn.float()


def quantize_keys(k: torch.Tensor, bits: int, group: int = GROUP, block: int = RESIDUAL) -> torch.Tensor:
    """k: [layers, tokens, heads, d]. Per-channel groups of `group` tokens from token 0.
    Only tokens inside a completed `block` are ever read quantized; the rest are returned
    unchanged (and never selected by `tiered_attention`)."""
    if block % group:
        raise ValueError("KIVI requires the residual length to be a multiple of the group size")
    layers, tokens, heads, d = k.shape
    out = k.float().clone()
    complete = tokens // block * block
    if complete:
        x16 = k[:, :complete].to(torch.float16).reshape(layers, complete // group, group, heads, d)
        out[:, :complete] = _group_dequant(x16, bits, dim=2).reshape(layers, complete, heads, d)
    return out


def quantize_values(v: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """v: [layers, tokens, heads, d]. Per-token groups of `group` channels."""
    layers, tokens, heads, d = v.shape
    if d % group:
        raise ValueError("head dimension must be a multiple of the KIVI group size")
    x16 = v.to(torch.float16).reshape(layers, tokens, heads, d // group, group)
    return _group_dequant(x16, bits, dim=4).reshape(layers, tokens, heads, d)


def row_bytes(bits: int, d: int, group: int = GROUP) -> tuple[int, int]:
    """(K, V) bytes per quantized token and head: codes plus the fp16 (scale, mn) pairs,
    per channel per `group` tokens for keys and per `group` channels for values."""
    return bits * d // 8 + 4 * d // group, bits * d // 8 + 4 * d // group


def window_end_bytes(bits: int, d: int, tokens: int, residual: int = RESIDUAL, group: int = GROUP) -> float:
    """Resident K+V bytes per token and head at a window's last position: quantized rows
    plus the bf16 key and value windows that position reads."""
    kb, vb = row_bytes(bits, d, group)
    last = tokens - 1
    full_keys = last - last // residual * residual + 1
    full_values = min(tokens, residual + 1)
    full_row = 2 * d
    return ((tokens - full_keys) * kb + full_keys * full_row
            + (tokens - full_values) * vb + full_values * full_row) / tokens


@dataclass
class TieredRows:
    """A cache whose precision depends on the reading position. `rows` is every token's
    quantized [K | V] (f32, laid out like the replay's input rows); position i reads token
    j's key from it iff j < floor(i / key_window) * key_window and its value iff
    j < i - value_window, and the original row otherwise."""
    rows: torch.Tensor
    key_window: int
    value_window: int


def selection(i: torch.Tensor, j: torch.Tensor, key_window: int, value_window: int):
    """(key quantized, value quantized, causal) masks for query positions i and keys j."""
    return j < torch.div(i, key_window, rounding_mode="floor") * key_window, j < i - value_window, j <= i


def blocks(tokens: int, key_window: int, value_window: int, device=None) -> list[tuple[bool, bool]]:
    """The (key quantized, value quantized) combinations some causal (i, j) pair uses; each
    becomes one copy of the sequence in the attention's key axis."""
    i = torch.arange(tokens, device=device)[:, None]
    j = torch.arange(tokens, device=device)[None, :]
    kq, vq, causal = selection(i, j, key_window, value_window)
    return [(a, b) for a in (True, False) for b in (True, False)
            if bool((causal & (kq == a) & (vq == b)).any())]


def tiered_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, tokens: int,
                     combos: list[tuple[bool, bool]], key_window: int, value_window: int,
                     scaling: float | None, chunk: int = 512, query_offset: int = 0,
                     sliding_window: int | None = None) -> torch.Tensor:
    """query [B, Hq, L, d] at positions query_offset .. query_offset + L - 1; key and value
    [B, Hk, len(combos) * tokens, d], one copy of the `tokens`-long sequence per combination
    in `combos` order (quantized or original keys and values as the combination says).
    Returns [B, L, Hq, d]. Every causal (i, j) pair falls in exactly one copy, so each query
    attends to each earlier token once, through the row the KIVI cache state gives it; with
    a sliding window W, only the tokens j > i - W (the model's own rule)."""
    batch, heads, length, d = query.shape
    if length + query_offset != tokens or key.shape[2] != len(combos) * tokens:
        raise ValueError("tiered attention expects queries ending at the last cached token and one key copy per block")
    groups = heads // key.shape[1]
    out = torch.empty(batch, length, heads, d, dtype=query.dtype, device=query.device)
    for a in range(0, length, chunk):
        b = min(a + chunk, length)
        end = query_offset + b                              # keys this chunk can see: 0 .. end - 1
        i = torch.arange(query_offset + a, end, device=query.device)[:, None]
        j = torch.arange(end, device=query.device)[None, :]
        kq, vq, causal = selection(i, j, key_window, value_window)
        if sliding_window is not None:
            causal = causal & (j > i - sliding_window)
        mask = torch.cat([causal & (kq == ck) & (vq == cv) for ck, cv in combos], dim=1)
        ks = torch.cat([key[:, :, m * tokens: m * tokens + end] for m in range(len(combos))], dim=2)
        vs = torch.cat([value[:, :, m * tokens: m * tokens + end] for m in range(len(combos))], dim=2)
        if groups > 1:
            ks = ks.repeat_interleave(groups, dim=1)
            vs = vs.repeat_interleave(groups, dim=1)
        o = F.scaled_dot_product_attention(query[:, :, a:b], ks, vs, attn_mask=mask[None, None], scale=scaling)
        out[:, a:b] = o.transpose(1, 2)
    return out
