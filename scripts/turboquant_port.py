# SPDX-License-Identifier: Apache-2.0
# Portions derived from vLLM 0.20.0 (https://github.com/vllm-project/vllm), Copyright
# contributors to the vLLM project, licensed under the Apache License, Version 2.0
# (LICENSES/Apache-2.0.txt). Modified by Vladimir Čeperić, 2026: the store and
# dequantization arithmetic re-expressed in torch for the offline replay; see
# baselines/LICENSES.md for what was ported.
"""TurboQuant's KV-cache codec as vLLM 0.20.0 serves it, ported to torch for the replay.

vLLM 0.20.0 is the only TurboQuant implementation this artifact can pin: the
`turboquant_*` cache dtypes, `TurboQuantAttentionBackend`
(vllm/v1/attention/backends/turboquant_attn.py), the fused store kernels
(vllm/v1/attention/ops/triton_turboquant_store.py) and the dequant kernel
`_tq_full_dequant_kv` (vllm/v1/attention/ops/triton_turboquant_decode.py). This module
reproduces their arithmetic in torch so that the offline replay protocol can score the
codec; `check_turboquant_port.py` runs the vLLM kernels themselves on random rows and
compares the cache bytes and the dequantized rows with this port.

What the port reproduces, per vLLM preset (vllm/model_executor/layers/quantization/
turboquant/config.py, TQ_PRESETS):

  keys, MSE presets (`turboquant_4bit_nc`, `turboquant_k3v4_nc`, `turboquant_3bit_nc`):
      norm = ||k||_2 in f32, unit row k / (norm + 1e-8), rotated by the normalized Sylvester
      Hadamard matrix, each coordinate bucketized against the midpoints of the Lloyd-Max
      centroids for N(0, 1/d), indices packed two per byte at four bits and eight per three
      bytes (little-endian 24-bit groups) at three, norm stored as fp16. Decode gathers the centroids, renormalizes the
      centroid vector to unit norm ("nc", norm correction), multiplies by the fp16 norm
      and rotates back.
  keys, FP8 presets (`turboquant_k8v4`): an E4M3 cast with saturation to +-448 (Triton's
      satfinite conversion), no rotation.
  values, every preset: per-row asymmetric uniform quantization at b bits, scale =
      (max - min)/(2^b - 1) (floored at 1e-8), codes trunc((v - min)/scale + 0.5) clamped to
      [0, 2^b - 1] in f32, packed like the keys, scale and min stored as fp16; decode
      code * scale + min in f32 from the stored fp16 pair.

The cache bytes per token and KV head are vLLM's slot size: 66 + 68 = 134 for
`turboquant_4bit_nc`, 128 + 68 = 196 for `turboquant_k8v4`, 50 + 68 = 118 for
`turboquant_k3v4_nc` and 50 + 52 = 102 for `turboquant_3bit_nc`. vLLM additionally keeps the
first and last two decoder layers in bf16 for every TurboQuant preset ("boundary
protection", vllm/engine/arg_utils.py); `boundary_layers` returns that set.

The Lloyd-Max solver and the Hadamard construction below are ported from vLLM 0.20.0
(Apache-2.0, Copyright contributors to the vLLM project); see NOTICE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

FP8_E4M3_MAX = 448.0


@dataclass(frozen=True)
class Preset:
    name: str
    key_bits: int          # 8 = FP8 keys; 3-4 = Lloyd-Max MSE keys
    value_bits: int
    norm_correction: bool

    @property
    def key_fp8(self) -> bool:
        return self.key_bits == 8

    def key_bytes(self, d: int) -> int:
        return d if self.key_fp8 else math.ceil(d * self.key_bits / 8) + 2

    def value_bytes(self, d: int) -> int:
        return math.ceil(d * self.value_bits / 8) + 4

    def slot_bytes(self, d: int) -> int:
        s = self.key_bytes(d) + self.value_bytes(d)
        return s + (s % 2)


PRESETS = {
    "turboquant_k8v4": Preset("turboquant_k8v4", 8, 4, False),
    "turboquant_4bit_nc": Preset("turboquant_4bit_nc", 4, 4, True),
    "turboquant_k3v4_nc": Preset("turboquant_k3v4_nc", 3, 4, True),
    "turboquant_3bit_nc": Preset("turboquant_3bit_nc", 3, 3, True),
}


def boundary_layers(num_layers: int, n: int = 2) -> list[int]:
    """The layers vLLM 0.20 keeps in the model dtype for every TurboQuant preset
    (TurboQuantConfig.get_boundary_skip_layers)."""
    if n <= 0 or num_layers <= 0:
        return []
    n = min(n, num_layers // 2)
    return sorted(set(range(n)) | set(range(num_layers - n, num_layers)))


# ------------------------------------------------------------------ ported from vLLM 0.20.0

def _gaussian_pdf(x: float, sigma2: float) -> float:
    return (1.0 / math.sqrt(2 * math.pi * sigma2)) * math.exp(-x * x / (2 * sigma2))


def _trapz(f, a: float, b: float, n: int = 200) -> float:
    h = (b - a) / n
    result = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        result += f(a + i * h)
    return result * h


@lru_cache(maxsize=8)
def lloyd_max_centroids(d: int, bits: int, max_iter: int = 200, tol: float = 1e-10) -> tuple[float, ...]:
    """vLLM's `solve_lloyd_max` (turboquant/centroids.py): the Lloyd-Max quantizer for
    N(0, 1/d) by trapezoidal integration, returned as sorted f64 centroids."""
    n_levels = 2**bits
    sigma2 = 1.0 / d
    sigma = math.sqrt(sigma2)

    def pdf(x):
        return _gaussian_pdf(x, sigma2)

    lo, hi = -3.5 * sigma, 3.5 * sigma
    centroids = [lo + (hi - lo) * (i + 0.5) / n_levels for i in range(n_levels)]
    for _ in range(max_iter):
        boundaries = [(centroids[i] + centroids[i + 1]) / 2.0 for i in range(n_levels - 1)]
        edges = [lo * 3] + boundaries + [hi * 3]
        new_centroids = []
        for i in range(n_levels):
            a, b = edges[i], edges[i + 1]
            num = _trapz(lambda x: x * pdf(x), a, b)
            den = _trapz(pdf, a, b)
            new_centroids.append(num / den if den > 1e-15 else centroids[i])
        if max(abs(new_centroids[i] - centroids[i]) for i in range(n_levels)) < tol:
            break
        centroids = new_centroids
    return tuple(centroids)


def hadamard_matrix(d: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """vLLM's `_build_hadamard_cached`: the normalized Sylvester Hadamard matrix in f32
    (symmetric, so the rotation and its inverse are the same matrix)."""
    h = torch.tensor([[1.0]])
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(d)).to(torch.device(device))


# ------------------------------------------------------------------ codec

@dataclass
class Codes:
    """One preset's stored fields for N rows (the bytes `pack` lays out)."""
    key_idx: torch.Tensor | None      # [N, d] int32, MSE presets
    key_norm16: torch.Tensor | None   # [N] float16, MSE presets
    key_fp8: torch.Tensor | None      # [N, d] float8_e4m3fn, FP8 presets
    value_idx: torch.Tensor           # [N, d] int32
    value_scale16: torch.Tensor       # [N] float16
    value_zero16: torch.Tensor        # [N] float16


def tables(preset: Preset, d: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(Hadamard, f32 centroids, f32 midpoints) as the backend derives them on device
    (`_ensure_on_device`)."""
    bits = preset.value_bits if preset.key_fp8 else preset.key_bits
    centroids = torch.tensor(lloyd_max_centroids(d, bits), dtype=torch.float32).to(device)
    c_sorted, _ = centroids.sort()
    return hadamard_matrix(d, device), centroids, (c_sorted[:-1] + c_sorted[1:]) / 2


def encode(key: torch.Tensor, value: torch.Tensor, preset: Preset) -> Codes:
    """key, value: [N, d] in the model dtype on any device."""
    n, d = key.shape
    hadamard, _, midpoints = tables(preset, d, key.device)
    if preset.key_fp8:
        k8 = key.float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        key_idx = key_norm16 = None
    else:
        k = key.float()
        norms = k.norm(dim=1, keepdim=True)
        y = (k / (norms + 1e-8)) @ hadamard
        # the kernel's binary search counts the midpoints m with y >= m
        key_idx = torch.searchsorted(midpoints.contiguous(), y.contiguous(), right=True).to(torch.int32)
        key_norm16 = norms[:, 0].to(torch.float16)
        k8 = None
    v = value.float()
    levels = 2**preset.value_bits - 1
    vmin, vmax = v.amin(dim=1, keepdim=True), v.amax(dim=1, keepdim=True)
    scale = (vmax - vmin) / float(levels)
    scale = torch.where(scale > 1e-8, scale, torch.full_like(scale, 1e-8))
    value_idx = ((v - vmin) / scale + 0.5).to(torch.int32).clamp(0, levels)
    return Codes(key_idx, key_norm16, k8, value_idx, scale[:, 0].to(torch.float16), vmin[:, 0].to(torch.float16))


def decode_rotated_keys(codes: Codes, preset: Preset, d: int) -> torch.Tensor:
    """Keys as `_tq_full_dequant_kv` reconstructs them before its fp16 store: in the
    rotated domain for MSE presets, f32."""
    if preset.key_fp8:
        return codes.key_fp8.float()
    _, centroids, _ = tables(preset, d, codes.key_idx.device)
    c = centroids[codes.key_idx.long()]
    if preset.norm_correction:
        c = c * (1.0 / torch.sqrt((c * c).sum(dim=1, keepdim=True) + 1e-16))
    return codes.key_norm16.float()[:, None] * c


def decode(codes: Codes, preset: Preset, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(keys, values) in the model's own basis, f32: the rows attention reads."""
    keys = decode_rotated_keys(codes, preset, d)
    if not preset.key_fp8:
        keys = keys @ hadamard_matrix(d, keys.device)
    values = codes.value_idx.float() * codes.value_scale16.float()[:, None] + codes.value_zero16.float()[:, None]
    return keys, values


def pack(codes: Codes, preset: Preset, d: int) -> torch.Tensor:
    """The cache slot bytes [N, slot] in vLLM's layout: [key | value data | scale | zero],
    trailing alignment byte zero."""
    n = codes.value_idx.shape[0]
    out = torch.zeros(n, preset.slot_bytes(d), dtype=torch.uint8, device=codes.value_idx.device)

    def packed(idx: torch.Tensor, bits: int) -> torch.Tensor:
        """Codes as the store kernel lays them out: two per byte at four bits, eight per
        little-endian 24-bit group at three."""
        if bits == 4:
            pairs = (idx & 0xF).reshape(n, d // 2, 2)
            return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).to(torch.uint8)
        if bits == 3:
            groups = (idx & 0x7).reshape(n, d // 8, 8).to(torch.int64)
            word = sum(groups[:, :, j] << (3 * j) for j in range(8))
            return torch.stack((word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF), dim=2).reshape(n, -1).to(torch.uint8)
        raise NotImplementedError(f"no {bits}-bit packing in vLLM 0.20.0")

    def fp16_bytes(x: torch.Tensor) -> torch.Tensor:
        u = x.view(torch.int16).to(torch.int32) & 0xFFFF
        return torch.stack(((u & 0xFF), (u >> 8) & 0xFF), dim=1).to(torch.uint8)

    if preset.key_fp8:
        out[:, :d] = codes.key_fp8.view(torch.uint8)
    else:
        mse = math.ceil(d * preset.key_bits / 8)
        out[:, :mse] = packed(codes.key_idx, preset.key_bits)
        out[:, mse : mse + 2] = fp16_bytes(codes.key_norm16)
    base = preset.key_bytes(d)
    data = math.ceil(d * preset.value_bits / 8)
    out[:, base : base + data] = packed(codes.value_idx, preset.value_bits)
    out[:, base + data : base + data + 2] = fp16_bytes(codes.value_scale16)
    out[:, base + data + 2 : base + data + 4] = fp16_bytes(codes.value_zero16)
    return out


def roundtrip(key: torch.Tensor, value: torch.Tensor, preset: Preset) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode then decode [N, d] rows; f32 keys and values."""
    return decode(encode(key, value, preset), preset, key.shape[1])
