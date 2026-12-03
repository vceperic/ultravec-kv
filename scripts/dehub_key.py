"""De-hub keys: the vector-search codec's de-hub head applied to post-RoPE key rows.

A few directions carry most of a key row's energy; the de-hub head responds to the key-row
result of Sec. 6.2. It stores the row's coordinates along those directions
as 8-bit codes and leaves the residual, including their quantization error, to the trellis:

  per (layer, KV head), from calibration rows only:
      U        unit key rows of a calibration window (k / ||k||)
      B        the top-r eigenvectors of U^T U / n (uncentered second moment, descending)
      lo, hi   per-coefficient minimum and maximum of U B, rounded to fp16
  per row k of the cache:
      n = fp16(||k||);  u = k / ||k||
      c = clip(u B, lo, hi), quantized uniformly to 2^h - 1 steps of (hi - lo)   (r codes of h bits)
      rho = u - c_hat B^T                       the residual, trellis-coded at b bits
      k_hat = n * (c_hat B^T + trellis(rho))

This follows the de-hub head of the companion vector-search work, with the residual coded
in the full 128-dimensional space; the residual's trellis is this artifact's rank-zero key
record through the Rust CLI.

Bytes per row and head: 2 (norm) + r h / 8 (head codes) + the residual key record
(ceil(128 b / 8) emission bytes, ceil(M / 8) start-state bytes, two fp16 gains); per
(layer, head) once: r x 128 fp16 basis values and 2r fp16 ranges (the ranges are rounded to
fp16; the replay applies the basis in f32).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

HEAD_BITS = 8
# The calibration text: AG-News training rows 0-999 (fancyzhx/ag_news at revision
# eb185aade064a813bc0b7f42de02595523103ca4), one JSON object per line, texts joined with
# a blank line and tokenized; the first window-length tokens are the calibration window.
CALIBRATION_SOURCE = "fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4 train rows 0-999"
CALIBRATION_SHA256 = "0f5695d8b7cbefe8eac6220284763ae33121e0fa5a7c8436a264a0bc357e69a0"


def calibration_text(path: Path) -> str:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != CALIBRATION_SHA256:
        raise ValueError(f"{path}: sha256 {digest} is not the pinned calibration text {CALIBRATION_SHA256}")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    if [r["row_idx"] for r in rows] != list(range(len(rows))):
        raise ValueError("calibration rows are not rows 0..n-1 in order")
    return "\n\n".join(r["text"] for r in rows)


@dataclass
class Head:
    """Per (layer, KV head): eigenvectors [L, H, d, d] (columns descending) and the fp16
    coefficient ranges [L, H, d] of the calibration rows along each of them."""
    basis: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor


def fit(keys: torch.Tensor) -> Head:
    """keys: calibration post-RoPE rows [L, T, H, d] (any float dtype)."""
    k = keys.double()
    unit = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cov = torch.einsum("lthi,lthj->lhij", unit, unit) / unit.shape[1]
    _, vectors = torch.linalg.eigh(cov)                    # ascending
    basis = vectors.flip(-1).float()                       # descending, [L, H, d, d]
    coeff = torch.einsum("lthi,lhij->lthj", unit.float(), basis)
    lo = coeff.amin(dim=1).to(torch.float16).float()       # [L, H, d]
    hi = coeff.amax(dim=1).to(torch.float16).float()
    return Head(basis, lo, hi)


def split(keys: torch.Tensor, head: Head, r: int, head_bits: int = HEAD_BITS):
    """keys: [L, T, H, d]. Returns (fp16 norms [L, T, H, 1] as f32, the quantized head part of
    the unit rows [L, T, H, d], the residual of the unit rows [L, T, H, d]), all f32."""
    k = keys.float()
    norm = k.norm(dim=-1, keepdim=True)
    unit = k / norm.clamp_min(1e-12)
    basis = head.basis[..., :r]                            # [L, H, d, r]
    lo, hi = head.lo[..., :r], head.hi[..., :r]            # [L, H, r]
    levels = float((1 << head_bits) - 1)
    step = (hi - lo) / levels
    step = torch.where(step > 0, step, torch.ones_like(step))
    coeff = torch.einsum("lthi,lhir->lthr", unit, basis)
    lo_b, hi_b, step_b = lo[:, None], hi[:, None], step[:, None]
    coded = torch.round((torch.minimum(torch.maximum(coeff, lo_b), hi_b) - lo_b) / step_b) * step_b + lo_b
    head_part = torch.einsum("lthr,lhir->lthi", coded, basis)
    return norm.to(torch.float16).float(), head_part, unit - head_part


def key_bytes(r: int, bits: int, memory: int, d: int = 128, head_bits: int = HEAD_BITS) -> int:
    return 2 + r * head_bits // 8 + (-(-d * bits // 8) + -(-memory // 8) + 4)


def basis_bytes(r: int, d: int = 128) -> int:
    """Per (layer, KV head), stored once: r x d fp16 basis values and 2r fp16 ranges."""
    return 2 * r * d + 4 * r
