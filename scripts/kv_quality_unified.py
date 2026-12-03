#!/usr/bin/env python3
"""Offline cache-replay quality of KV codecs on the frozen protocol, arm by arm.

The offline replay teacher-forces a chunk of the pinned
wikitext-2 test split through the model in bf16, quantizes and dequantizes every post-RoPE
K and V row of the resulting cache, replays the same chunk against the quantized cache and
compares the loss. This driver runs several codecs through that protocol so
they can be read in one table at their own byte costs:

  bf16          the cache as produced (control)
  fp8           E4M3 cast of K and V at scale 1.0 (vLLM's fp8_e4m3 cache uncalibrated)
  fp8s          E4M3 with one per-layer absmax scale for K and one for V, taken from the
                scored window (the form of vLLM's k_scale / v_scale; no calibration data)
  r0m{M}        the paper's rank-zero trellis arm: trellis K at 3 bits and V at 2 bits
  <K>+<V>       independent key and value codecs:
    K:  k8      per-row absmax int8 (the key row of the un-rotated K8V4 control, format v3)
        k8h     H128 on the row, then per-row absmax int8 (the H128 int8 key row the value-row records share; the paper
                applies H128 to queries and keys because a key's outlier channel
                otherwise sets the whole row's scale)
    V:  v4      per-row absmax int4 (format v3)
        v4h     H128 then per-row int4 (V4H's value row)
        v4g16   int4 with eight 16-wide fp16 scales (the paper's G16 control)
        v4hg16  H128 then the same group-16 int4 (the rotated group-16 control)
        v4hs8   the S8 value row (format v8): H128, then the larger coordinate of
                each of the eight strongest adjacent pairs stored as E4M3 and removed
                from the int4 scale fit (src/k8v4h128s8.rs); 82 bytes
        tv{b}m{M}  the trellis value row at b bits and memory M through this artifact's
                record (fp16 direction gain)
        tv{b}m{M}r{n}  the same, then a sparse residual rescue: the n coordinates with
                the largest |x - x_hat| in the row get an E4M3 correction added back
                (one index byte + one E4M3 byte each -- sixteen bytes at n=8, the
                paper's rescue budget)
  So k8+v4 is the un-rotated K8V4 control, k8h+v4h is V4H, k8h+v4g16 is G16, k8h+v4hs8 is S8, k8h+tv4m6 is T4 and k8h+tv4m6r8 is T4R.

  Published baselines (their own keys and values; scripts/kivi_port.py, turboquant_port.py):
  kivi{b}       KIVI at b = 2 or 4 bits in its paper configuration (G = 32, R = 128):
                per-channel key groups of 32 tokens, per-token value groups of 32
                channels, and the KIVI cache state -- position i reads token j's key
                quantized only once j's 128-token block has completed before i, and its
                value quantized only once j is more than 128 tokens back
  tiered-bf16   the reference for those arms: unquantized rows through the same
                position-dependent attention path. KIVI arms are scored against it
                (their `reference`); it is itself scored against the flash bf16 pass,
                which measures what the masked attention kernel alone does
  tqk8v4, tq4nc vLLM 0.20's TurboQuant presets turboquant_k8v4 (FP8 keys, 4-bit values)
                and turboquant_4bit_nc (4-bit Lloyd-Max keys after a Hadamard rotation,
                norm correction, 4-bit values), on every layer
  tqk3v4nc, tq3nc  vLLM 0.20's other two presets, turboquant_k3v4_nc (3-bit Lloyd-Max keys,
                4-bit values) and turboquant_3bit_nc (3-bit keys and values), on every layer
  tqk8v4b2, tq4ncb2, tqk3v4ncb2, tq3ncb2  the same presets as vLLM serves them by default:
                the first and last two layers stay in bf16 (its boundary protection)

  Hybrid key rows with trellis values (`<K>+tv{b}m{M}`):
    kivik{b}    KIVI's per-channel b-bit keys with its 128-token bf16 key window; the
                trellis values have no window (position-dependent, like the KIVI arms)
    dhk{b}r{r}  de-hub keys (scripts/dehub_key.py): the top-r directions of the unit key
                row at 8 bits, the residual trellis-coded at b bits, an fp16 row norm.
                The basis is fit on one calibration window of AG-News text per model
                (ULTRAVEC_CALIB_TEXT), never on a scored token

Per chunk the report carries the bf16 loss, the arm's loss, next-token top-1 agreement
with the arm's reference (teacher-forced; the bf16 pass, or for the position-dependent
KIVI and kivik arms the unquantized rows through the same tiered path), and the 99th
percentile of the target-logprob drift against that reference. Rows go through the Rust CLI (`encode-bf16-r0` / `decode-f32-r0`), which wraps
the pinned `ultravec` crate (Cargo.toml), so the trellis arms are that codec exactly.

Usage
  ULTRAVEC_KV_BIN=target/release/ultravec-kv python3 scripts/kv_quality_unified.py \\
      --model mistralai/Mistral-7B-v0.1 --tokens 2048 --chunks 4 --output out.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np
import torch
from datasets import Dataset, config as datasets_config, load_dataset
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

import dehub_key
import kivi_port
import turboquant_port
from quality_protocol import DATASET_REVISION, quality_models

ROOT = Path(__file__).resolve().parents[1]
KV_BIN = Path(os.environ.get("ULTRAVEC_KV_BIN", ROOT / "target/release/ultravec-kv"))

MODELS = {m.id: m.revision for m in quality_models().values()}  # configs/models.toml
DEFAULT_ARMS = "bf16,k8+v4,k8h+v4h,k8h+v4g16,k8h+v4hs8,fp8,fp8s,k8h+tv3m8,k8h+tv4m6,k8h+tv4m6r8,k8h+tv4m8,k8h+tv4m10,r0m6"
KIVI_ARMS = {"kivi2": 2, "kivi4": 4}
TIERED_CONTROL = "tiered-bf16"
DEHUB_KEY = re.compile(r"dhk(\d+)r(\d+)$")
KIVI_KEY = re.compile(r"kivik(\d+)$")


def tiered_geometry(arm: str) -> tuple[int, int] | None:
    """(key window, value window) of an arm whose cache depends on the reading position;
    None for the others. A value window of -1 quantizes every value, the current one too."""
    if arm in KIVI_ARMS or arm == TIERED_CONTROL:
        return kivi_port.RESIDUAL, kivi_port.RESIDUAL
    if "+" in arm and KIVI_KEY.match(arm.split("+")[0]):
        return kivi_port.RESIDUAL, -1
    return None


def needs_calibration(arms: list[str]) -> bool:
    return any("+" in arm and DEHUB_KEY.match(arm.split("+")[0]) for arm in arms)
TQ_ARMS = {  # arm: (vLLM preset, keep vLLM's bf16 boundary layers)
    "tqk8v4": ("turboquant_k8v4", False), "tq4nc": ("turboquant_4bit_nc", False),
    "tqk8v4b2": ("turboquant_k8v4", True), "tq4ncb2": ("turboquant_4bit_nc", True),
    "tqk3v4nc": ("turboquant_k3v4_nc", False), "tq3nc": ("turboquant_3bit_nc", False),
    "tqk3v4ncb2": ("turboquant_k3v4_nc", True), "tq3ncb2": ("turboquant_3bit_nc", True),
}


@dataclass(frozen=True)
class KVShape:
    """How one window's [n, 2d] replay rows are laid out: layer-major, then token, then
    KV head."""
    layers: int
    tokens: int
    heads: int
    d: int


class ReplayCache(DynamicCache):
    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]):
        super().__init__()
        self.keys = keys
        self.values = values

    def update(self, key, value, layer_idx, cache_kwargs=None):
        return super().update(self.keys[layer_idx], self.values[layer_idx], layer_idx, cache_kwargs)


# ---------------------------------------------------------------- position-dependent cache

TIERED = "ultravec_tiered"
_ACTIVE_TIERS: dict | None = None


def _tiered_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Transformers attention interface for a TieredReplayCache: `key`/`value` hold one
    copy of the window per (key, value) precision combination and the KIVI rule picks,
    per query, which copy each earlier token is read from (kivi_port.tiered_attention).
    The window lies inside every model's attention span, so no sliding mask applies."""
    t = _ACTIVE_TIERS
    out = kivi_port.tiered_attention(query, key, value, t["tokens"], t["combos"], t["key_window"],
                                     t["value_window"], scaling)
    return out, None


AttentionInterface.register(TIERED, _tiered_attention_forward)


class TieredReplayCache(DynamicCache):
    """Per layer, the window's quantized and original K/V ([1, heads, T, d]) concatenated
    along the sequence axis in `combos` order. The copies are built per layer as the
    forward reaches it and not retained (a replay pass reads its cache and discards it)."""

    def __init__(self, quant: list[tuple[torch.Tensor, torch.Tensor]], original: list[tuple[torch.Tensor, torch.Tensor]],
                 combos: list[tuple[bool, bool]]):
        super().__init__()
        self.quant, self.original, self.combos = quant, original, combos

    def update(self, key, value, layer_idx, cache_kwargs=None):
        (kq, vq), (k, v) = self.quant[layer_idx], self.original[layer_idx]
        keys = torch.cat([kq if a else k for a, _ in self.combos], dim=2)
        values = torch.cat([vq if b else v for _, b in self.combos], dim=2)
        return keys, values


@contextmanager
def tiered_attention(model, tokens: int, tiers: kivi_port.TieredRows, combos):
    global _ACTIVE_TIERS
    previous = model.config._attn_implementation
    _ACTIVE_TIERS = {"tokens": tokens, "combos": combos, "key_window": tiers.key_window,
                     "value_window": tiers.value_window}
    model.config._attn_implementation = TIERED
    try:
        yield
    finally:
        model.config._attn_implementation = previous
        _ACTIVE_TIERS = None


# ---------------------------------------------------------------- row codecs (f32 in, f32 out)

def fp16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def rtn_rows(x: torch.Tensor, limit: int, group: int | None = None) -> torch.Tensor:
    """Per-row (or per-group) symmetric absmax RTN with an fp16 scale, ties to even,
    clipped to [-limit, limit] -- the K8V4 row quantizer (src/k8v4.rs) and its G16 form."""
    n, d = x.shape
    g = d if group is None else group
    xg = x.reshape(n, d // g, g)
    scale = fp16_round(xg.abs().amax(dim=2, keepdim=True) / limit)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.where(scale > 0, torch.round(xg / safe), torch.zeros_like(xg)).clamp(-limit, limit)
    return (q * scale).reshape(n, d)


def hadamard_128(x: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester H128 on the last axis (symmetric, involutory)."""
    y = x.clone()
    d = y.shape[-1]
    stride = 1
    while stride < d:
        y = y.reshape(-1, d // (2 * stride), 2, stride)
        a, b = y[:, :, 0, :].clone(), y[:, :, 1, :].clone()
        y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
        y = y.reshape(-1, d)
        stride *= 2
    return y / (d ** 0.5)


def v4h_sparse8_rows(v: torch.Tensor) -> torch.Tensor:
    """The v8 value row (src/k8v4h128s8.rs): H128, protect the larger coordinate of each of
    the eight strongest adjacent pairs as E4M3FN, fit the int4 absmax scale over the other
    120 coordinates, inverse H128."""
    y = hadamard_128(v)
    n, d = y.shape
    pairs = y.reshape(n, d // 2, 2)
    within = pairs.abs().argmax(dim=2)                                   # [n, 64]
    dims = torch.arange(d // 2, device=y.device)[None, :] * 2 + within   # candidate per pair
    mags = y.gather(1, dims).abs()
    top = mags.topk(8, dim=1).indices                                    # strongest 8 pairs
    protected = dims.gather(1, top)                                      # [n, 8] dimensions
    mask = torch.zeros_like(y, dtype=torch.bool).scatter_(1, protected, True)
    dense = y.masked_fill(mask, 0.0)
    deq = rtn_rows(dense, 7)
    deq = torch.where(mask, fp8_rows(y), deq)
    return hadamard_128(deq)


def fp8_rows(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn).to(torch.float32)


def fp8_scaled_rows(x: torch.Tensor, layers: int) -> torch.Tensor:
    """E4M3 with one absmax scale per layer (rows are layer-major), taken from the rows
    themselves: the form of the k_scale / v_scale vLLM reads from a checkpoint, without
    calibration data."""
    per_layer = x.reshape(layers, -1, x.shape[1])
    scale = (per_layer.abs().amax(dim=(1, 2), keepdim=True) / 448.0).clamp_min(1e-12)
    return ((per_layer / scale).to(torch.float8_e4m3fn).to(torch.float32) * scale).reshape_as(x)


def layout_json(d: int, k_bits: int, v_bits: int, mem: int) -> str:
    return json.dumps({
        "format_version": 1, "arithmetic_order": "deterministic_v1", "key_domain": "post_rope",
        "k": {"head_dim": d, "protected_rank": 0, "head_bits": 4,
              "residual": {"dimensions": d, "bits": k_bits, "memory": mem, "beam_width": 0},
              "row_gain": "fp16", "residual_gain": "fp16"},
        "v": {"head_dim": d, "trellis": {"dimensions": d, "bits": v_bits, "memory": mem, "beam_width": 0},
              "direction_gain": "fp16"},
        "layers": 1, "kv_heads": 1, "page_tokens": 16, "page_alignment": 128,
    })


def trellis_rows(kv_bf16: torch.Tensor, d: int, k_bits: int, v_bits: int, mem: int,
                 seed: int, work: Path) -> torch.Tensor:
    """Round every [K | V] row through this artifact's rank-zero record via the Rust CLI.
    Returns f32 rows [n, 2d]. Rows are independent: with ULTRAVEC_TRELLIS_JOBS = J > 1 the
    rows are cut into J contiguous chunks encoded and decoded by J concurrent CLI processes
    (one thread each), which gives the same bytes and rows as one process (the decoder is
    single-threaded, the encoder's rows are concatenated in order either way)."""
    cfg = work / f"layout-k{k_bits}v{v_bits}m{mem}.json"
    cfg.write_text(layout_json(d, k_bits, v_bits, mem))
    jobs = max(1, int(os.environ.get("ULTRAVEC_TRELLIS_JOBS", "1")))
    raw = kv_bf16.view(torch.int16).cpu().numpy().astype("<i2")
    n = raw.shape[0]
    jobs = min(jobs, max(1, n // 4096))
    bounds = [n * j // jobs for j in range(jobs + 1)]
    procs = []
    env = dict(os.environ, RAYON_NUM_THREADS="1") if jobs > 1 else None
    for j in range(jobs):
        inp, enc, dec = work / f"rows{j}.bin", work / f"enc{j}.bin", work / f"dec{j}.bin"
        inp.write_bytes(raw[bounds[j]:bounds[j + 1]].tobytes())
        script = (f'"{KV_BIN}" encode-bf16-r0 "{cfg}" {seed} {seed} "{inp}" "{enc}" && '
                  f'"{KV_BIN}" decode-f32-r0 "{cfg}" {seed} {seed} "{enc}" "{dec}"')
        procs.append(subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, env=env))
    for proc in procs:
        _, err = proc.communicate()
        if proc.returncode:
            raise RuntimeError(f"trellis encode/decode failed:\n{err[-2000:]}")
    rows = np.concatenate([np.fromfile(work / f"dec{j}.bin", dtype="<f4").reshape(-1, 2 * d) for j in range(jobs)])
    return torch.from_numpy(rows.copy())


def parse_tv(varm: str) -> tuple[int, int, int]:
    """'tv4m6' -> (4, 6, 0); 'tv4m6r8' -> (4, 6, 8)."""
    body = varm[len("tv"):]
    b, rest = body.split("m")
    m, _, r = rest.partition("r")
    return int(b), int(m), int(r) if r else 0


def residual_rescue(x: torch.Tensor, xh: torch.Tensor, n: int) -> torch.Tensor:
    """Add an E4M3-rounded correction on the n coordinates per row where |x - xh| is
    largest. The priced record stores (index, E4M3 residual) pairs that a decoder adds after
    the trellis decode; this release evaluates the rescue in the replay only."""
    if n == 0:
        return xh
    resid = x - xh
    idx = resid.abs().topk(n, dim=1).indices
    corr = torch.zeros_like(xh)
    corr.scatter_(1, idx, fp8_rows(resid.gather(1, idx)))
    return xh + corr


def row_bytes(arm: str, d: int) -> tuple[int, int]:
    """(K bytes, V bytes) per token row, logical: payload + fp16 scale(s) / gain / start."""
    if arm == "bf16":
        return 2 * d, 2 * d
    if arm in ("fp8", "fp8s"):
        return d, d
    if arm.startswith("r0m"):
        m = int(arm[3:])
        return -(-d * 3 // 8) + -(-m // 8) + 4, -(-d * 2 // 8) + -(-m // 8) + 2
    if arm in KIVI_ARMS:
        return kivi_port.row_bytes(KIVI_ARMS[arm], d)
    if arm == TIERED_CONTROL:
        return 2 * d, 2 * d
    if arm in TQ_ARMS:
        preset = turboquant_port.PRESETS[TQ_ARMS[arm][0]]
        return preset.key_bytes(d), preset.slot_bytes(d) - preset.key_bytes(d)
    karm, varm = arm.split("+")
    if KIVI_KEY.match(karm):
        kb = kivi_port.row_bytes(int(KIVI_KEY.match(karm).group(1)), d)[0]
    elif DEHUB_KEY.match(karm):
        bits, r = (int(x) for x in DEHUB_KEY.match(karm).groups())
        kb = dehub_key.key_bytes(r, bits, parse_tv(varm)[1], d)
    else:
        kb = {"k8": d + 2, "k8h": d + 2}[karm]
    if varm in ("v4", "v4h"):
        vb = d // 2 + 2
    elif varm in ("v4g16", "v4hg16"):
        vb = d // 2 + 2 * (d // 16)
    elif varm == "v4hs8":
        vb = d // 2 + 2 + 16
    elif varm.startswith("tv"):
        b, m, r = parse_tv(varm)
        vb = -(-d * b // 8) + -(-m // 8) + 2 + 2 * r
    else:
        raise ValueError(arm)
    return kb, vb


def turboquant_rows(kv: torch.Tensor, shape: KVShape, preset_name: str, boundary: bool,
                    chunk: int = 1 << 20) -> torch.Tensor:
    """Round every [K | V] row through the vLLM 0.20 TurboQuant port, on the GPU when there
    is one (where vLLM runs it), in fixed-size row chunks; vLLM's bf16 boundary layers are
    left as they are when `boundary`."""
    preset = turboquant_port.PRESETS[preset_name]
    d = shape.d
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = torch.empty(kv.shape, dtype=torch.float32)
    for a in range(0, kv.shape[0], chunk):
        rows = kv[a:a + chunk].to(device)
        keys, values = turboquant_port.roundtrip(rows[:, :d], rows[:, d:], preset)
        out[a:a + chunk] = torch.cat((keys, values), dim=1).cpu()
    if boundary:
        per_layer = out.view(shape.layers, -1, 2 * d)
        original = kv.view(shape.layers, -1, 2 * d)
        for layer in turboquant_port.boundary_layers(shape.layers):
            per_layer[layer] = original[layer].float()
    return out


def apply_arm(arm: str, kv: torch.Tensor, shape: KVShape, seed: int, work: Path,
              memo: dict | None = None, head: dehub_key.Head | None = None
              ) -> torch.Tensor | kivi_port.TieredRows:
    """kv: bf16 [n, 2d] rows on CPU, laid out as `shape`. Returns f32 [n, 2d], or for an arm
    whose cache depends on the reading position (KIVI and its control) a TieredRows.
    `memo` caches the trellis output per (k_bits, v_bits, mem) within a window so a rescue
    arm reuses the encode of its base arm; the value-only arms keep only the value half."""
    memo = {} if memo is None else memo
    d, layers = shape.d, shape.layers

    def trellis(k_bits: int, v_bits: int, mem: int) -> torch.Tensor:
        key = ("kv", k_bits, v_bits, mem)
        if key not in memo:
            memo[key] = trellis_rows(kv, d, k_bits, v_bits, mem, seed, work)
        return memo[key]

    def trellis_values(v_bits: int, mem: int) -> torch.Tensor:
        key = ("v", v_bits, mem)
        if key not in memo:
            memo[key] = trellis_rows(kv, d, 3, v_bits, mem, seed, work)[:, d:].contiguous()
        return memo[key]

    x = kv.to(torch.float32)
    k, v = x[:, :d], x[:, d:]
    if arm == "bf16":
        return x
    if arm == "fp8":
        return fp8_rows(x)
    if arm == "fp8s":
        return torch.cat((fp8_scaled_rows(k, layers), fp8_scaled_rows(v, layers)), dim=1)
    if arm.startswith("r0m"):
        return trellis(3, 2, int(arm[3:]))
    if arm in TQ_ARMS:
        return turboquant_rows(kv, shape, *TQ_ARMS[arm])
    if arm == TIERED_CONTROL:
        return kivi_port.TieredRows(x, kivi_port.RESIDUAL, kivi_port.RESIDUAL)
    if arm in KIVI_ARMS:
        bits = KIVI_ARMS[arm]
        grid = (shape.layers, shape.tokens, shape.heads, d)
        kq = kivi_port.quantize_keys(kv[:, :d].reshape(grid), bits).reshape(-1, d)
        vq = kivi_port.quantize_values(kv[:, d:].reshape(grid), bits).reshape(-1, d)
        return kivi_port.TieredRows(torch.cat((kq, vq), dim=1), kivi_port.RESIDUAL, kivi_port.RESIDUAL)
    karm, varm = arm.split("+")
    grid = (shape.layers, shape.tokens, shape.heads, d)
    if KIVI_KEY.match(karm):
        b, m, r = parse_tv(varm)
        kq = kivi_port.quantize_keys(kv[:, :d].reshape(grid), int(KIVI_KEY.match(karm).group(1))).reshape(-1, d)
        vq = residual_rescue(v, trellis_values(b, m), r)
        return kivi_port.TieredRows(torch.cat((kq, vq), dim=1), *tiered_geometry(arm))
    if DEHUB_KEY.match(karm):
        if head is None:
            raise ValueError(f"{arm} needs the calibration head (ULTRAVEC_CALIB_TEXT)")
        kbits, rank = (int(x) for x in DEHUB_KEY.match(karm).groups())
        b, m, r = parse_tv(varm)
        key = ("dhk", kbits, rank, b, m)
        if key not in memo:
            norm, head_part, resid = dehub_key.split(kv[:, :d].reshape(grid), head, rank)
            # one record encode codes the key residual (key half) and the values (value half)
            rows = torch.cat((resid.reshape(-1, d).to(torch.bfloat16), kv[:, d:]), dim=1).contiguous()
            coded = trellis_rows(rows, d, kbits, b, m, seed, work)
            khat = (norm * (head_part + coded[:, :d].reshape(grid))).reshape(-1, d)
            memo[key] = torch.cat((khat, coded[:, d:]), dim=1)
            del norm, head_part, resid, rows, coded
        out = memo[key]
        return torch.cat((out[:, :d], residual_rescue(v, out[:, d:], r)), dim=1)
    if karm == "k8":
        kh = rtn_rows(k, 127)
    elif karm == "k8h":
        kh = hadamard_128(rtn_rows(hadamard_128(k), 127))
    else:
        raise ValueError(arm)
    if varm == "v4":
        vh = rtn_rows(v, 7)
    elif varm == "v4h":
        vh = hadamard_128(rtn_rows(hadamard_128(v), 7))
    elif varm == "v4g16":
        vh = rtn_rows(v, 7, group=16)
    elif varm == "v4hg16":
        vh = hadamard_128(rtn_rows(hadamard_128(v), 7, group=16))
    elif varm == "v4hs8":
        vh = v4h_sparse8_rows(v)
    elif varm.startswith("tv"):
        b, m, r = parse_tv(varm)
        vh = residual_rescue(v, trellis_values(b, m), r)
    else:
        raise ValueError(arm)
    return torch.cat((kh, vh), dim=1)


def resident_note(arm: str, shape: KVShape) -> dict:
    """What an arm keeps beyond its per-row bytes, and the mean K+V bytes per token and head
    that results on this window: vLLM's bf16 boundary layers for the TurboQuant presets, the
    bf16 recent-token windows for KIVI (at the window's last position)."""
    d = shape.d
    if arm in TQ_ARMS and TQ_ARMS[arm][1]:
        kb, vb = row_bytes(arm, d)
        bf16 = turboquant_port.boundary_layers(shape.layers)
        mean = ((shape.layers - len(bf16)) * (kb + vb) + len(bf16) * 4 * d) / shape.layers
        return {"bf16_layers": bf16, "mean_kv_bytes_per_token": mean}
    if arm in KIVI_ARMS:
        return {"bf16_window_tokens": kivi_port.RESIDUAL, "group_size": kivi_port.GROUP,
                "kivi_revision": kivi_port.REVISION,
                "mean_kv_bytes_per_token": kivi_port.window_end_bytes(KIVI_ARMS[arm], d, shape.tokens)}
    if "+" in arm and KIVI_KEY.match(arm.split("+")[0]):
        kb, vb = row_bytes(arm, d)
        last = shape.tokens - 1
        full_keys = last - last // kivi_port.RESIDUAL * kivi_port.RESIDUAL + 1
        return {"bf16_key_window_tokens": kivi_port.RESIDUAL, "group_size": kivi_port.GROUP,
                "mean_kv_bytes_per_token": vb + ((shape.tokens - full_keys) * kb + full_keys * 2 * d) / shape.tokens}
    if "+" in arm and DEHUB_KEY.match(arm.split("+")[0]):
        kb, vb = row_bytes(arm, d)
        rank = int(DEHUB_KEY.match(arm.split("+")[0]).group(2))
        return {"head_rank": rank, "head_bits": dehub_key.HEAD_BITS, "calibrated": True,
                "basis_bytes_per_head": dehub_key.basis_bytes(rank, d),
                # the per-model basis, conservatively charged to one window's tokens
                "mean_kv_bytes_per_token": kb + vb + dehub_key.basis_bytes(rank, d) / shape.tokens}
    return {}


def forward_stats(model, ids: torch.Tensor, past_key_values=None, block: int = 512):
    """Run the decoder, then the LM head in blocks of positions, so the full-vocabulary
    logits of an 8,192-token window are never materialized at once (Hugging Face's
    `labels=` path upcasts them to f32 -- 4.6 GB for Qwen's 152k vocabulary -- on top of
    the model). Returns (mean next-token loss, per-position argmax, per-position target
    log-probability, past_key_values)."""
    out = model.model(ids, past_key_values=past_key_values, use_cache=True)
    hidden = out.last_hidden_state[0, :-1]
    targets = ids[0, 1:]
    n = hidden.shape[0]
    top1 = torch.empty(n, dtype=torch.long, device=ids.device)
    target_logp = torch.empty(n, dtype=torch.float32, device=ids.device)
    for a in range(0, n, block):
        lg = model.lm_head(hidden[a:a + block]).float()
        top1[a:a + block] = lg.argmax(dim=-1)
        target_logp[a:a + block] = (
            lg.gather(1, targets[a:a + block, None])[:, 0] - torch.logsumexp(lg, dim=-1)
        )
        del lg
    loss = float(-target_logp.mean())
    return loss, top1, target_logp, out.past_key_values


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn", choices=("eager", "sdpa"), default="eager",
                    help="attention implementation for the forward passes; the replay needs "
                         "no attention weights, so sdpa serves the paper's 8,192-token windows")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if not KV_BIN.exists():
        raise SystemExit(f"binary missing: {KV_BIN}")
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    # The KIVI arms, and the hybrid kivik arms through their own window geometry, are
    # scored against the bf16 cache read through the same position-dependent attention
    # path (the tiered-bf16 control), not against the flash pass the position-independent
    # arms are scored against: a masked SDPA moves the model by the
    # kernel's rounding alone (measured by the control), which is not attributable to KIVI.
    # The control therefore runs, in each window, before the first KIVI arm.
    if any(arm in KIVI_ARMS for arm in arms):
        arms = [arm for arm in arms if arm != TIERED_CONTROL]
        first = min(i for i, arm in enumerate(arms) if arm in KIVI_ARMS)
        arms.insert(first, TIERED_CONTROL)
    if needs_calibration(arms) and not os.environ.get("ULTRAVEC_CALIB_TEXT"):
        raise SystemExit("de-hub arms need ULTRAVEC_CALIB_TEXT: the pinned AG-News calibration rows")

    revision = MODELS[a.model]
    from huggingface_hub import constants as hf_constants
    snapshot = (Path(hf_constants.HF_HUB_CACHE) / ("models--" + a.model.replace("/", "--"))
                / "snapshots" / revision)
    source = str(snapshot) if snapshot.is_dir() else a.model
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, attn_implementation=a.attn, low_cpu_mem_usage=True,
        local_files_only=True,
    ).cuda().eval()
    cached_arrow = (Path(datasets_config.HF_DATASETS_CACHE) / "wikitext/wikitext-2-raw-v1/0.0.0"
                    / DATASET_REVISION / "wikitext-test.arrow")
    ds = (Dataset.from_file(str(cached_arrow)) if cached_arrow.is_file() else
          load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test",
                       revision=DATASET_REVISION, download_mode="reuse_dataset_if_exists"))
    tokenized = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    head = None
    if needs_calibration(arms):
        # One protocol-length window of calibration text through the model, never a
        # scored token: the de-hub basis and ranges are fit on its keys and frozen.
        calib = tok(dehub_key.calibration_text(Path(os.environ["ULTRAVEC_CALIB_TEXT"])), return_tensors="pt").input_ids
        if calib.shape[1] < a.tokens:
            raise RuntimeError(f"calibration text has {calib.shape[1]} tokens, the window needs {a.tokens}")
        with torch.no_grad():
            ccache = model.model(calib[:, :a.tokens].cuda(), use_cache=True).past_key_values
        head = dehub_key.fit(torch.stack([ccache[l][0][0].permute(1, 0, 2).float().cpu() for l in range(len(ccache))]))
        del ccache
        torch.cuda.empty_cache()

    stats = {arm: {"nll": 0.0, "ref_nll": 0.0, "agree": 0, "drift": [], "chunks": [],
                   "bf16_agree": 0, "bf16_drift": []} for arm in arms}
    bf16_nll = 0.0
    scored = 0
    d = None
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="kvq-") as tmp:
        work = Path(tmp)
        for chunk in range(a.chunks):
            begin = chunk * a.tokens
            ids = tokenized[:, begin:begin + a.tokens].cuda()
            if ids.shape[1] != a.tokens:
                raise RuntimeError(f"corpus cannot provide chunk {chunk}")
            with torch.no_grad():
                base_loss, base_top1, base_target_logp, cache = forward_stats(model, ids)
            layers = len(cache)
            kv_heads = cache[0][0].shape[1]
            d = cache[0][0].shape[-1]
            shape = KVShape(layers, a.tokens, kv_heads, d)
            rows = [torch.cat((cache[l][0][0].permute(1, 0, 2), cache[l][1][0].permute(1, 0, 2)), dim=-1)
                    .reshape(-1, 2 * d) for l in range(layers)]
            kv = torch.cat(rows).contiguous().cpu()          # bf16 [layers*T*heads, 2d]
            del cache, rows
            torch.cuda.empty_cache()
            weight = a.tokens - 1
            bf16_nll += base_loss * weight
            scored += weight
            memo: dict = {}
            control = None  # (loss, top1, target log-prob) of the tiered-bf16 control
            references: dict = {}  # per tiered geometry other than KIVI's: unquantized rows through it
            for arm in arms:
                out = apply_arm(arm, kv, shape, a.seed, work, memo, head)

                def per_layer(rows: torch.Tensor):
                    grid = rows.to(torch.bfloat16).reshape(layers, a.tokens, kv_heads, 2, d).cuda()
                    return [(grid[l, :, :, 0].permute(1, 0, 2).unsqueeze(0),
                             grid[l, :, :, 1].permute(1, 0, 2).unsqueeze(0)) for l in range(layers)]

                if isinstance(out, kivi_port.TieredRows):
                    combos = kivi_port.blocks(a.tokens, out.key_window, out.value_window)
                    replay = TieredReplayCache(per_layer(out.rows), per_layer(kv), combos)
                    scope = tiered_attention(model, a.tokens, out, combos)
                else:
                    pairs = per_layer(out)
                    replay = ReplayCache([p[0] for p in pairs], [p[1] for p in pairs])
                    scope = nullcontext()
                deq = out
                with torch.no_grad(), scope:
                    loss, top1, target_logp, _ = forward_stats(model, ids, replay)
                if arm == TIERED_CONTROL:
                    control = (loss, top1, target_logp)
                geometry = tiered_geometry(arm)
                if arm in KIVI_ARMS:
                    ref_loss, ref_top1, ref_logp = control
                elif geometry is not None and arm != TIERED_CONTROL:
                    if geometry not in references:
                        ident = kivi_port.TieredRows(kv.to(torch.float32), *geometry)
                        icombos = kivi_port.blocks(a.tokens, *geometry)
                        with torch.no_grad(), tiered_attention(model, a.tokens, ident, icombos):
                            references[geometry] = forward_stats(
                                model, ids, TieredReplayCache(per_layer(ident.rows), per_layer(kv), icombos))[:3]
                    ref_loss, ref_top1, ref_logp = references[geometry]
                else:
                    ref_loss, ref_top1, ref_logp = base_loss, base_top1, base_target_logp
                agree = int((top1 == ref_top1).sum())
                drift = (target_logp - ref_logp).abs().cpu()
                s = stats[arm]
                s["nll"] += loss * weight
                s["ref_nll"] += ref_loss * weight
                s["agree"] += agree
                s["drift"].append(drift)
                s["bf16_agree"] += int((top1 == base_top1).sum())
                s["bf16_drift"].append((target_logp - base_target_logp).abs().cpu())
                s["chunks"].append({"chunk": chunk, "bf16_loss": base_loss, "reference_loss": ref_loss, "loss": loss,
                                    "top1_agreement": agree / weight,
                                    "p99_target_logprob_drift": float(drift.quantile(0.99))})
                print(f"chunk {chunk} {arm:>10}: loss {loss:.4f} (ref {ref_loss:.4f}, bf16 {base_loss:.4f}) "
                      f"top1 {agree/weight:.4f} p99drift {float(drift.quantile(0.99)):.3f}  "
                      f"[{time.time()-t0:.0f}s]", flush=True)
                del top1, target_logp, deq, out, replay
                torch.cuda.empty_cache()
            del ids, kv, memo, control, references
            torch.cuda.empty_cache()

    bf16_loss = bf16_nll / scored
    report = {
        "model": a.model, "revision": revision, "dataset_revision": DATASET_REVISION,
        "tokens": a.tokens, "chunks": a.chunks, "scored_tokens": scored, "seed": a.seed,
        "attn_implementation": a.attn,
        "head_dim": d, "bf16_loss": bf16_loss, "bf16_ppl": float(np.exp(bf16_loss)),
        "arms": {},
    }
    if any(arm in KIVI_ARMS or arm == TIERED_CONTROL for arm in arms):
        report["kivi"] = {"revision": kivi_port.REVISION, "group_size": kivi_port.GROUP,
                          "residual_length": kivi_port.RESIDUAL}
    if head is not None:
        report["dehub_calibration"] = {"source": dehub_key.CALIBRATION_SOURCE, "sha256": dehub_key.CALIBRATION_SHA256,
                                       "tokens": a.tokens, "head_bits": dehub_key.HEAD_BITS}
    if any(arm in TQ_ARMS for arm in arms):
        report["turboquant"] = {"vllm": "0.20.0", "presets": sorted({TQ_ARMS[arm][0] for arm in arms if arm in TQ_ARMS}),
                                "device": "cuda" if torch.cuda.is_available() else "cpu"}
    print(f"\n=== {a.model}  {a.chunks}x{a.tokens} tokens  bf16 PPL {np.exp(bf16_loss):.4f} ===")
    print("| arm | K B | V B | K+V B | PPL | PPL ratio | dPPL | top-1 agree | p99 drift |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        s = stats[arm]
        loss = s["nll"] / scored
        drift = torch.cat(s["drift"])
        kb, vb = row_bytes(arm, d)
        ref_loss = s["ref_nll"] / scored
        rep = {"loss": loss, "ppl": float(np.exp(loss)), "ppl_ratio": float(np.exp(loss - ref_loss)),
               "top1_agreement": s["agree"] / scored, "p99_target_logprob_drift": float(drift.quantile(0.99)),
               "reference": (TIERED_CONTROL if arm in KIVI_ARMS else
                             f"tiered-bf16 k{tiered_geometry(arm)[0]} v{tiered_geometry(arm)[1]}"
                             if tiered_geometry(arm) and arm != TIERED_CONTROL else "bf16"),
               "k_bytes": kb, "v_bytes": vb, **resident_note(arm, shape), "chunks": s["chunks"]}
        if tiered_geometry(arm) is not None:
            # the same arm scored against the flash bf16 pass, reported alongside
            rep["vs_bf16"] = {"ppl_ratio": float(np.exp(loss - bf16_loss)), "top1_agreement": s["bf16_agree"] / scored,
                              "p99_target_logprob_drift": float(torch.cat(s["bf16_drift"]).quantile(0.99))}
        report["arms"][arm] = rep
        print(f"| {arm} | {kb} | {vb} | {kb+vb} | {rep['ppl']:.4f} | {rep['ppl_ratio']:.5f} | "
              f"{rep['ppl']-np.exp(bf16_loss):+.4f} | {rep['top1_agreement']:.4f} | {rep['p99_target_logprob_drift']:.3f} |")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1))
    print("DONE kv_quality_unified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
