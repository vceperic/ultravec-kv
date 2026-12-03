#!/usr/bin/env python3
"""Compare the torch TurboQuant port (turboquant_port.py) with vLLM 0.20.0's own kernels.

Loads `triton_turboquant_store.py` and `triton_turboquant_decode.py` unmodified from a
vLLM 0.20.0 source tree (the sdist, sha256 recorded in baselines/manifest.toml) with
import shims for the two vLLM helpers they need (`vllm.triton_utils`,
`vllm.platforms.current_platform`); the stage-2 decode module they import is loaded from
the same tree. It writes random bf16 K/V rows into a paged TurboQuant cache with vLLM's store launcher, reads them
back with vLLM's full-dequant kernel exactly as `TurboQuantAttentionImpl._continuation_prefill`
launches it, and compares both with the port:

  cache bytes   every slot byte of the store kernel against `turboquant_port.pack`
  dequant       the kernel's fp16 keys (rotated domain for MSE presets) and values
                against the port's decode of the same codes, rounded to fp16

The stated tolerance (`within_tolerance`): every cache byte but the value codes is
exact; a value code may differ by one step only for a value within 1e-4 of a step of a
rounding midpoint, which is what Triton's default (approximate, on the GPU) f32 division
does to the kernel's `(v - min) / scale`, and the two codes are then equally far from
the value; dequantization of identical bytes is exact for values and within one fp16
ulp for norm-corrected keys. Under the CPU interpreter, whose division is IEEE, the MSE presets are byte-exact.

On a CUDA device the kernels run natively and all four presets of `turboquant_port.PRESETS` are compared. With
--device cpu the script sets TRITON_INTERPRET=1 and Triton interprets the kernels on the
CPU; the interpreter's FP8 cast rounds halves away from zero and does not saturate, so it
is not the hardware's `cvt.rn.satfinite` conversion, and on the CPU only the three MSE presets (`turboquant_4bit_nc`, `turboquant_k3v4_nc`, `turboquant_3bit_nc`; no FP8 on their path) are compared, with `turboquant_k8v4` listed under `presets_not_compared`.

Usage
  python3 scripts/check_turboquant_port.py --vllm-source DIR [--device cuda|cpu] [--output out.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL_FILES = {
    "vllm.v1.attention.ops.triton_decode_attention": "vllm/v1/attention/ops/triton_decode_attention.py",
    "vllm.v1.attention.ops.triton_turboquant_decode": "vllm/v1/attention/ops/triton_turboquant_decode.py",
    "vllm.v1.attention.ops.triton_turboquant_store": "vllm/v1/attention/ops/triton_turboquant_store.py",
}


def load_vllm_kernels(source: Path):
    """Import the TurboQuant kernel modules and their stage-2 decode module from `source` without importing vLLM."""
    import torch
    import triton
    import triton.language as tl

    for package in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
        module = sys.modules.setdefault(package, types.ModuleType(package))
        module.__path__ = []  # namespace-like: submodules come from the loader below
    utils = types.ModuleType("vllm.triton_utils")
    utils.triton, utils.tl, utils.HAS_TRITON = triton, tl, True
    sys.modules["vllm.triton_utils"] = utils
    platforms = types.ModuleType("vllm.platforms")

    class _Platform:
        @staticmethod
        def is_cuda_alike() -> bool:
            return torch.cuda.is_available()

        @staticmethod
        def is_rocm() -> bool:
            return False

        @staticmethod
        def is_cuda() -> bool:
            return torch.cuda.is_available()

    platforms.current_platform = _Platform()
    sys.modules["vllm.platforms"] = platforms
    loaded = {}
    for name, relative in KERNEL_FILES.items():
        path = source / relative
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; --vllm-source must be a vLLM 0.20.0 tree")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


def random_rows(n: int, heads: int, d: int, seed: int, device):
    """bf16 K/V rows with the shapes the cache sees: a few heavy key channels (as in Qwen's
    keys), rows spanning six orders of magnitude, and keys past E4M3's saturation."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn(n, heads, d, generator=g)
    k[..., :4] *= 24.0
    k *= torch.logspace(-3, 2, n)[:, None, None]
    k[: n // 64, :, 0] = torch.linspace(300.0, 900.0, n // 64)[:, None]
    v = torch.randn(n, heads, d, generator=g) * torch.logspace(-2, 1, n)[:, None, None]
    v[: n // 64] = 0.25  # constant rows: the 1e-8 scale floor
    return k.to(torch.bfloat16).to(device), v.to(torch.bfloat16).to(device)


def compare(source: Path, device: str, tokens: int, heads: int, d: int, seed: int) -> dict:
    import torch
    import turboquant_port as tq

    kernels = load_vllm_kernels(source)
    store = kernels["vllm.v1.attention.ops.triton_turboquant_store"]
    dequant = kernels["vllm.v1.attention.ops.triton_turboquant_decode"]
    block_size = 16
    report: dict[str, object] = {"device": device, "tokens": tokens, "kv_heads": heads, "head_dim": d,
                                 "seed": seed, "presets": {}}
    presets = {n: p for n, p in tq.PRESETS.items() if device != "cpu" or not p.key_fp8}
    report["presets_not_compared"] = sorted(set(tq.PRESETS) - set(presets))
    for name, preset in presets.items():
        key, value = random_rows(tokens, heads, d, seed, device)
        blocks = -(-tokens // block_size)
        slot = preset.slot_bytes(d)
        cache = torch.zeros(blocks, block_size, heads, slot, dtype=torch.uint8, device=device)
        slots = torch.arange(tokens, dtype=torch.int32, device=device)
        hadamard, centroids, midpoints = tq.tables(preset, d, device)
        store.triton_turboquant_store(
            key, value, cache, slots, hadamard, midpoints,
            mse_bits=0 if preset.key_fp8 else preset.key_bits,
            key_packed_size=preset.key_bytes(d), value_quant_bits=preset.value_bits,
            key_fp8=preset.key_fp8,
        )
        reference_bytes = cache.reshape(blocks * block_size, heads, slot)[:tokens].reshape(-1, slot)
        codes = tq.encode(key.reshape(-1, d), value.reshape(-1, d), preset)
        port_bytes = tq.pack(codes, preset, d)
        byte_mismatch = (reference_bytes != port_bytes)
        mismatched_rows = int(byte_mismatch.any(dim=1).sum())
        # The value codes are compared on their own. vLLM's kernel divides with Triton's
        # default f32 division, which on the GPU is the approximate div.full.f32, so a
        # value lying within an ulp of a rounding midpoint can round to the other code;
        # both codes are then equally far from the value. Everything else must be exact.
        lo = preset.key_bytes(d)
        data = -(-d * preset.value_bits // 8)
        value_code_cols = torch.zeros(slot, dtype=torch.bool, device=device)
        value_code_cols[lo: lo + data] = True
        other_mismatches = int(byte_mismatch[:, ~value_code_cols].sum())

        def unpack(raw: torch.Tensor) -> torch.Tensor:
            raw = raw.to(torch.int64)
            if preset.value_bits == 4:
                return torch.stack((raw & 0xF, raw >> 4), dim=2).reshape(raw.shape[0], d).to(torch.int32)
            groups = raw.reshape(raw.shape[0], d // 8, 3)
            word = groups[:, :, 0] | (groups[:, :, 1] << 8) | (groups[:, :, 2] << 16)
            return torch.stack([(word >> (3 * j)) & 0x7 for j in range(8)], dim=2).reshape(raw.shape[0], d).to(torch.int32)

        ref_codes = unpack(reference_bytes[:, lo: lo + data])
        code_diff = (ref_codes - codes.value_idx).abs()
        v32 = value.reshape(-1, d).float()
        vmin = v32.amin(dim=1, keepdim=True)
        step = ((v32.amax(dim=1, keepdim=True) - vmin) / float(2**preset.value_bits - 1)).clamp_min(1e-8)
        t = ((v32 - vmin).double() / step.double())
        midpoint_distance = (t - t.floor() - 0.5).abs()[code_diff > 0]

        # read back with the kernel the continuation-prefill path launches
        block_table = torch.arange(blocks, dtype=torch.int32, device=device)[None, :]
        alloc = blocks * block_size
        k_out = torch.zeros(1, heads, alloc, d, dtype=torch.float16, device=device)
        v_out = torch.zeros(1, heads, alloc, d, dtype=torch.float16, device=device)
        dequant._tq_full_dequant_kv[(alloc, heads)](
            cache, block_table, centroids, k_out, v_out,
            k_out.stride(0), k_out.stride(1), k_out.stride(2),
            v_out.stride(0), v_out.stride(1), v_out.stride(2),
            cache.stride(0), cache.stride(1), cache.stride(2), block_table.stride(0),
            HEAD_DIM=d, BLOCK_SIZE=block_size, NUM_KV_HEADS=heads,
            MSE_BYTES=d if preset.key_fp8 else -(-d * preset.key_bits // 8),
            KPS=preset.key_bytes(d), VQB=preset.value_bits, VAL_DATA_BYTES=-(-d * preset.value_bits // 8),
            MSE_BITS=0 if preset.key_fp8 else preset.key_bits, KEY_FP8=1 if preset.key_fp8 else 0,
            BLOCK_D=d, NORM_CORRECTION=1 if preset.norm_correction else 0,
            FP8_E4B15=dequant._use_fp8_e4b15(torch.device(device).index or 0) if device != "cpu" else 0,
            num_warps=4,
        )
        ref_k = k_out[0, :, :tokens].transpose(0, 1).reshape(-1, d)
        ref_v = v_out[0, :, :tokens].transpose(0, 1).reshape(-1, d)
        # decode the port from the KERNEL's value codes, so the dequant comparison isolates
        # the read path from the store-path comparison above
        read = tq.Codes(codes.key_idx, codes.key_norm16, codes.key_fp8, ref_codes, codes.value_scale16,
                        codes.value_zero16)
        port_k = tq.decode_rotated_keys(read, preset, d).to(torch.float16)
        port_v = tq.decode(read, preset, d)[1].to(torch.float16)
        dk = (ref_k.float() - port_k.float()).abs()
        dv = (ref_v.float() - port_v.float()).abs()
        ulp_k = torch.finfo(torch.float16).eps * ref_k.float().abs().clamp_min(2.0**-14)
        report["presets"][name] = {
            "slot_bytes": slot,
            "rows": tokens * heads,
            "cache_byte_mismatches": int(byte_mismatch.sum()),
            "cache_rows_with_any_mismatch": mismatched_rows,
            "cache_byte_mismatches_outside_value_codes": other_mismatches,
            "value_coordinates": int(code_diff.numel()),
            "value_code_mismatches": int((code_diff > 0).sum()),
            "value_code_max_step": int(code_diff.max()),
            "value_code_mismatch_max_midpoint_distance": float(midpoint_distance.max()) if midpoint_distance.numel() else 0.0,
            "dequant_key_mismatches": int((dk > 0).sum()),
            "dequant_key_max_abs": float(dk.max()),
            "dequant_key_max_ulps": float((dk / ulp_k).max()),
            "dequant_value_mismatches": int((dv > 0).sum()),
            "dequant_value_max_abs": float(dv.max()),
        }
    return report


def within_tolerance(result: dict) -> bool:
    """The stated tolerance: every byte but the value codes exact; value codes differ by at
    most one step, and only for values within 1e-4 of a step of a rounding midpoint (where
    the two codes reconstruct equally well); the dequant of identical bytes is exact for
    values and within one fp16 ulp for norm-corrected keys (a reduction-order difference)."""
    return (result["cache_byte_mismatches_outside_value_codes"] == 0
            and result["value_code_max_step"] <= 1
            and result["value_code_mismatch_max_midpoint_distance"] < 1e-4
            and result["dequant_value_mismatches"] == 0
            and result["dequant_key_max_ulps"] <= 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-source", type=Path, default=os.environ.get("ULTRAVEC_VLLM_SOURCE"))
    ap.add_argument("--device", default=None, help="cuda (default when available) or cpu (Triton interpreter)")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, default=None)
    a = ap.parse_args()
    if a.vllm_source is None:
        raise SystemExit("--vllm-source (or ULTRAVEC_VLLM_SOURCE) must name a vLLM 0.20.0 source tree")
    if a.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
        os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, str(HERE))
    report = compare(a.vllm_source.resolve(), device, a.tokens, a.heads, 128, a.seed)
    report["within_stated_tolerance"] = {name: within_tolerance(r) for name, r in report["presets"].items()}
    text = json.dumps(report, indent=1, sort_keys=True)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
