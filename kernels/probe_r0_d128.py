#!/usr/bin/env python3
"""Guarded RTX 5090 byte-parity and decode probe for the rank-zero trellis kernel."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from cuda.bindings import driver as cu

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "m6": (
        ROOT / "configs/layout-r0-d128.json",
        ROOT / "kernels/build/ultravec_r0_d128_sm_120.ptx",
    ),
    "m4": (
        ROOT / "configs/layout-serving-r0-d128-k3-v2-m4.json",
        ROOT / "kernels/build/ultravec_r0_d128_k3_v2_m4_sm_120.ptx",
    ),
}


def check(error, what: str) -> None:
    if isinstance(error, tuple):
        error = error[0]
    if error != cu.CUresult.CUDA_SUCCESS:
        _, name = cu.cuGetErrorName(error)
        _, message = cu.cuGetErrorString(error)
        raise RuntimeError(f"CUDA {what}: {name.decode()}: {message.decode()}")


class Arguments:
    def __init__(self, *values: object) -> None:
        self.holders: list[object] = []
        for value in values:
            if isinstance(value, torch.Tensor):
                self.holders.append(ctypes.c_void_p(value.data_ptr()))
            elif isinstance(value, int):
                self.holders.append(ctypes.c_int32(value))
            elif isinstance(value, float):
                self.holders.append(ctypes.c_float(value))
            else:
                raise TypeError(type(value))
        addresses = (ctypes.c_void_p * len(self.holders))(
            *[ctypes.cast(ctypes.pointer(value), ctypes.c_void_p) for value in self.holders]
        )
        self.buffer = bytes(addresses)


def launch(function: object, grid: int, block: int, arguments: Arguments) -> None:
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    error, = cu.cuLaunchKernel(function, grid, 1, 1, block, 1, 1, 0, stream, arguments.buffer, 0)
    check(error, "launch")


def rust(
    config: Path,
    command: str,
    input_path: Path,
    output_path: Path,
    k_seed: int,
    v_seed: int,
) -> None:
    subprocess.run(
        ["cargo", "run", "--quiet", "--locked", "--offline", "--", command,
         str(config), str(k_seed), str(v_seed), str(input_path), str(output_path)],
        cwd=ROOT, check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--attention-tokens", type=int, default=257)
    parser.add_argument("--k-seed", type=int, default=17)
    parser.add_argument("--v-seed", type=int, default=29)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="m6")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    config, ptx = PROFILES[args.profile]
    memory = args.profile.removeprefix("m")
    suffix = f"r0_d128_k3_v2_m{memory}"
    if not ptx.is_file():
        subprocess.run(["python3", "kernels/build.py", "--k-seed", str(args.k_seed),
                        "--v-seed", str(args.v_seed), "--profile", args.profile],
                       cwd=ROOT, check=True)

    torch.cuda.init()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    inputs = torch.randn(args.rows, 256, device=device, dtype=torch.bfloat16)
    slots_storage = torch.full((args.rows * 88 + 2,), 0xA5, device=device, dtype=torch.uint8)
    slots = slots_storage[:args.rows * 88].reshape(args.rows, 88)
    decoded_storage = torch.full((args.rows * 256 + 2,), float("nan"), device=device, dtype=torch.float32)
    decoded = decoded_storage[:args.rows * 256].reshape(args.rows, 256)
    error, module = cu.cuModuleLoadData(ptx.read_bytes())
    check(error, "module load")
    error, encode = cu.cuModuleGetFunction(module, f"ultravec_encode_{suffix}".encode())
    check(error, "encode lookup")
    error, decode = cu.cuModuleGetFunction(module, f"ultravec_decode_{suffix}".encode())
    check(error, "decode lookup")
    error, encode_paged = cu.cuModuleGetFunction(
        module, f"ultravec_encode_paged_{suffix}".encode()
    )
    check(error, "paged encode lookup")
    error, attention_partial = cu.cuModuleGetFunction(
        module, f"ultravec_attention_partial_{suffix}".encode()
    )
    check(error, "attention partial lookup")
    error, transform_query = cu.cuModuleGetFunction(
        module, f"ultravec_transform_query_{suffix}".encode()
    )
    check(error, "query transform lookup")
    error, attention_reduce = cu.cuModuleGetFunction(
        module, f"ultravec_attention_reduce_{suffix}".encode()
    )
    check(error, "attention reduce lookup")
    error, attention_scalar = cu.cuModuleGetFunction(
        module, f"ultravec_attention_paged_scalar_{suffix}".encode()
    )
    check(error, "scalar attention lookup")

    encode_args = Arguments(inputs, slots, args.rows)
    decode_args = Arguments(slots, decoded, args.rows)
    launch(encode, args.rows * 2, 32, encode_args)
    torch.cuda.synchronize()
    if not torch.all(slots_storage[-2:] == 0xA5):
        raise RuntimeError("encode overwrote row sentinels")

    with tempfile.TemporaryDirectory(prefix="ultravec-kv-probe-") as directory:
        temp = Path(directory)
        input_path = temp / "input.bin"
        rust_slots_path = temp / "rust-slots.bin"
        rust_decoded_path = temp / "rust-decoded.bin"
        input_path.write_bytes(inputs.cpu().view(torch.uint16).numpy().tobytes())
        rust(config, "encode-bf16-r0", input_path, rust_slots_path, args.k_seed, args.v_seed)
        rust_slots = torch.frombuffer(bytearray(rust_slots_path.read_bytes()), dtype=torch.uint8).reshape(args.rows, 88)
        gpu_slots = slots.cpu()
        mismatch = gpu_slots != rust_slots
        mismatch_count = int(mismatch.sum().item())
        mismatch_rows = int(mismatch.any(dim=1).sum().item())
        if mismatch_count:
            first = mismatch.nonzero()[0].tolist()
            raise RuntimeError(
                f"byte parity failed: {mismatch_count} bytes across {mismatch_rows} rows; first={first}, "
                f"gpu={int(gpu_slots[first[0], first[1]])}, rust={int(rust_slots[first[0], first[1]])}; "
                f"gpu_prefix={gpu_slots[first[0], :53].tolist()}, rust_prefix={rust_slots[first[0], :53].tolist()}"
            )
        rust(config, "decode-f32-r0", rust_slots_path, rust_decoded_path, args.k_seed, args.v_seed)
        rust_decoded = torch.frombuffer(bytearray(rust_decoded_path.read_bytes()), dtype=torch.float32).reshape(args.rows, 256)

    launch(decode, (args.rows + 31) // 32, 32, decode_args)
    torch.cuda.synchronize()
    if not torch.isnan(decoded_storage[-2:]).all():
        raise RuntimeError("decode overwrote row sentinels")
    delta = (decoded.cpu() - rust_decoded).abs()
    maximum = float(delta.max().item())
    mean = float(delta.mean().item())
    if maximum > 1e-3:
        index = int(delta.argmax().item())
        raise RuntimeError(f"decode tolerance failed: max_abs={maximum} flat_index={index}")

    tokens = args.attention_tokens
    kv_heads = 8
    q_heads = 32
    blocks = (tokens + 15) // 16
    paged_input = torch.randn(tokens, kv_heads, 256, device=device, dtype=torch.bfloat16)
    cache = torch.full((blocks, kv_heads, 1408), 0xA5, device=device, dtype=torch.uint8)
    block_table = torch.arange(blocks - 1, -1, -1, device=device, dtype=torch.int32)
    offsets = torch.arange(tokens, device=device, dtype=torch.int64) % 16
    logical_blocks = torch.arange(tokens, device=device, dtype=torch.int64) // 16
    slot_mapping = block_table.to(torch.int64)[logical_blocks] * 16 + offsets
    paged_args = Arguments(paged_input, cache, slot_mapping, tokens, kv_heads)
    launch(encode_paged, tokens * kv_heads * 2, 32, paged_args)
    torch.cuda.synchronize()
    query = torch.randn(q_heads, 128, device=device, dtype=torch.bfloat16)
    seq_len = torch.tensor([tokens], device=device, dtype=torch.int32)
    output = torch.empty_like(query)
    scalar_output = torch.empty_like(query)
    splits = 32
    query_code = torch.empty(q_heads, 128, device=device, dtype=torch.float32)
    partials = torch.empty(q_heads, splits, 130, device=device, dtype=torch.float32)
    counters = torch.zeros(kv_heads, device=device, dtype=torch.int32)
    attention_args = Arguments(
        query_code, cache, block_table, seq_len, blocks, kv_heads, q_heads, partials, splits,
        counters, output
    )
    scalar_attention_args = Arguments(
        query, cache, block_table, seq_len, blocks, kv_heads, q_heads, scalar_output
    )

    with tempfile.TemporaryDirectory(prefix="ultravec-kv-paged-") as directory:
        temp = Path(directory)
        paged_input_path = temp / "input.bin"
        rust_slots_path = temp / "rust-slots.bin"
        rust_decoded_path = temp / "rust-decoded.bin"
        paged_input_path.write_bytes(paged_input.cpu().reshape(-1, 256).view(torch.uint16).numpy().tobytes())
        rust(config, "encode-bf16-r0", paged_input_path, rust_slots_path, args.k_seed, args.v_seed)
        rust_slots = torch.frombuffer(bytearray(rust_slots_path.read_bytes()), dtype=torch.uint8).reshape(tokens, kv_heads, 88)
        cache_cpu = cache.cpu()
        for token in range(tokens):
            physical = int(block_table[token // 16].item())
            got = cache_cpu[physical, :, (token % 16) * 88:(token % 16 + 1) * 88]
            if not torch.equal(got, rust_slots[token]):
                raise RuntimeError(f"paged slot parity failed at token {token}")
        used = torch.zeros(blocks, 16, dtype=torch.bool)
        for token in range(tokens):
            used[int(block_table[token // 16].item()), token % 16] = True
        for block in range(blocks):
            for offset in range(16):
                if not used[block, offset] and not torch.all(
                    cache_cpu[block, :, offset * 88:(offset + 1) * 88] == 0xA5
                ):
                    raise RuntimeError("paged encode overwrote an unmapped slot")
        rust(config, "decode-f32-r0", rust_slots_path, rust_decoded_path, args.k_seed, args.v_seed)
        materialized = torch.frombuffer(
            bytearray(rust_decoded_path.read_bytes()), dtype=torch.float32
        ).reshape(tokens, kv_heads, 2, 128)

    launch(transform_query, (q_heads + 7) // 8, 256, Arguments(query, query_code, q_heads))
    launch(attention_partial, kv_heads * splits, 256, attention_args)
    launch(attention_scalar, 1, q_heads, scalar_attention_args)
    torch.cuda.synchronize()
    if not torch.all(counters == 0):
        raise RuntimeError("fused attention counters did not self-reset")
    query_f32 = query.cpu().float().reshape(kv_heads, q_heads // kv_heads, 128)
    keys = materialized[:, :, 0, :].permute(1, 0, 2)
    values = materialized[:, :, 1, :].permute(1, 0, 2)
    scores = torch.einsum("hqd,htd->hqt", query_f32, keys) / (128.0 ** 0.5)
    reference = torch.einsum("hqt,htd->hqd", torch.softmax(scores, dim=-1), values)
    reference_bf16 = reference.reshape(q_heads, 128).to(torch.bfloat16)
    output_cpu = output.cpu()
    scalar_output_cpu = scalar_output.cpu()
    attention_delta = (output_cpu.float() - reference_bf16.float()).abs()
    attention_maximum = float(attention_delta.max().item())
    output_bits = output_cpu.view(torch.int16).to(torch.int32) & 0xFFFF
    reference_bits = reference_bf16.view(torch.int16).to(torch.int32) & 0xFFFF
    output_ordered = torch.where(output_bits >= 0x8000, -(output_bits & 0x7FFF), output_bits & 0x7FFF)
    reference_ordered = torch.where(reference_bits >= 0x8000, -(reference_bits & 0x7FFF), reference_bits & 0x7FFF)
    attention_ulp = int((output_ordered - reference_ordered).abs().max().item())
    optimized_scalar_maximum = float(
        (output_cpu.float() - scalar_output_cpu.float()).abs().max().item()
    )
    if attention_maximum > 1e-3 and attention_ulp > 1:
        raise RuntimeError(
            f"attention tolerance failed: max_abs={attention_maximum}, max_bf16_ulp={attention_ulp}"
        )
    report = {
        "schema_version": 1,
        "status": "scoped-validation",
        "profile": args.profile,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "rows": args.rows,
        "byte_mismatches": mismatch_count,
        "mismatch_rows": mismatch_rows,
        "decode_max_abs": maximum,
        "decode_mean_abs": mean,
        "paged_tokens": tokens,
        "paged_slot_mismatches": 0,
        "attention_max_abs": attention_maximum,
        "attention_max_bf16_ulp": attention_ulp,
        "optimized_scalar_max_abs": optimized_scalar_maximum,
        "sentinels": "pass",
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
