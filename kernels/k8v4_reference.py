"""Reference page serializer for the int records (K8V4, G16, H128, S8, I5).

The kernel probe (`probe_k8v4_d128.py`) compares every byte the CUDA writers emit with
these pages, and `scripts/test_int_page_reference.py` checks that they equal the Rust
serializers' (`ultravec-kv encode-int-pages`) byte for byte. Plain torch, no GPU.
"""
from __future__ import annotations

import struct

import torch

PAGE_TOKENS = 16


def hadamard_128(rows: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester H128 using the CUDA kernel's stage order."""
    if rows.shape[-1] != 128:
        raise ValueError("H128 requires a 128-dimensional trailing axis")
    transformed = rows.float().clone()
    stride = 1
    while stride < 128:
        view = transformed.view(*transformed.shape[:-1], -1, stride * 2)
        left = view[..., :stride].clone()
        right = view[..., stride:].clone()
        view[..., :stride] = left + right
        view[..., stride:] = left - right
        stride *= 2
    return transformed * 0.0883883461356163


def signed_hadamard_128(rows: torch.Tensor) -> torch.Tensor:
    """Apply the v7 signed transform H128 D, with D the Rademacher diagonal selected with seed 65537."""
    words = (0x282D656F, 0x9F755C0E, 0xADC3D279, 0x18D5977F)
    signs = torch.tensor(
        [
            -1.0 if (words[index // 32] >> (index & 31)) & 1 else 1.0
            for index in range(128)
        ],
        device=rows.device,
    )
    return hadamard_128(rows.float() * signs)


def page_layout(
    value_group_size: int, protected_row_bytes: int = 0
) -> tuple[int, int, int, int, int]:
    value_groups = 128 // value_group_size
    value_scale_stride = value_groups * 2
    key_payload_offset = (
        (32 + PAGE_TOKENS * value_scale_stride + 63) // 64
    ) * 64
    value_payload_offset = key_payload_offset + PAGE_TOKENS * 128
    protected_payload_offset = value_payload_offset + PAGE_TOKENS * 64
    page_bytes = protected_payload_offset + PAGE_TOKENS * protected_row_bytes
    return (
        value_scale_stride,
        key_payload_offset,
        value_payload_offset,
        protected_payload_offset,
        page_bytes,
    )


def quantize(row: torch.Tensor, limit: int) -> tuple[int, torch.Tensor]:
    maximum = row.float().abs().max()
    scale = torch.tensor(0.0) if maximum == 0 else (maximum / limit).half().float()
    scale_bits = int(scale.half().view(torch.uint16))
    if scale == 0:
        codes = torch.zeros(row.numel(), dtype=torch.int32)
    else:
        codes = torch.round(row.float() / scale).clamp(-limit, limit).to(torch.int32)
    return scale_bits, codes


def reference_bytes(
    key: torch.Tensor, value: torch.Tensor, value_group_size: int,
    transform: str = "none",
) -> bytes:
    tokens, heads, _ = key.shape
    blocks = (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
    sparse8_fp8 = transform == "h128s8"
    sparse8_i5f8 = transform == "h128s8i5"
    sparse8 = sparse8_fp8 or sparse8_i5f8
    (
        value_scale_stride,
        key_payload_offset,
        value_payload_offset,
        protected_payload_offset,
        page_bytes,
    ) = (
        page_layout(value_group_size, 16 if sparse8_fp8 else 6 if sparse8_i5f8 else 0)
    )
    output = bytearray(blocks * heads * page_bytes)
    key = key.cpu()
    value = value.cpu()
    if transform == "sh128k":
        key = signed_hadamard_128(key)
    elif transform in ("h128", "h128k", "h128s8", "h128s8i5"):
        key = hadamard_128(key)
    for token in range(tokens):
        block, offset = divmod(token, PAGE_TOKENS)
        for head in range(heads):
            base = (block * heads + head) * page_bytes
            key_scale, key_codes = quantize(key[token, head], 127)
            struct.pack_into("<H", output, base + offset * 2, key_scale)
            value_codes = torch.empty(128, dtype=torch.int32)
            protected: list[int] = []
            if sparse8:
                pair_winners = [
                    pair * 2 + int(
                        abs(float(value[token, head, pair * 2 + 1]))
                        > abs(float(value[token, head, pair * 2]))
                    )
                    for pair in range(64)
                ]
                protected = sorted(
                    pair_winners,
                    key=lambda dimension: (
                        -abs(float(value[token, head, dimension])), dimension
                    ),
                )[:8]
                protected.sort(key=lambda dimension: dimension // 2)
            for group_begin in range(0, 128, value_group_size):
                group = group_begin // value_group_size
                scale_values = value[
                    token, head, group_begin:group_begin + value_group_size
                ].clone()
                if sparse8:
                    for dimension in protected:
                        if group_begin <= dimension < group_begin + value_group_size:
                            scale_values[dimension - group_begin] = 0
                value_scale, group_codes = quantize(
                    scale_values, 7
                )
                struct.pack_into(
                    "<H", output,
                    base + 32 + offset * value_scale_stride + group * 2,
                    value_scale,
                )
                value_codes[group_begin:group_begin + value_group_size] = group_codes
            if sparse8:
                value_codes[protected] = -8
            key_payload = base + key_payload_offset + offset * 128
            value_payload = base + value_payload_offset + offset * 64
            for dimension in range(128):
                output[key_payload + dimension] = int(key_codes[dimension]) & 0xFF
            for dimension in range(0, 128, 2):
                output[value_payload + dimension // 2] = (
                    (int(value_codes[dimension]) & 15)
                    | ((int(value_codes[dimension + 1]) & 15) << 4)
                )
            if sparse8_fp8:
                protected_payload = base + protected_payload_offset + offset * 16
                pair_mask = sum(1 << (dimension // 2) for dimension in protected)
                struct.pack_into("<Q", output, protected_payload, pair_mask)
                for rank, dimension in enumerate(protected):
                    fp8_bits = int(
                        value[token, head, dimension]
                        .clamp(-448.0, 448.0)
                        .to(torch.float8_e4m3fn)
                        .view(torch.uint8)
                    )
                    output[protected_payload + 8 + rank] = fp8_bits
            elif sparse8_i5f8:
                protected_payload = base + protected_payload_offset + offset * 6
                exact = value[token, head, protected].float()
                target_scale = exact.abs().max() / 15.0
                scale_tensor = target_scale.clamp(0.0, 448.0).to(torch.float8_e4m3fn)
                scale = float(scale_tensor.float())
                scale_bits = int(scale_tensor.view(torch.uint8))
                rescue_codes = (
                    torch.zeros(8, dtype=torch.int32)
                    if scale == 0.0
                    else torch.round(exact / scale).clamp(-15, 15).to(torch.int32)
                )
                packed_rescues = sum(
                    (int(code) & 31) << (rank * 5)
                    for rank, code in enumerate(rescue_codes)
                )
                output[protected_payload] = scale_bits
                output[protected_payload + 1:protected_payload + 6] = (
                    packed_rescues.to_bytes(5, "little")
                )
    return bytes(output)
