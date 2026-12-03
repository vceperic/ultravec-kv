"""Barrier-free Triton decode path for the 3,136-byte K8V4 page (an explicit diagnostic selector)."""
from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _k8v4_decode_stage1(
    query_q8,
    query_scales,
    cache,
    block_table,
    seq_lens,
    partials,
    stride_query_batch,
    stride_query_head,
    stride_scale_batch,
    stride_block_table_batch,
    stride_partial_batch,
    stride_partial_head,
    stride_partial_split,
    KV_HEADS: tl.constexpr,
    GQA: tl.constexpr,
    SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    KEY_PAYLOAD_OFFSET: tl.constexpr,
    VALUE_PAYLOAD_OFFSET: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_KV: tl.constexpr,
):
    request = tl.program_id(0)
    q_head = tl.program_id(1)
    split = tl.program_id(2)
    kv_head = q_head // GQA

    tokens = tl.load(seq_lens + request)
    tokens_per_split = tl.cdiv(tokens, SPLITS)
    token_begin = split * tokens_per_split
    token_end = tl.minimum(token_begin + tokens_per_split, tokens)

    dimensions = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, BLOCK_KV)
    query_base = request * stride_query_batch + q_head * stride_query_head
    query = tl.load(query_q8 + query_base + dimensions).to(tl.float32)
    query_scale = tl.load(
        query_scales + request * stride_scale_batch + q_head
    ).to(tl.float32)

    running_maximum = -float("inf")
    running_denominator = 0.0
    accumulator = tl.zeros([HEAD_DIM], dtype=tl.float32)
    table_base = request * stride_block_table_batch

    for tile_begin in range(token_begin, token_end, BLOCK_KV):
        token = tile_begin + token_offsets
        token_mask = token < token_end
        logical_block = token // PAGE_TOKENS
        page_offset = token % PAGE_TOKENS
        physical_block = tl.load(
            block_table + table_base + logical_block,
            mask=token_mask,
            other=0,
        ).to(tl.int64)
        page_base = (
            (physical_block * KV_HEADS + kv_head) * PAGE_BYTES
        )

        key_scale_low = tl.load(
            cache + page_base + page_offset * 2,
            mask=token_mask,
            other=0,
        ).to(tl.uint16)
        key_scale_high = tl.load(
            cache + page_base + page_offset * 2 + 1,
            mask=token_mask,
            other=0,
        ).to(tl.uint16)
        key_scale_bits = key_scale_low | (key_scale_high << 8)
        key_scale = key_scale_bits.to(tl.float16, bitcast=True).to(tl.float32)
        key_raw = tl.load(
            cache
            + page_base[:, None]
            + KEY_PAYLOAD_OFFSET
            + page_offset[:, None] * HEAD_DIM
            + dimensions[None, :],
            mask=token_mask[:, None],
            other=0,
        )
        key_code = key_raw.to(tl.int8, bitcast=True).to(tl.float32)
        scores = tl.sum(query[None, :] * key_code, axis=1)
        scores *= query_scale * key_scale * SOFTMAX_SCALE
        scores = tl.where(token_mask, scores, -float("inf"))

        next_maximum = tl.maximum(tl.max(scores, axis=0), running_maximum)
        old_scale = tl.exp(running_maximum - next_maximum)
        probability = tl.exp(scores - next_maximum)

        value_scale_low = tl.load(
            cache + page_base + 32 + page_offset * 2,
            mask=token_mask,
            other=0,
        ).to(tl.uint16)
        value_scale_high = tl.load(
            cache + page_base + 32 + page_offset * 2 + 1,
            mask=token_mask,
            other=0,
        ).to(tl.uint16)
        value_scale_bits = value_scale_low | (value_scale_high << 8)
        value_scale = value_scale_bits.to(tl.float16, bitcast=True).to(
            tl.float32
        )
        value_raw = tl.load(
            cache
            + page_base[:, None]
            + VALUE_PAYLOAD_OFFSET
            + page_offset[:, None] * (HEAD_DIM // 2)
            + (dimensions // 2)[None, :],
            mask=token_mask[:, None],
            other=0,
        ).to(tl.int32)
        value_nibble = (value_raw >> ((dimensions % 2) * 4)[None, :]) & 15
        value_code = tl.where(
            value_nibble < 8, value_nibble, value_nibble - 16
        ).to(tl.float32)
        value = value_code * value_scale[:, None]
        accumulator = (
            accumulator * old_scale
            + tl.sum(probability[:, None] * value, axis=0)
        )
        running_denominator = (
            running_denominator * old_scale + tl.sum(probability, axis=0)
        )
        running_maximum = next_maximum

    partial_base = (
        request * stride_partial_batch
        + q_head * stride_partial_head
        + split * stride_partial_split
    )
    tl.store(partials + partial_base + dimensions, accumulator)
    tl.store(partials + partial_base + HEAD_DIM, running_maximum)
    tl.store(partials + partial_base + HEAD_DIM + 1, running_denominator)


def triton_k8v4_decode_stage1(
    query_q8: torch.Tensor,
    query_scales: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    partials: torch.Tensor,
    splits: int,
    softmax_scale: float,
    block_kv: int = 4,
) -> None:
    """Write exact online-softmax split partials in the CUDA reducer ABI."""
    batch_size, q_heads, head_dim = query_q8.shape
    kv_heads = cache.shape[1]
    gqa = q_heads // kv_heads
    grid = (batch_size, q_heads, splits)
    _k8v4_decode_stage1[grid](
        query_q8,
        query_scales,
        cache,
        block_table,
        seq_lens,
        partials,
        query_q8.stride(0),
        query_q8.stride(1),
        query_scales.stride(0),
        block_table.stride(0),
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        KV_HEADS=kv_heads,
        GQA=gqa,
        SPLITS=splits,
        HEAD_DIM=head_dim,
        PAGE_TOKENS=16,
        PAGE_BYTES=3136,
        KEY_PAYLOAD_OFFSET=64,
        VALUE_PAYLOAD_OFFSET=2112,
        SOFTMAX_SCALE=softmax_scale,
        BLOCK_KV=block_kv,
        num_warps=max(1, block_kv // 4),
        num_stages=1,
    )
