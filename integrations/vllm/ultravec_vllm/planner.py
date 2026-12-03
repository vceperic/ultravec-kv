"""Context-length split planning for the vLLM plugin."""
from __future__ import annotations

from dataclasses import dataclass


SUPPORTED_SPLITS = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class SplitPlan:
    splits: int
    active_ctas: int
    target_ctas: int
    tokens_per_split: int


@dataclass(frozen=True)
class DensePrefixPlan:
    active_tokens: int
    promoted_blocks: int
    persistent_bytes_per_layer: int


def plan_dense_prefix(
    *, common_prefix_len: int, max_tokens: int, min_tokens: int,
    kv_heads: int, head_size: int = 128, block_size: int = 16,
) -> DensePrefixPlan:
    """Plan the bounded BF16 execution shadow without importing torch."""
    if min(common_prefix_len, max_tokens) < 0:
        raise ValueError("prefix lengths cannot be negative")
    if min(min_tokens, kv_heads, head_size, block_size) < 1:
        raise ValueError("dense-prefix dimensions must be positive")
    if max_tokens % block_size or min_tokens % block_size:
        raise ValueError("dense-prefix lengths must be block aligned")
    bounded = min(common_prefix_len, max_tokens)
    active_tokens = bounded // block_size * block_size
    if active_tokens < min_tokens:
        active_tokens = 0
    return DensePrefixPlan(
        active_tokens=active_tokens,
        promoted_blocks=active_tokens // block_size,
        persistent_bytes_per_layer=(
            max_tokens * kv_heads * head_size * 2 * 2
        ),
    )


def plan_splits(
    *, batch_size: int, kv_heads: int, max_seq_len: int, sm_count: int,
    min_tokens_per_split: int = 64,
) -> SplitPlan:
    if min(batch_size, kv_heads, max_seq_len, sm_count, min_tokens_per_split) < 1:
        raise ValueError("split-planner inputs must be positive")
    target_ctas = sm_count
    request_heads = batch_size * kv_heads
    length_limit = max(1, max_seq_len // min_tokens_per_split)
    length_splits = 1 << (length_limit.bit_length() - 1)
    # RTX 5090 sweeps show that the split online-softmax decode kernels keep
    # improving after nominal CTA occupancy is saturated: shorter serial scans
    # outweigh the extra partial merge through split-32 at B=1/4/8/16. Let
    # context length cap fragmentation instead of reducing splits with batch.
    limit = min(32, length_splits)
    splits = max(split for split in SUPPORTED_SPLITS if split <= limit)
    return SplitPlan(
        splits=splits,
        active_ctas=request_heads * splits,
        target_ctas=target_ctas,
        tokens_per_split=(max_seq_len + splits - 1) // splits,
    )
