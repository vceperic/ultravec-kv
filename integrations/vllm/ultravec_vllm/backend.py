"""Native vLLM 0.20 backend for byte-exact UltraVec K8V4 pages."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import ClassVar

import torch

from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from .runtime import Runtime


VALUE_GROUP_SIZE = int(os.environ.get("ULTRAVEC_KV_VALUE_GROUP_SIZE", "128"))
if VALUE_GROUP_SIZE not in (16, 128):
    raise ValueError("ULTRAVEC_KV_VALUE_GROUP_SIZE must be 16 or 128")
TRANSFORM = os.environ.get("ULTRAVEC_KV_TRANSFORM", "none")
if TRANSFORM not in (
    "none", "h128", "h128k", "sh128k", "h128s8", "h128s8i5"
):
    raise ValueError(
        "ULTRAVEC_KV_TRANSFORM must be none, h128, h128k, sh128k, "
        "h128s8, or h128s8i5"
    )
if TRANSFORM in (
    "h128", "h128k", "sh128k", "h128s8", "h128s8i5"
) and VALUE_GROUP_SIZE != 128:
    raise ValueError("H128 layouts require G128 and cannot use G16")
CACHE_DTYPE = (
    "ultravec_k8v4h128s8i5_v10"
    if TRANSFORM == "h128s8i5"
    else "ultravec_k8v4h128s8_v8"
    if TRANSFORM == "h128s8"
    else "ultravec_k8v4sh128k_v7"
    if TRANSFORM == "sh128k"
    else "ultravec_k8v4h128k_v6"
    if TRANSFORM == "h128k"
    else "ultravec_k8v4h128_v5"
    if TRANSFORM == "h128"
    else (
        "ultravec_k8v4g16_v4"
        if VALUE_GROUP_SIZE == 16
        else "ultravec_k8v4g128_v3"
    )
)
PAGE_BYTES = (
    3232
    if TRANSFORM == "h128s8i5"
    else 3392
    if VALUE_GROUP_SIZE == 16 or TRANSFORM == "h128s8"
    else 3136
)
SLOT_BYTES = PAGE_BYTES // 16
BLOCK_SIZE = 16


@dataclass
class UltraVecMetadata(AttentionMetadata):
    """Scheduler metadata with explicit CPU mirrors for prefill dispatch."""

    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    num_actual_tokens: int = 0
    max_query_len: int = 0
    max_seq_len: int = 0
    is_prefill: bool = False
    num_decodes: int = 0
    num_decode_tokens: int = 0
    common_prefix_len: int = 0
    common_prefix_len_tensor: torch.Tensor | None = None


class UltraVecMetadataBuilder(AttentionMetadataBuilder[UltraVecMetadata]):
    """Split reordered decode/prefill batches without device synchronization."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_BATCH
    )

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)
        self._pending_common_prefix_len = 0
        self._common_prefix_len_tensor = torch.zeros(
            1, dtype=torch.int32, device=device
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> UltraVecMetadata:
        metadata = self.build(0, common_attn_metadata)
        metadata.seq_lens.fill_(1)
        return metadata

    def build(
        self,
        common_prefix_len,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> UltraVecMetadata:
        del fast_build
        cam = common_attn_metadata
        graph_prefix_len = self._pending_common_prefix_len
        self._pending_common_prefix_len = 0
        self._common_prefix_len_tensor.fill_(graph_prefix_len)
        assert self.reorder_batch_threshold is not None
        assert cam.seq_lens_cpu_upper_bound is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        return UltraVecMetadata(
            seq_lens=cam.seq_lens,
            seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=cam.max_query_len > 1,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            common_prefix_len=graph_prefix_len,
            common_prefix_len_tensor=self._common_prefix_len_tensor,
        )

    def use_cascade_attention(
        self,
        common_prefix_len,
        query_lens,
        num_query_heads,
        num_kv_heads,
        use_alibi,
        use_sliding_window,
        use_local_attention,
        num_sms,
        dcp_world_size,
    ) -> bool:
        del num_query_heads, num_kv_heads, num_sms
        safe_shared_prefix = bool(
            common_prefix_len >= 4096
            and not use_alibi
            and not use_sliding_window
            and not use_local_attention
            and dcp_world_size == 1
        )
        # Returning true makes vLLM leave the full-model CUDA graph. Preserve
        # the scheduler's correctness-checked value in a graph-stable device
        # scalar instead; the captured UltraVec graph dispatches on it.
        self._pending_common_prefix_len = (
            common_prefix_len if safe_shared_prefix else 0
        )
        return False


class UltraVecAttentionBackend(AttentionBackend):
    accept_output_buffer = True
    forward_includes_kv_cache_update = False
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [CACHE_DTYPE]  # type: ignore[list-item]

    @staticmethod
    def get_name() -> str:
        # OOT backends live in vLLM's single CUSTOM registry slot. Attention
        # indexes that registry by this value during layer construction.
        return "CUSTOM"

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [BLOCK_SIZE]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == CACHE_DTYPE

    @staticmethod
    def get_impl_cls() -> type["UltraVecAttentionImpl"]:
        return UltraVecAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[UltraVecMetadataBuilder]:
        return UltraVecMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = CACHE_DTYPE,
    ) -> tuple[int, ...]:
        if block_size != BLOCK_SIZE or head_size != 128:
            raise ValueError("UltraVec-KV requires block=16 and head_dim=128")
        if cache_dtype_str != CACHE_DTYPE:
            raise ValueError(f"unsupported UltraVec cache dtype: {cache_dtype_str}")
        # The source patch maps the versioned K8V4 dtype to torch.uint8, so this tensor
        # is exactly the byte-addressed CUDA layout used by the kernel.
        return (num_blocks, num_kv_heads, PAGE_BYTES)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        return (0, 1, 2) if not include_num_layers_dimension else (1, 2, 3, 0)


class UltraVecAttentionImpl(AttentionImpl[UltraVecMetadata]):
    supports_quant_query_input = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs: object,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.kv_cache_dtype = kv_cache_dtype
        if head_size != 128 or num_heads % self.num_kv_heads:
            raise ValueError("UltraVec-KV requires d=128 and integral GQA groups")
        if num_heads // self.num_kv_heads not in (4, 5, 7):
            raise ValueError("UltraVec-KV supports GQA groups 4, 5, and 7")
        if kv_cache_dtype != CACHE_DTYPE:
            raise ValueError(f"UltraVec-KV requires --kv-cache-dtype={CACHE_DTYPE}")
        if sliding_window is not None:
            raise ValueError("sliding-window attention is unsupported")
        if alibi_slopes is not None or logits_soft_cap is not None:
            raise ValueError("ALiBi and logit soft caps are unsupported")
        if attn_type != AttentionType.DECODER:
            raise ValueError("decoder self-attention only")
        config = get_current_vllm_config()
        max_batch_size = config.scheduler_config.max_num_seqs
        max_model_len = config.model_config.max_model_len
        self.runtime = Runtime.shared(
            num_heads,
            self.num_kv_heads,
            max_batch_size,
            max_model_len,
            scale,
            "k8v4h128s8i5"
            if TRANSFORM == "h128s8i5"
            else "k8v4h128s8"
            if TRANSFORM == "h128s8"
            else "k8v4sh128k"
            if TRANSFORM == "sh128k"
            else "k8v4h128k"
            if TRANSFORM == "h128k"
            else "k8v4h128" if TRANSFORM == "h128"
            else "k8v4g16" if VALUE_GROUP_SIZE == 16 else "k8v4",
        )
        dense_prefix_tokens = int(
            os.environ.get("ULTRAVEC_KV_DENSE_PREFIX_TOKENS", "0")
        )
        dense_prefix_min_tokens = int(
            os.environ.get("ULTRAVEC_KV_DENSE_PREFIX_MIN_TOKENS", "4096")
        )
        self.dense_prefix = self.runtime.create_dense_prefix_cache(
            dense_prefix_tokens, dense_prefix_min_tokens
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        tokens = slot_mapping.shape[0]
        if tokens == 0:
            return
        k = key[:tokens].view(tokens, self.num_kv_heads, 128)
        v = value[:tokens].view(tokens, self.num_kv_heads, 128)
        self.runtime.store(
            k, v, kv_cache, slot_mapping, dense_prefix=self.dense_prefix
        )

    def _prefill_requests(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: UltraVecMetadata,
        output: torch.Tensor,
    ) -> None:
        # Initial chunks retain raw BF16 K/V. Continuations are materialized
        # into bounded packed scratch and submitted to FA2 in batches.
        self.runtime.prefill(
            query,
            key,
            value,
            kv_cache,
            metadata.block_table,
            metadata.query_start_loc,
            metadata.query_start_loc_cpu,
            metadata.seq_lens,
            metadata.seq_lens_cpu,
            output,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: UltraVecMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None or attn_metadata.num_actual_tokens == 0:
            return output.zero_()
        tokens = attn_metadata.num_actual_tokens
        q = query[:tokens].view(tokens, self.num_heads, 128)
        result = output[:tokens].view(tokens, self.num_heads, 128)
        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens
        if num_decodes:
            self.runtime.attention(
                q[:num_decode_tokens],
                kv_cache,
                attn_metadata.block_table[:num_decodes],
                attn_metadata.seq_lens[:num_decodes],
                result[:num_decode_tokens],
                max_seq_len_override=attn_metadata.max_seq_len,
                shared_prefix_len_override=attn_metadata.common_prefix_len,
                shared_prefix_len_tensor_override=(
                    attn_metadata.common_prefix_len_tensor
                ),
                dense_prefix=self.dense_prefix,
            )
        if num_decode_tokens < tokens:
            prefill_starts = (
                attn_metadata.query_start_loc[num_decodes:] - num_decode_tokens
            )
            prefill_starts_cpu = (
                attn_metadata.query_start_loc_cpu[num_decodes:]
                - num_decode_tokens
            )
            prefill_meta = UltraVecMetadata(
                seq_lens=attn_metadata.seq_lens[num_decodes:],
                seq_lens_cpu=attn_metadata.seq_lens_cpu[num_decodes:],
                slot_mapping=attn_metadata.slot_mapping[num_decode_tokens:tokens],
                block_table=attn_metadata.block_table[num_decodes:],
                query_start_loc=prefill_starts,
                query_start_loc_cpu=prefill_starts_cpu,
                num_actual_tokens=tokens - num_decode_tokens,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=attn_metadata.max_seq_len,
                is_prefill=True,
                common_prefix_len=attn_metadata.common_prefix_len,
            )
            self._prefill_requests(
                q[num_decode_tokens:],
                key[num_decode_tokens:tokens].view(
                    tokens - num_decode_tokens, self.num_kv_heads, 128
                ),
                value[num_decode_tokens:tokens].view(
                    tokens - num_decode_tokens, self.num_kv_heads, 128
                ),
                kv_cache,
                prefill_meta,
                result[num_decode_tokens:],
            )
        return output
