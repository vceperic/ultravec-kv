"""Register UltraVec and expose its exact packed-page cache specification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.kv_cache_interface import FullAttentionSpec

from .backend import CACHE_DTYPE, SLOT_BYTES


_REGISTERED = False
_H128_LOADER_PATCHED = False


@dataclass(frozen=True, kw_only=True)
class UltraVecFullAttentionSpec(FullAttentionSpec):
    """Full attention whose physical page is the selected K8V4 byte layout."""

    @property
    def real_page_size_bytes(self) -> int:
        return self.block_size * self.num_kv_heads * SLOT_BYTES


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    register_backend(
        AttentionBackendEnum.CUSTOM,
        "ultravec_vllm.backend.UltraVecAttentionBackend",
    )

    if CACHE_DTYPE in (
        "ultravec_k8v4h128_v5",
        "ultravec_k8v4h128s8_v8",
        "ultravec_k8v4h128s8i5_v10",
    ):
        _install_h128_loader_hook()

    # vLLM 0.20 dispatches cache managers by exact spec type rather than
    # isinstance(). OOT full-attention layouts therefore have to register
    # their physical spec with the ordinary full-attention block manager.
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        spec_manager_map,
    )

    spec_manager_map[UltraVecFullAttentionSpec] = FullAttentionManager

    from vllm.model_executor.layers.attention.attention import Attention
    import vllm.model_executor.layers.attention.attention as attention_module

    original_selector = attention_module.get_attn_backend

    def get_attn_backend(
        head_size: int,
        dtype: Any,
        kv_cache_dtype: str | None,
        *args: Any,
        **kwargs: Any,
    ):
        # Select UltraVec only for its explicit physical dtype. Layers changed
        # back to native dtype by --kv-cache-dtype-skip-layers therefore use
        # vLLM's ordinary BF16 backend and cache shape.
        if kv_cache_dtype == CACHE_DTYPE:
            from .backend import UltraVecAttentionBackend

            return UltraVecAttentionBackend
        return original_selector(
            head_size, dtype, kv_cache_dtype, *args, **kwargs
        )

    attention_module.get_attn_backend = get_attn_backend

    original = Attention.get_kv_cache_spec

    def get_kv_cache_spec(self: Any, vllm_config: Any):
        if self.kv_cache_dtype != CACHE_DTYPE:
            return original(self, vllm_config)
        if self.sliding_window is not None:
            raise ValueError("UltraVec-KV does not support sliding-window cache specs")
        block_size = vllm_config.cache_config.block_size
        if block_size != 16:
            raise ValueError("UltraVec-KV requires --block-size=16")
        return UltraVecFullAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=self.head_size_v,
            dtype=self.kv_cache_torch_dtype,
        )

    Attention.get_kv_cache_spec = get_kv_cache_spec
    _REGISTERED = True


def _install_h128_loader_hook() -> None:
    """Fold H128 once, after BF16 load and before graph compilation."""
    global _H128_LOADER_PATCHED
    if _H128_LOADER_PATCHED:
        return
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from .h128_weights import fold_model_h128

    original_load_model = DefaultModelLoader.load_model

    def load_model(self: Any, vllm_config: Any, model_config: Any, prefix: str = ""):
        model = original_load_model(self, vllm_config, model_config, prefix)
        if vllm_config.cache_config.cache_dtype != CACHE_DTYPE:
            return model
        layers = fold_model_h128(
            model,
            tensor_parallel_size=vllm_config.parallel_config.tensor_parallel_size,
            cache_dtype=CACHE_DTYPE,
        )
        print(
            "ULTRAVEC_KV_H128_FOLD "
            f"version=normalized_sylvester_h128_v1 layers={layers}",
            flush=True,
        )
        return model

    DefaultModelLoader.load_model = load_model
    _H128_LOADER_PATCHED = True
