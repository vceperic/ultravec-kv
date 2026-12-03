#!/usr/bin/env python3
"""Import and accounting check for the version-pinned OOT vLLM plugin."""
from __future__ import annotations

from importlib import metadata
from pathlib import Path
import sys
from types import SimpleNamespace

from packaging.version import Version
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    if Version(metadata.version("vllm")).base_version != "0.20.0":
        raise SystemExit("UltraVec-KV plugin is pinned to vLLM 0.20.0")
    from ultravec_vllm import UltraVecAttentionBackend, register
    from ultravec_vllm.backend import CACHE_DTYPE, PAGE_BYTES, SLOT_BYTES
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    register()
    if AttentionBackendEnum.CUSTOM.get_class() is not UltraVecAttentionBackend:
        raise RuntimeError("CUSTOM backend registration failed")
    if UltraVecAttentionBackend.get_name() != "CUSTOM":
        raise RuntimeError("OOT backend must preserve the CUSTOM registry key")
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        spec_manager_map,
    )
    from ultravec_vllm.plugin import UltraVecFullAttentionSpec

    if spec_manager_map.get(UltraVecFullAttentionSpec) is not FullAttentionManager:
        raise RuntimeError("UltraVec full-attention cache manager registration failed")
    shape = UltraVecAttentionBackend.get_kv_cache_shape(7, 16, 4, 128)
    if shape != (7, 4, PAGE_BYTES):
        raise RuntimeError(f"unexpected cache shape: {shape}")
    fake = SimpleNamespace(
        kv_cache_dtype=CACHE_DTYPE,
        sliding_window=None,
        attn_type=AttentionType.DECODER,
        num_kv_heads=4,
        head_size=128,
        head_size_v=128,
        kv_cache_torch_dtype=torch.uint8,
    )
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=16))
    spec = Attention.get_kv_cache_spec(fake, config)
    if spec.real_page_size_bytes != 16 * 4 * SLOT_BYTES:
        raise RuntimeError(f"packed-page accounting mismatch: {spec.real_page_size_bytes}")
    print(
        "UltraVec-KV vLLM plugin: PASS "
        f"(CUSTOM registry, {SLOT_BYTES}-byte slot, {CACHE_DTYPE})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
