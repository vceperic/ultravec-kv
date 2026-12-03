"""UltraVec-KV vLLM plugin with lazy native-vLLM imports."""
from __future__ import annotations

from typing import Any

__all__ = ["UltraVecAttentionBackend", "register"]


def __getattr__(name: str) -> Any:
    if name == "UltraVecAttentionBackend":
        from .backend import UltraVecAttentionBackend

        return UltraVecAttentionBackend
    if name == "register":
        from .plugin import register

        return register
    raise AttributeError(name)
