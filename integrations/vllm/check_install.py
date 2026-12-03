#!/usr/bin/env python3
"""Check the exact vLLM 0.20.0 integration seams without importing vLLM."""
from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlparse

from packaging.version import Version

EXPECTED = "0.20.0"
MARKERS = {
    "vllm/config/cache.py": (
        "CacheDType = Literal[",
        "turboquant_4bit_nc",
        "ultravec_k8v4g128_v3",
    ),
    "vllm/utils/torch_utils.py": (
        "STR_DTYPE_TO_TORCH_DTYPE",
        "turboquant_4bit_nc",
        "ultravec_k8v4g128_v3",
    ),
    "vllm/v1/kv_cache_interface.py": ("class TQFullAttentionSpec", "tq_slot_size"),
    "vllm/v1/attention/backends/registry.py": ("TURBOQUANT", "CUSTOM"),
    "vllm/v1/attention/backends/turboquant_attn.py": (
        "class TurboQuantAttentionBackend",
        "get_kv_cache_shape",
    ),
    "vllm/model_executor/layers/attention/attention.py": (
        "get_kv_cache_spec",
        "TQFullAttentionSpec",
    ),
}


def main() -> int:
    try:
        installed = metadata.version("vllm")
        distribution = metadata.distribution("vllm")
    except metadata.PackageNotFoundError:
        print("NOT READY: vLLM is not installed", file=sys.stderr)
        return 2
    if Version(installed).base_version != EXPECTED:
        print(f"NOT READY: expected vLLM {EXPECTED}, found {installed}", file=sys.stderr)
        return 2
    root = Path(distribution.locate_file(""))
    direct_url = distribution.read_text("direct_url.json")
    if direct_url:
        location = urlparse(json.loads(direct_url)["url"])
        candidate = Path(unquote(location.path))
        if (candidate / "vllm").is_dir():
            root = candidate
    errors = []
    for relative, markers in MARKERS.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"missing {relative}")
            continue
        source = path.read_text(encoding="utf-8")
        for marker in markers:
            if marker not in source:
                errors.append(f"{relative} lacks {marker!r}")
    if errors:
        for error in errors:
            print(f"NOT READY: {error}", file=sys.stderr)
        return 2
    print(f"vLLM {installed} compressed-cache seams: PASS (seams present; performance results come from the validated bundles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
