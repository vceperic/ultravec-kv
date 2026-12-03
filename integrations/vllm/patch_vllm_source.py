#!/usr/bin/env python3
"""Apply the minimal vLLM 0.20 source seam for versioned UltraVec layouts.

The plugin owns attention, metadata, page accounting, and CUDA execution. The
upstream source patch only teaches vLLM's validated cache-dtype surface that
the explicit UltraVec dtypes exist and are physically byte-addressed.
"""
from __future__ import annotations

import argparse
from pathlib import Path


CACHE_DTYPE = "ultravec_k8v4g128_v3"
CACHE_DTYPE_G16 = "ultravec_k8v4g16_v4"
CACHE_DTYPE_H128 = "ultravec_k8v4h128_v5"
CACHE_DTYPE_H128K = "ultravec_k8v4h128k_v6"
CACHE_DTYPE_SH128K = "ultravec_k8v4sh128k_v7"
CACHE_DTYPE_H128S8 = "ultravec_k8v4h128s8_v8"
CACHE_DTYPE_H128S8I5 = "ultravec_k8v4h128s8i5_v10"
CACHE_DTYPES = (
    CACHE_DTYPE, CACHE_DTYPE_G16, CACHE_DTYPE_H128, CACHE_DTYPE_H128K,
    CACHE_DTYPE_SH128K, CACHE_DTYPE_H128S8, CACHE_DTYPE_H128S8I5,
)
# Each seam file lists cache dtypes one per line; the UltraVec entries follow
# the TurboQuant anchor in that file's format.
LINE_FORMATS = {
    "vllm/config/cache.py": '    "{}",\n',
    "vllm/utils/torch_utils.py": '    "{}": torch.uint8,\n',
}
ANCHOR = "turboquant_3bit_nc"
ENTRIES = {
    relative: tuple(line.format(dtype) for dtype in CACHE_DTYPES)
    for relative, line in LINE_FORMATS.items()
}
PATCHES = {
    relative: (line.format(ANCHOR), line.format(ANCHOR) + "".join(ENTRIES[relative]))
    for relative, line in LINE_FORMATS.items()
}


def patch_source(root: Path, *, check_only: bool) -> list[str]:
    states: list[str] = []
    for relative, (before, after) in PATCHES.items():
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"vLLM 0.20 source seam is missing: {relative}")
        source = path.read_text(encoding="utf-8")
        present = [entry for entry in ENTRIES[relative] if entry in source]
        if len(present) == len(ENTRIES[relative]):
            # Every UltraVec dtype is registered; other dtype strings may sit
            # around them, and the seam is not added twice.
            states.append(f"patched:{relative}")
            continue
        if present:
            raise RuntimeError(
                f"{relative} registers only some UltraVec dtypes; "
                "apply the seam to an unpatched vLLM 0.20 tree"
            )
        if before not in source:
            raise RuntimeError(f"vLLM 0.20 source seam changed: {relative}")
        if check_only:
            states.append(f"applicable:{relative}")
            continue
        path.write_text(source.replace(before, after, 1), encoding="utf-8")
        states.append(f"patched:{relative}")
    return states


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="verify the seam without writing"
    )
    args = parser.parse_args()
    for state in patch_source(args.source.resolve(), check_only=args.check):
        print(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
