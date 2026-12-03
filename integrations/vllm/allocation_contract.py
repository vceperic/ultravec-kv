#!/usr/bin/env python3
"""Pure-Python vLLM packed-cache allocation contract.

This module deliberately does not import vLLM or torch. It lets CPU checks
prove that an integration's packed tensor shape is priced identically to the
normative Rust ledger before any CUDA backend is loaded.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("value must be non-negative and alignment a positive power of two")
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class PackedCacheShape:
    num_blocks: int
    block_size: int
    num_kv_heads: int
    logical_slot_bytes: int
    physical_page_bytes: int

    @property
    def tensor_shape(self) -> tuple[int, int, int]:
        # One byte-strided subpage per KV head. Padding belongs to the subpage,
        # not every row. Kernels derive row addresses from the page layout:
        # slot-strided for the trellis record, separate scale, K and V planes for
        # K8V4 pages.
        return (
            self.num_blocks,
            self.num_kv_heads,
            self.physical_page_bytes,
        )

    @property
    def allocated_bytes(self) -> int:
        return self.num_blocks * self.num_kv_heads * self.physical_page_bytes


def shape_from_report(report: dict, block_size: int, num_kv_heads: int, tokens: int) -> PackedCacheShape:
    blocks = (tokens + block_size - 1) // block_size
    return PackedCacheShape(
        num_blocks=blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        logical_slot_bytes=int(report["logical_slot_bytes"]),
        physical_page_bytes=int(report["physical_page_bytes"]),
    )


def rust_report(config: Path, tokens: int) -> dict:
    completed = subprocess.run(
        ["cargo", "run", "--quiet", "--locked", "--offline", "--", "layout", str(config), str(tokens)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(completed.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("tokens", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = rust_report(args.config, args.tokens)
    shape = shape_from_report(report, config["page_tokens"], config["kv_heads"], args.tokens)
    code_bytes = shape.allocated_bytes * config["layers"]
    expected = report["serialized_code_bytes"] + report["page_padding_bytes"]
    if code_bytes != expected:
        raise RuntimeError(f"allocation mismatch: Python={code_bytes}, Rust={expected}")
    print(json.dumps({"tensor_shape_per_layer": shape.tensor_shape, "code_bytes": code_bytes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
