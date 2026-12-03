#!/usr/bin/env python3
"""Report pinned-ptxas register, spill, barrier, and shared-memory usage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import build


ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
STACK = re.compile(
    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
)
RESOURCES = re.compile(
    r"Used (\d+) registers, used (\d+) barriers, (\d+) bytes smem"
)
RESOURCES_NO_SMEM = re.compile(r"Used (\d+) registers, used (\d+) barriers$")
LOCAL = re.compile(
    r"Used (\d+) registers, used (\d+) barriers, (\d+) bytes cumulative stack size"
)
LOCAL_NO_BARRIER = re.compile(
    r"Used (\d+) registers, (\d+) bytes cumulative stack size"
)


def parse(stderr: str) -> dict[str, dict[str, int | str]]:
    records: dict[str, dict[str, int | str]] = {}
    current: str | None = None
    for line in stderr.splitlines():
        if match := ENTRY.search(line):
            current = match.group(1)
            records[current] = {"target": match.group(2)}
            continue
        if current is None:
            continue
        if match := STACK.search(line):
            records[current].update({
                "stack_frame_bytes": int(match.group(1)),
                "spill_store_bytes": int(match.group(2)),
                "spill_load_bytes": int(match.group(3)),
            })
            continue
        if match := RESOURCES.search(line):
            records[current].update({
                "registers_per_thread": int(match.group(1)),
                "barriers": int(match.group(2)),
                "static_shared_memory_bytes": int(match.group(3)),
            })
            continue
        if match := RESOURCES_NO_SMEM.search(line):
            records[current].update({
                "registers_per_thread": int(match.group(1)),
                "barriers": int(match.group(2)),
                "static_shared_memory_bytes": 0,
            })
            continue
        if match := LOCAL.search(line):
            records[current].update({
                "registers_per_thread": int(match.group(1)),
                "barriers": int(match.group(2)),
                "static_shared_memory_bytes": 0,
                "cumulative_stack_bytes": int(match.group(3)),
            })
            continue
        if match := LOCAL_NO_BARRIER.search(line):
            records[current].update({
                "registers_per_thread": int(match.group(1)),
                "barriers": 0,
                "static_shared_memory_bytes": 0,
                "cumulative_stack_bytes": int(match.group(2)),
            })
    incomplete = [name for name, record in records.items() if "registers_per_thread" not in record]
    if incomplete:
        raise RuntimeError(f"ptxas resource output was incomplete for: {incomplete}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ptx",
        type=Path,
        default=build.BUILD / "ultravec_r0_d128_sm_120.ptx",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--allow-tool-drift", action="store_true",
        help="report with current tools while still recording their hashes",
    )
    args = parser.parse_args()
    if not args.ptx.is_file():
        parser.error(f"PTX is missing: {args.ptx}")
    tool = build.tools(allow_tool_drift=args.allow_tool_drift)["ptxas"]
    with tempfile.TemporaryDirectory(prefix="ultravec-kv-resources-") as directory:
        cubin = Path(directory) / "probe.cubin"
        completed = subprocess.run(
            [str(tool), "-v", "-arch=sm_120", str(args.ptx), "-o", str(cubin)],
            text=True,
            capture_output=True,
            check=True,
        )
    report = {
        "schema_version": 1,
        "target": "sm_120",
        "ptx_sha256": build.sha256(args.ptx),
        "ptxas_sha256": build.sha256(tool),
        "kernels": dict(sorted(parse(completed.stderr).items())),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
