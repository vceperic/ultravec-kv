#!/usr/bin/env python3
"""Regenerate the rank-zero byte-parity entries of the retained `kernel-unified` bundle.

Byte parity of the window-indexed CUDA writers and decoder against the pinned `ultravec`
crate on the rank-zero profiles (M6 and M4, 10,000 seeded random rows each). The retained
bundle also records parity on four protected M4 profiles and the window-table attention
A/B against the state-indexed source in `kernels/ablation/state_table/`; this release has
no build profiles for the four protected profiles and no harness for the A/B, so this
script does not regenerate those entries.
The manifest records every profile's source and build hashes.

Builds and probes run in the vLLM environment (`ULTRAVEC_VLLM_VENV`, the interpreter
the kernel probes target) with the ptxas named by `ULTRAVEC_PTXAS` (drift from the frozen
hash is recorded under `tool_drift`). Every GPU
process other than this one must be idle.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "kernel-unified"
PROFILES = {  # profile -> (probe script, rows)
    "m6": ("probe_r0_d128.py", 10_000),
    "m4": ("probe_r0_d128.py", 10_000),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str | None:
    """None when this tree is not a git checkout (a release tarball): the run then has no
    source revision and cannot be claim evidence, but it still runs and writes its bundle."""
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def gpu_activity() -> tuple[int, int, list[str]]:
    peak, free = 0, 0
    for _ in range(5):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, check=True,
        ).stdout.strip().split(",")
        peak, free = max(peak, int(out[0])), int(out[1])
        time.sleep(1)
    procs = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    ).stdout.splitlines()
    # basename only: a co-resident process's absolute path describes another workload on the host
    # and must not travel in a published bundle.
    return peak, free, [re.sub(r",\s*\S*/([^/,]+),", r", \1,", p)
                        for p in procs if p.strip() and not p.startswith(f"{os.getpid()},")]


def ultravec_crate_revision() -> str:
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    at = lock.index('name = "ultravec"\n')
    return lock[at:].split("source = ", 1)[1].split("\n", 1)[0].strip('"')


COMPUTATION_DIRS = ("src", "scripts", "configs", "integrations", "kernels")
COMPUTATION_PATHS = (*COMPUTATION_DIRS, "Cargo.toml", "Cargo.lock")


def computation_sha256() -> str:
    paths = [
        path
        for directory in COMPUTATION_DIRS
        for path in sorted((ROOT / directory).rglob("*"))
        if path.is_file() and "build" not in path.parts and "__pycache__" not in path.parts
    ]
    return hashlib.sha256(b"\0".join(sha256(p).encode() for p in paths)).hexdigest()


def host_torch() -> str | None:
    """The host interpreter's torch, if any: builds and probes run in ULTRAVEC_VLLM_VENV."""
    try:
        return metadata.version("torch")
    except metadata.PackageNotFoundError:
        return None


def redact(text: str) -> str:
    """Host paths out of the retained logs: the artifact root is recorded as `.` and the vLLM environment as `$ULTRAVEC_VLLM_VENV`."""
    for value, name in ((os.environ.get("ULTRAVEC_VLLM_VENV", ""), "$ULTRAVEC_VLLM_VENV"),
                        (str(ROOT), ".")):
        if value:
            text = text.replace(value, name)
    return text


def run(argv: list[str], log: Path, cwd: Path, env: dict[str, str]) -> None:
    with open(log, "w", encoding="utf-8") as handle:
        handle.write("$ " + redact(" ".join(argv)) + "\n")
        handle.flush()
        completed = subprocess.run(argv, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"{argv[1] if len(argv) > 1 else argv[0]} failed; see {log}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=None,
                    help="bundle directory; default is a fresh scratch directory under "
                         "results/runs. Only a bundle written under results/generated from a "
                         "clean git tree is claim evidence.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="fewer rows into a scratch bundle")
    a = ap.parse_args()
    if a.output is None:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        a.output = ROOT / "results/runs" / f"{EXPERIMENT}-{stamp}"
    if not a.output.resolve().is_relative_to(ROOT):
        raise SystemExit("the bundle must live under the artifact")
    output_rel = a.output.resolve().relative_to(ROOT)
    if a.output.exists():
        raise SystemExit(f"refusing to overwrite {a.output}")
    venv = os.environ.get("ULTRAVEC_VLLM_VENV")
    ptxas = os.environ.get("ULTRAVEC_PTXAS")
    if not (venv and ptxas):
        raise SystemExit("set ULTRAVEC_VLLM_VENV and ULTRAVEC_PTXAS")
    python = str(Path(venv) / "bin/python")
    peak, free, others = gpu_activity()
    if peak or free < 24_000:
        raise SystemExit(f"GPU is busy: peak utilization {peak}%, {free} MiB free; processes: {others}")
    # Dirty means the computation tree: the directories the manifest hashes plus the
    # Cargo files that decide what is built. A retained bundle of another experiment
    # sitting untracked under results/ does not change what this run computes.
    dirty = git("status", "--porcelain", "--", *COMPUTATION_PATHS)
    source_revision = git("rev-parse", "HEAD")
    retained = a.output.resolve().is_relative_to((ROOT / "results/generated").resolve())
    status = ("scratch-quick-run-not-claim-evidence" if a.quick
              else "scratch-run-dirty-tree-not-claim-evidence" if dirty
              else "scratch-run-no-source-revision-not-claim-evidence" if source_revision is None
              else "scratch-run-outside-results-generated" if not retained
              else "validated-clean-evidence")
    rows_scale = 0.1 if a.quick else 1.0

    logs = a.output / "logs"
    logs.mkdir(parents=True)
    env = dict(os.environ, ULTRAVEC_PTXAS=ptxas)
    kernels = ROOT / "kernels"
    frozen_tools = {
        name: record["sha256"]
        for name, record in tomllib.loads(
            (ROOT / "configs/environment-5090.toml").read_text(encoding="utf-8")
        )["tool"].items()
    }

    # Build every profile from the current source tree and probe byte parity.
    parity: dict[str, dict] = {}
    build_manifests: dict[str, dict] = {}
    for profile, (probe, rows) in PROFILES.items():
        rows = max(100, int(rows * rows_scale))
        run([python, "build.py", "--profile", profile, "--allow-tool-drift"], logs / f"build-{profile}.txt", kernels, env)
        manifest_name = "manifest.json" if profile == "m6" else f"manifest-{profile}.json"
        build_manifests[profile] = json.loads((kernels / "build" / manifest_name).read_text(encoding="utf-8"))
        report = a.output / f"probe-{profile}.json"
        run([python, probe, "--profile", profile, "--rows", str(rows), "--seed", str(a.seed), "--output", str(report.resolve())],
            logs / f"probe-{profile}.txt", kernels, env)
        probe_json = json.loads(report.read_text(encoding="utf-8"))
        parity[profile] = {
            "rows": rows,
            "byte_mismatches": probe_json["byte_mismatches"],
            "decode_max_abs": probe_json["decode_max_abs"],
            "paged_slot_mismatches": probe_json.get("paged_slot_mismatches", 0),
        }
        if parity[profile]["byte_mismatches"] or parity[profile]["decode_max_abs"] != 0.0:
            raise RuntimeError(f"{profile}: not byte exact ({parity[profile]})")

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    ).stdout.strip()
    site = subprocess.run([python, "-c", "import torch,sys;print(torch.__version__)"], text=True, capture_output=True, check=True).stdout.strip()
    manifest = {
        "schema_version": 1,
        "status": status,
        "experiment": EXPERIMENT,
        "command": ["python3", "scripts/run_kernel_unified_5090.py", "--output", str(output_rel), "--seed", str(a.seed)],
        "seed": a.seed,
        "date_utc": dt.datetime.now(dt.UTC).isoformat(),
        "source_revision": source_revision,
        "source_dirty": bool(dirty),
        "computation_sha256": computation_sha256(),
        "calibration_sha256": hashlib.sha256(b"").hexdigest(),
        "ultravec_crate": ultravec_crate_revision(),
        "model_revisions": {"synthetic": "seeded random rows; no model"},
        "dataset_revisions": {"synthetic": "seeded random rows; no dataset"},
        "hardware": {"nvidia_smi": gpu, "co_resident_gpu_processes_at_start": others, "gpu_free_mib_at_start": free},
        "environment": {"kernel_python_torch": site, "host_python": sys.version.split()[0],
                        "torch": host_torch()},
        "toolchain": {profile: m.get("toolchain", m) for profile, m in build_manifests.items()},
        "result_files": {p.name: sha256(p) for p in sorted(a.output.glob("*.json")) if p.name != "manifest.json"},
        "validation": {
            "byte_parity": parity,
        },
        # --allow-tool-drift is passed to every build above, so the PTX this bundle
        # validates may come from a compiler whose hash is not the frozen one. Record which
        # tools actually drifted rather than leaving it implicit in the build manifests.
        "tool_drift": {
            profile: sorted(
                name for name, digest in (manifest_.get("tool_sha256") or {}).items()
                if digest != (frozen_tools.get(name) or digest)
            )
            for profile, manifest_ in build_manifests.items()
        },
        "limitations": [
            "built with --allow-tool-drift: any tool listed under tool_drift is not the hash frozen in configs/environment-5090.toml",
            "RTX 5090 only; rank-zero profiles",
            "byte parity is over seeded random rows, not model activations",
        ],
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for log in logs.iterdir():
        log.write_text(redact(log.read_text(encoding="utf-8")), encoding="utf-8")
    (a.output / "stdout.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.iterdir())), encoding="utf-8")
    print(f"bundle written: {a.output} status={status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
