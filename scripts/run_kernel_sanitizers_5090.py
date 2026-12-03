#!/usr/bin/env python3
"""Produce the retained bundle for the window-indexed trellis kernels under the CUDA sanitizers.

Builds the rank-zero trellis profiles (M6 and M4) and runs the byte-parity probe
(`kernels/probe_r0_d128.py`: contiguous and paged writes against the Rust serializer,
the row decoder, and the scalar and split-K attention kernels) under compute-sanitizer's
memcheck, racecheck, synccheck and initcheck. A case passes when the tool reports no error
or hazard, the process exits cleanly and the probe's own byte-parity checks hold.

Builds and probes run in the vLLM environment (`ULTRAVEC_VLLM_VENV`) with the ptxas and
compute-sanitizer given by `ULTRAVEC_PTXAS` and `ULTRAVEC_COMPUTE_SANITIZER`; the CUDA
headers clang compiles against come from `ULTRAVEC_CUDA_PATH` (default the frozen 12.8).
Every GPU process other than this one must be idle.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_kernel_unified_5090 import (  # noqa: E402  (shared provenance helpers)
    COMPUTATION_PATHS, computation_sha256, git, gpu_activity, sha256, ultravec_crate_revision,
)

EXPERIMENT = "kernel-sanitizers"
PROFILES = ("m6", "m4")
TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
ROWS = 256
ATTENTION_TOKENS = 257


def clean(tool: str, output: str) -> bool:
    if tool == "racecheck":
        return "RACECHECK SUMMARY: 0 hazards" in output
    return "ERROR SUMMARY: 0 errors" in output


def summary_line(tool: str, output: str) -> str:
    key = "RACECHECK SUMMARY" if tool == "racecheck" else "ERROR SUMMARY"
    return next((line.strip("= ").strip() for line in output.splitlines() if key in line), "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=None,
                    help="bundle directory; default is a fresh scratch directory under results/runs. Only a "
                         "bundle written under results/generated from a clean git tree is claim evidence.")
    ap.add_argument("--seed", type=int, default=42)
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
    sanitizer = os.environ.get("ULTRAVEC_COMPUTE_SANITIZER")
    if not (venv and ptxas and sanitizer):
        raise SystemExit("set ULTRAVEC_VLLM_VENV, ULTRAVEC_PTXAS and ULTRAVEC_COMPUTE_SANITIZER")
    python = str(Path(venv) / "bin/python")
    peak, free, others = gpu_activity()
    if peak or free < 24_000:
        raise SystemExit(f"GPU is busy: peak utilization {peak}%, {free} MiB free; processes: {others}")
    dirty = git("status", "--porcelain", "--", *COMPUTATION_PATHS)
    source_revision = git("rev-parse", "HEAD")
    retained = a.output.resolve().is_relative_to((ROOT / "results/generated").resolve())
    status = ("scratch-run-dirty-tree-not-claim-evidence" if dirty
              else "scratch-run-no-source-revision-not-claim-evidence" if source_revision is None
              else "scratch-run-outside-results-generated" if not retained
              else "validated-clean-evidence")

    def redact(text: str) -> str:
        for value, name in ((venv, "$ULTRAVEC_VLLM_VENV"), (sanitizer, "$ULTRAVEC_COMPUTE_SANITIZER"),
                            (str(ROOT), ".")):
            text = text.replace(value, name)
        return text

    logs = a.output / "logs"
    logs.mkdir(parents=True)
    env = dict(os.environ, ULTRAVEC_PTXAS=ptxas)
    kernels = ROOT / "kernels"
    frozen_tools = {name: record["sha256"] for name, record in
                    tomllib.loads((ROOT / "configs/environment-5090.toml").read_text(encoding="utf-8"))["tool"].items()}
    build_manifests: dict[str, dict] = {}
    cases: dict[str, dict] = {}
    for profile in PROFILES:
        build_log = logs / f"build-{profile}.txt"
        with open(build_log, "w", encoding="utf-8") as handle:
            done = subprocess.run([python, "build.py", "--profile", profile, "--allow-tool-drift"], cwd=kernels,
                                  env=env, stdout=handle, stderr=subprocess.STDOUT)
        if done.returncode:
            raise RuntimeError(f"build {profile} failed; see {build_log}")
        manifest_name = "manifest.json" if profile == "m6" else f"manifest-{profile}.json"
        build_manifests[profile] = json.loads((kernels / "build" / manifest_name).read_text(encoding="utf-8"))
        for tool in TOOLS:
            key = f"{profile}-{tool}"
            report = a.output / f"probe-{key}.json"
            command = [sanitizer, "--tool", tool, "--error-exitcode", "97", python, "probe_r0_d128.py",
                       "--profile", profile, "--rows", str(ROWS), "--attention-tokens", str(ATTENTION_TOKENS),
                       "--seed", str(a.seed), "--output", str(report.resolve())]
            print(f"== {key}", flush=True)
            done = subprocess.run(command, cwd=kernels, env=env, text=True, capture_output=True)
            output = done.stdout + done.stderr
            (logs / f"{key}.txt").write_text(redact("$ " + " ".join(command) + "\n" + output), encoding="utf-8")
            probe = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
            case = {
                "tool": tool, "profile": profile, "exit_code": done.returncode,
                "sanitizer_clean": clean(tool, output), "summary": summary_line(tool, output),
                "byte_mismatches": probe.get("byte_mismatches"), "decode_max_abs": probe.get("decode_max_abs"),
                "paged_slot_mismatches": probe.get("paged_slot_mismatches"),
            }
            case["passed"] = bool(done.returncode == 0 and case["sanitizer_clean"] and probe
                                  and probe.get("byte_mismatches") == 0 and probe.get("decode_max_abs") == 0.0)
            cases[key] = case
            if not case["passed"]:
                raise RuntimeError(f"{key} did not pass ({case}); see {logs / (key + '.txt')}")

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
                          "--format=csv,noheader"], text=True, capture_output=True, check=True).stdout.strip()
    version = subprocess.run([sanitizer, "--version"], text=True, capture_output=True, check=True).stdout.strip().splitlines()[-1]
    site = subprocess.run([python, "-c", "import torch;print(torch.__version__)"], text=True,
                          capture_output=True, check=True).stdout.strip()
    manifest = {
        "schema_version": 1,
        "status": status,
        "experiment": EXPERIMENT,
        "command": ["python3", "scripts/run_kernel_sanitizers_5090.py", "--output", str(output_rel), "--seed", str(a.seed)],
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
        "environment": {"kernel_python_torch": site, "compute_sanitizer": version,
                        "cuda_path": os.environ.get("ULTRAVEC_CUDA_PATH", "/usr/local/cuda-12.8")},
        "toolchain": {profile: m.get("toolchain", m) for profile, m in build_manifests.items()},
        "tool_drift": {profile: sorted(name for name, digest in (m.get("tool_sha256") or {}).items()
                                       if digest != (frozen_tools.get(name) or digest))
                       for profile, m in build_manifests.items()},
        "result_files": {p.name: sha256(p) for p in sorted(a.output.glob("*.json")) if p.name != "manifest.json"},
        "validation": {"rows": ROWS, "attention_tokens": ATTENTION_TOKENS, "cases": cases,
                       "all_cases_pass": all(case["passed"] for case in cases.values())},
        "limitations": [
            "rank-zero trellis profiles (M6 and M4) at the two-bit value rate; the four-bit T4 page has no kernel in this release",
            "built with --allow-tool-drift: any build tool (clang, llc, ptxas) listed under tool_drift is not the hash frozen in configs/environment-5090.toml; compute-sanitizer is recorded by its version (environment.compute_sanitizer)",
            "seeded random rows on one RTX 5090",
        ],
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.output / "stdout.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.iterdir())),
                                         encoding="utf-8")
    print(f"bundle written: {a.output} status={status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
