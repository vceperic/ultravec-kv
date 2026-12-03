#!/usr/bin/env python3
"""Produce the `codec-diag` bundles: direction-error ladders and Gaussianity
statistics on real post-RoPE K/V rows of the quality-protocol models
(scripts/kv_codec_diag.py; `--models` selects a subset), with the manifest fields
scripts/validate_claims.py checks. The retained `codec-diag` and `codec-diag-llama` bundles
carry every arm except `v4hg16`, which `codec-diag-g16-rotated` adds.

The bundle is claim evidence only from a clean tree; the GPU must be idle.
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
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "codec-diag"
PYTHON = os.environ.get("ULTRAVEC_PYTHON", sys.executable)
sys.path.insert(0, str(ROOT / "scripts"))
from quality_protocol import DATASET, DATASET_REVISION, quality_models, select  # noqa: E402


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=None,
                    help="bundle directory; default is a fresh scratch directory under "
                         "results/runs. Only a bundle written under results/generated from a "
                         "clean git tree is claim evidence.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--quick", action="store_true", help="256 tokens, two cells, scratch status")
    ap.add_argument("--models", default="", help="comma-separated subset; default every protocol model")
    ap.add_argument("--experiment", default=EXPERIMENT,
                    help="bundle name; must start with codec-diag (e.g. codec-diag-llama, codec-diag-g16-rotated)")
    a = ap.parse_args()
    if not a.experiment.startswith(EXPERIMENT):
        raise SystemExit(f"--experiment must start with {EXPERIMENT}")
    if a.output is None:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        a.output = ROOT / "results/runs" / f"{a.experiment}-{stamp}"
    if not a.output.resolve().is_relative_to(ROOT):
        raise SystemExit("the bundle must live under the artifact")
    output_rel = a.output.resolve().relative_to(ROOT)
    if a.output.exists():
        raise SystemExit(f"refusing to overwrite {a.output}")
    binary = ROOT / "target/release/ultravec-kv"
    if not binary.exists():
        raise SystemExit("build the release binary first: cargo build --locked --release")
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
    tokens = 256 if a.quick else a.tokens
    layers = "0,12" if a.quick else "0,4,8,12,16,20,24,27"
    heads = "0" if a.quick else "0,3"

    logs = a.output / "logs"
    logs.mkdir(parents=True)
    env = dict(os.environ, ULTRAVEC_KV_BIN=str(binary))
    reports: dict[str, dict] = {}
    commands = []
    models = {m.id: m.revision for m in select(a.models, quality_models())}
    for model, revision in models.items():
        tag = model.split("/")[-1]
        report = a.output / f"{tag}.json"
        argv = [PYTHON, "scripts/kv_codec_diag.py", "--model", model, "--tokens", str(tokens), "--layers", layers,
                "--heads", heads, "--seed", str(a.seed), "--output", str(output_rel / report.name)]
        commands.append(["python3", *argv[1:]])
        print(f"== {model}: {tokens} tokens, layers {layers}, heads {heads}", flush=True)
        with open(logs / f"{tag}.txt", "w", encoding="utf-8") as log:
            completed = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"{model} failed; see {logs / (tag + '.txt')}")
        reports[model] = json.loads(report.read_text(encoding="utf-8"))
        if reports[model]["revision"] != revision:
            raise RuntimeError(f"{model}: revision {reports[model]['revision']} != pinned {revision}")

    # The state-indexed table at memory M is the window-indexed table at memory M-b: at the
    # rank-zero record's two-bit value rate, M=4 -> M=6 is the price of the state-indexed convention.
    reductions = [1.0 - r["summary"]["V"]["tv2m6"]["mse"] / r["summary"]["V"]["tv2m4"]["mse"] for r in reports.values()]
    gauss = {m: r["gaussianity"] for m, r in reports.items()}
    flat = [g[t] for g in gauss.values() for t in ("K", "V")]
    validation = {
        "window_vs_state_value_mse_reduction": sum(reductions) / len(reductions),
        "window_vs_state_value_mse_reduction_by_model": {m.split("/")[-1]: x for m, x in zip(reports, reductions)},
        "ladders": {m.split("/")[-1]: r["summary"] for m, r in reports.items()},
        "gaussianity": {
            "by_model": {m.split("/")[-1]: g for m, g in gauss.items()},
            "kurtosis_max_deviation_from_3": max(abs(g["kurtosis"] - 3.0) for g in flat),
            "dc_energy_fraction_max": max(g["dc_energy_fraction"] for g in flat),
            "largest_coordinate_energy_share_mean": sum(g["largest_coordinate_energy_share"] for g in flat) / len(flat),
            "std_over_rms_min": min(g["std_over_rms"] for g in flat),
        },
        "cells_per_model": {m.split("/")[-1]: len(r["cells"]) for m, r in reports.items()},
        "tokens": tokens,
    }
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    ).stdout.strip()
    manifest = {
        "schema_version": 1,
        "status": status,
        "experiment": a.experiment,
        "command": ["python3", "scripts/run_codec_diag_5090.py", "--output", str(output_rel), "--seed", str(a.seed),
                    "--tokens", str(tokens)] + (["--models", a.models, "--experiment", a.experiment] if a.models else []),
        "step_commands": commands,
        "seed": a.seed,
        "date_utc": dt.datetime.now(dt.UTC).isoformat(),
        "source_revision": source_revision,
        "source_dirty": bool(dirty),
        "computation_sha256": computation_sha256(),
        "calibration_sha256": hashlib.sha256(b"").hexdigest(),
        "ultravec_crate": ultravec_crate_revision(),
        "model_revisions": dict(models),
        "dataset_revisions": {DATASET: DATASET_REVISION},
        "hardware": {"nvidia_smi": gpu, "co_resident_gpu_processes_at_start": others, "gpu_free_mib_at_start": free},
        "environment": {package: metadata.version(package) for package in ("torch", "transformers", "datasets", "numpy")},
        "result_files": {p.name: sha256(p) for p in sorted(a.output.glob("*.json")) if p.name != "manifest.json"},
        "validation": validation,
        "limitations": [
            "direction error and attention KL on sampled (layer, head) cells over the first tokens of one corpus; not perplexity",
            "the Gaussianity rotation is the codec's rotation family (three seeded sign rounds and a Walsh-Hadamard transform) reimplemented in numpy",
            "one checkpoint" if len(models) == 1 else f"{len(models)} checkpoints",
        ],
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.output / "stdout.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.iterdir())), encoding="utf-8")
    print(f"bundle written: {a.output} status={status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
