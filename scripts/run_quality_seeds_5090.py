#!/usr/bin/env python3
"""Produce the retained `quality-seeds` bundle: the head-to-head cells of the quality
protocol (T4 against the dense int4 row, T4R against the rescued int4 row) under five
rotation seeds, on every quality-protocol model of configs/models.toml at its windows. The scalar rows carry no seed: they run once, at seed 42, where they must match the quality-unified bundle's rows (bit for bit on the same machine and environment, within 1e-4 elsewhere, with the deltas recorded; the control that both bundles ran the same protocol); the other seeds run only the trellis rows. `--experiment quality-seeds-m10` writes the M=10 trellis rows, plain and rescued, at every seed instead.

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
EXPERIMENT = "quality-seeds"
PYTHON = os.environ.get("ULTRAVEC_PYTHON", sys.executable)
sys.path.insert(0, str(ROOT / "scripts"))
from quality_protocol import DATASET, DATASET_REVISION, quality_models, select  # noqa: E402

MODELS = quality_models()
# The scalar rows carry no seed: they run once, at the protocol's seed, where they must
# reproduce the quality-unified bundle; the other seeds run only the trellis rows.
ARMS_FULL = "bf16,k8h+v4h,k8h+v4hs8,k8h+tv4m6,k8h+tv4m6r8"
ARMS_TRELLIS = "bf16,k8h+tv4m6,k8h+tv4m6r8"
SEEDS = (42, 43, 44, 45, 46)
PAIRS = (("k8h+tv4m6", "k8h+v4h"), ("k8h+tv4m6r8", "k8h+v4hs8"))
# quality-seeds-m10: the trellis value row at memory 10, plain and rescued, at every seed;
# its seed-42 rows must equal quality-unified's, and its margins are taken against that
# bundle's scalar rows (which have no seed).
ARMS_M10 = "bf16,k8h+tv4m10,k8h+tv4m10r8"
PAIRS_M10 = (("k8h+tv4m10", "k8h+v4h"), ("k8h+tv4m10r8", "k8h+v4hs8"))
EXPERIMENTS = ("quality-seeds", "quality-seeds-m10")
METRICS = ("ppl_ratio", "top1_agreement", "p99_target_logprob_drift")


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
    ap.add_argument("--models", default="", help="comma-separated subset; default every protocol model")
    ap.add_argument("--quick", action="store_true", help="two seeds, one 512-token window; scratch status")
    ap.add_argument("--experiment", choices=EXPERIMENTS, default="quality-seeds")
    a = ap.parse_args()
    global EXPERIMENT
    EXPERIMENT = a.experiment
    m10 = EXPERIMENT == "quality-seeds-m10"
    arms_first, arms_rest = (ARMS_M10, ARMS_M10) if m10 else (ARMS_FULL, ARMS_TRELLIS)
    pairs = PAIRS_M10 if m10 else PAIRS
    checked_rows = ("k8h+tv4m10", "k8h+tv4m10r8") if m10 else ("k8h+v4h", "k8h+v4hs8")
    if a.output is None:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        a.output = ROOT / "results/runs" / f"{EXPERIMENT}-{stamp}"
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
    seeds = SEEDS[:2] if a.quick else SEEDS
    protocol = {m.id: (m.revision, 512, 1) if a.quick else (m.revision, m.tokens, m.windows)
                for m in select(a.models, MODELS)}

    logs = a.output / "logs"
    logs.mkdir(parents=True)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", ULTRAVEC_KV_BIN=str(binary))
    reports: dict[str, dict[int, dict]] = {}
    commands = []
    for model in protocol:
        revision, tokens, chunks = protocol[model]
        tag = model.split("/")[-1]
        reports[model] = {}
        for seed in seeds:
            report = a.output / f"{tag}-seed{seed}.json"
            arms = arms_first if seed == SEEDS[0] else arms_rest
            argv = [PYTHON, "scripts/kv_quality_unified.py", "--model", model, "--tokens", str(tokens),
                    "--chunks", str(chunks), "--attn", "sdpa", "--arms", arms, "--seed", str(seed),
                    "--output", str(output_rel / report.name)]
            commands.append(["python3", *argv[1:]])
            print(f"== {model} seed {seed}: {chunks} x {tokens} tokens", flush=True)
            with open(logs / f"{tag}-seed{seed}.txt", "w", encoding="utf-8") as log:
                completed = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"{model} seed {seed} failed; see {logs}")
            rep = json.loads(report.read_text(encoding="utf-8"))
            if rep["revision"] != revision or rep["scored_tokens"] != chunks * (tokens - 1):
                raise RuntimeError(f"{model} seed {seed}: protocol drift")
            bf16 = rep["arms"]["bf16"]
            if bf16["top1_agreement"] != 1.0 or bf16["p99_target_logprob_drift"] != 0.0:
                raise RuntimeError(f"{model} seed {seed}: bf16 replay is not exact")
            reports[model][seed] = rep

    # The scalar rows at the protocol's seed must be the quality-unified bundle's rows.
    unified = ROOT / "results/generated/quality-unified"
    reference_manifest = json.loads((unified / "manifest.json").read_text(encoding="utf-8"))
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    ).stdout.strip()
    environment = {package: metadata.version(package) for package in ("torch", "transformers", "datasets", "numpy")}
    validation: dict[str, object] = {}
    for model, by_seed in reports.items():
        tag = model.split("/")[-1]
        base = by_seed[SEEDS[0]]
        reference = json.loads((unified / f"{tag}.json").read_text(encoding="utf-8"))["arms"]
        # The rows shared with quality-unified (the scalar rows, or in the m10 bundle the
        # seed-42 trellis rows) are the control that this bundle ran the same protocol as
        # quality-unified. On the machine that produced both they agree bit for bit; on another
        # GPU, driver or torch build the last digits move, so this is a tolerance and its
        # result is recorded rather than assumed.
        same_machine = (reference_manifest.get("hardware", {}).get("nvidia_smi") == gpu
                        and reference_manifest.get("environment") == environment)
        tolerance = 0.0 if same_machine else 1e-4
        deltas = {arm: {metric: base["arms"][arm][metric] - reference[arm][metric] for metric in METRICS}
                  for arm in checked_rows}
        worst = max(abs(d) for arm in deltas.values() for d in arm.values())
        if worst > tolerance and not a.quick:  # a quick run scores a shorter window
            raise RuntimeError(
                f"{model}: the rows shared with the quality-unified bundle ({', '.join(checked_rows)}) differ by {worst:.2e} "
                f"(tolerance {tolerance:.0e}, same_machine={same_machine}); the two bundles did "
                "not run the same protocol")
        cells: dict[str, object] = {}
        for trellis, scalar in pairs:
            scalar_row = reference[scalar] if m10 else base["arms"][scalar]
            margins = {metric: {} for metric in METRICS}
            for seed, rep in by_seed.items():
                for metric in METRICS:
                    margins[metric][str(seed)] = rep["arms"][trellis][metric] - scalar_row[metric]
            wins = {
                "ppl_ratio": all(m < 0 for m in margins["ppl_ratio"].values()),
                "top1_agreement": all(m > 0 for m in margins["top1_agreement"].values()),
                "p99_target_logprob_drift": all(m < 0 for m in margins["p99_target_logprob_drift"].values()),
            }
            cells[f"{trellis} vs {scalar}"] = {
                "scalar": {metric: scalar_row[metric] for metric in METRICS},
                "trellis_by_seed": {str(seed): {metric: rep["arms"][trellis][metric] for metric in METRICS} for seed, rep in by_seed.items()},
                "margins_by_seed": margins,
                "wins_on_every_seed": wins,
                "max_abs_ppl_margin": max(abs(m) for m in margins["ppl_ratio"].values()),
            }
        validation[tag] = {"seeds": list(by_seed), "scored_tokens": base["scored_tokens"], "cells": cells,
                           "scalar_rows_match_quality_unified": worst == 0.0,
                           "scalar_row_max_abs_delta_vs_quality_unified": worst,
                           "scalar_row_deltas_vs_quality_unified": deltas,
                           "compared_on_the_same_machine": same_machine}

    manifest = {
        "schema_version": 1,
        "status": status,
        "experiment": EXPERIMENT,
        "command": ["python3", "scripts/run_quality_seeds_5090.py", "--experiment", EXPERIMENT, "--output", str(output_rel)],
        "step_commands": commands,
        "seed": list(seeds),
        "date_utc": dt.datetime.now(dt.UTC).isoformat(),
        "source_revision": source_revision,
        "source_dirty": bool(dirty),
        "computation_sha256": computation_sha256(),
        "calibration_sha256": hashlib.sha256(b"").hexdigest(),
        "ultravec_crate": ultravec_crate_revision(),
        "model_revisions": {m: MODELS[m].revision for m in reports},
        "dataset_revisions": {DATASET: DATASET_REVISION},
        "protocol": {m: {"tokens": protocol[m][1], "windows": protocol[m][2], "attention": "sdpa",
                         "arms_at_first_seed": arms_first, "arms_at_other_seeds": arms_rest} for m in reports},
        "hardware": {"nvidia_smi": gpu, "co_resident_gpu_processes_at_start": others, "gpu_free_mib_at_start": free},
        "environment": environment,
        "result_files": {p.name: sha256(p) for p in sorted(a.output.glob("*.json")) if p.name != "manifest.json"},
        "validation": validation,
        "limitations": [
            ("rotation seed of the trellis only; the scalar rows are quality-unified's and the seed-42 rows must equal that bundle's"
             if m10 else
             "rotation seed of the trellis only; the scalar rows have no seed and run once, where they must equal the quality-unified bundle"),
            "same checkpoints, corpus and windows as quality-unified",
        ],
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.output / "stdout.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.iterdir())), encoding="utf-8")
    print(f"bundle written: {a.output} status={status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
