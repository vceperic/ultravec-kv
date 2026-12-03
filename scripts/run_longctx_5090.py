#!/usr/bin/env python3
"""Produce the retained `longctx-ruler` bundle (results/PREREG-longctx.md), or its pilot.

Runs `kv_longctx_eval.py` per model and length on the RULER samples of
`ruler_samples.py`, then scores them as the pre-registration fixes: per-task means, the
13-task average, paired task-stratified bootstrap CIs (10,000 resamples, seed 0) for every
arm minus bf16 and for T4 and S8 minus KIVI-2/-4, and the non-inferiority verdict at a
-2.0-point margin. The bundle is claim evidence only from a clean tree; the GPU must be idle.

  --pilot   timing-only run on the pilot samples (seed 777) with the generate check on every
            sample; writes a scratch bundle under results/runs and no accuracy.

Cells run 4K and 8K on every model first, then Qwen 16K and 32K. Before each cell the
driver reads its cores from the file ULTRAVEC_CPUS_FILE names (default `allowed_cpus`),
falling back to ULTRAVEC_CPUS (the base set) while the file is absent or a process matching the optional
ULTRAVEC_WAIT_FOR_PROCESS is running. Only the trellis CLI's process count follows
the cores; torch's CPU thread count stays at the base set's size, so no CPU arithmetic changes
with them (the CLI's rows are independent and byte-identical at any process count).

Environment: ULTRAVEC_RULER_SAMPLES (the samples dir), HF_HOME, ULTRAVEC_CPUS (base cores).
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quality_protocol import quality_models  # noqa: E402

EXPERIMENT = "longctx-ruler"
PYTHON = os.environ.get("ULTRAVEC_PYTHON", sys.executable)
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
ARMS = ("bf16", "fp8", "kivi2", "kivi4", "tqk8v4b2", "tq4ncb2", "k8h+tv4m6", "k8h+v4hs8")
LENGTHS = {"Qwen/Qwen2.5-7B-Instruct": (4096, 8192, 16384, 32768),
           "mistralai/Mistral-7B-v0.1": (4096, 8192), "NousResearch/Meta-Llama-3-8B": (4096, 8192)}
MARGIN = -2.0
CPUS_FILE = Path(os.environ.get("ULTRAVEC_CPUS_FILE", "allowed_cpus"))
SHARED_JOB = os.environ.get("ULTRAVEC_WAIT_FOR_PROCESS", "")  # optional: base cores while a matching process runs
VS_KIVI = (("k8h+tv4m6", "kivi2"), ("k8h+tv4m6", "kivi4"), ("k8h+v4hs8", "kivi2"), ("k8h+v4hs8", "kivi4"))
COMPUTATION_DIRS = ("src", "scripts", "configs", "integrations", "kernels")
COMPUTATION_PATHS = (*COMPUTATION_DIRS, "Cargo.toml", "Cargo.lock")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def computation_sha256() -> str:
    paths = [p for d in COMPUTATION_DIRS for p in sorted((ROOT / d).rglob("*"))
             if p.is_file() and "build" not in p.parts and "__pycache__" not in p.parts]
    return hashlib.sha256(b"\0".join(sha256(p).encode() for p in paths)).hexdigest()


def cell_order(models: list) -> list[tuple[int, object]]:
    """4K on every model, then 8K, then Qwen 16K and 32K: the CPU-bound long cells come last."""
    cells = sorted(((length, i) for i, m in enumerate(models) for length in LENGTHS[m.id]))
    return [(length, models[i]) for length, i in cells]


def shared_job_running() -> bool:
    """Whether a Python process matching ULTRAVEC_WAIT_FOR_PROCESS is running."""
    if not SHARED_JOB:
        return False
    out = subprocess.run(["ps", "-eo", "comm=,args="], text=True, capture_output=True, check=True).stdout
    return any(line.split(maxsplit=1)[0].startswith("python") and SHARED_JOB in line
               for line in out.splitlines() if line.strip())


def cell_cpus(base: list[int], allowed: set[int]) -> list[int]:
    """The cores for the next cell: the file's list once no matching process runs, else the base set."""
    if not CPUS_FILE.is_file() or shared_job_running():
        return base
    cpus = sorted({int(c) for c in CPUS_FILE.read_text(encoding="utf-8").replace("\n", ",").split(",") if c.strip()})
    if not cpus or not set(cpus) <= allowed:
        raise SystemExit(f"{CPUS_FILE}: {cpus} is not a subset of the allowed cores {sorted(allowed)}")
    return cpus


def gpu_activity() -> tuple[int, int, list[str]]:
    peak, free = 0, 0
    for _ in range(5):
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                             text=True, capture_output=True, check=True).stdout.strip().split(",")
        peak, free = max(peak, int(out[0])), int(out[1])
        time.sleep(1)
    procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                           text=True, capture_output=True, check=True).stdout.splitlines()
    return peak, free, [re.sub(r",\s*\S*/([^/,]+),", r", \1,", p) for p in procs if p.strip()
                        and not p.startswith(f"{os.getpid()},")]


def resident_bytes(arm: str, length: int, layers: int, d: int = 128) -> float:
    """The paper's resident bytes per token and KV head at this context length."""
    import kivi_port
    fixed = {"bf16": 512, "fp8": 256, "k8h+tv4m6": 200, "k8h+v4hs8": 212}
    if arm in fixed:
        return float(fixed[arm])
    if arm in ("kivi2", "kivi4"):
        return kivi_port.window_end_bytes(int(arm[-1]), d, length)
    row = {"tqk8v4b2": 196, "tq4ncb2": 134}[arm]
    return ((layers - 4) * row + 4 * 4 * d) / layers


def bootstrap(scores: dict[str, np.ndarray], pairs, resamples: int = 10_000, seed: int = 0) -> dict:
    """scores[arm]: [tasks, N] per-sample scores. Paired, task-stratified: the same resampled
    indices for every arm within each task; statistic = mean over tasks of the task means."""
    rng = np.random.default_rng(seed)
    tasks, n = next(iter(scores.values())).shape
    idx = rng.integers(0, n, size=(tasks, resamples, n))
    boot = {arm: np.stack([s[t][idx[t]].mean(axis=1) for t in range(tasks)]).mean(axis=0) for arm, s in scores.items()}
    out = {}
    for a, b in pairs:
        diff = boot[a] - boot[b]
        point = float(scores[a].mean(axis=1).mean() - scores[b].mean(axis=1).mean())
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out[f"{a} - {b}"] = {"diff": point, "ci95": [float(lo), float(hi)]}
    return out


def verdict(ci: list[float]) -> str:
    lo, hi = ci
    return "non-inferior" if lo > MARGIN else "inferior" if hi < MARGIN else "inconclusive"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--num", type=int, default=None, help="samples per task (PREREG addendum); pilot: 1")
    ap.add_argument("--num-long", type=int, default=None, help="samples per task at Qwen 16K/32K (default --num)")
    ap.add_argument("--num-8k", type=int, default=None, help="samples per task at 8K (default --num)")
    ap.add_argument("--num-32k", type=int, default=None, help="samples per task at Qwen 32K (default --num-long)")
    ap.add_argument("--models", default="")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.output is None:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        a.output = ROOT / "results/runs" / f"{EXPERIMENT}{'-pilot' if a.pilot else ''}-{stamp}"
    if a.output.exists():
        raise SystemExit(f"refusing to overwrite {a.output}")
    num = a.num or (1 if a.pilot else None)
    if num is None:
        raise SystemExit("--num is the pre-registered sample count (PREREG-longctx.md addendum)")
    num_long = a.num_long or num
    num_8k = a.num_8k or num
    num_32k = a.num_32k or num_long
    samples = Path(os.environ["ULTRAVEC_RULER_SAMPLES"])
    sample_manifest = json.loads((samples / "samples-manifest.json").read_text(encoding="utf-8"))
    if a.pilot != (sample_manifest["seed"] == 777):
        raise SystemExit("the pilot runs on the seed-777 samples and only the pilot does")
    binary = ROOT / "target/release/ultravec-kv"
    if not binary.exists():
        raise SystemExit("build the release binary first: cargo build --locked --release")
    peak, free, others = gpu_activity()
    if peak or free < 24_000:
        raise SystemExit(f"GPU is busy: peak utilization {peak}%, {free} MiB free; processes: {others}")
    allowed = set(os.sched_getaffinity(0))
    base = [int(c) for c in os.environ.get("ULTRAVEC_CPUS", "").split(",") if c] or sorted(allowed)[:4]
    if not set(base) <= allowed:
        raise SystemExit(f"ULTRAVEC_CPUS {base} is not a subset of the allowed cores {sorted(allowed)}")
    os.sched_setaffinity(0, base)
    dirty = git("status", "--porcelain", "--", *COMPUTATION_PATHS)
    source_revision = git("rev-parse", "HEAD")
    retained = a.output.resolve().is_relative_to((ROOT / "results/generated").resolve())
    status = ("pilot-not-claim-evidence" if a.pilot
              else "scratch-run-dirty-tree-not-claim-evidence" if dirty
              else "scratch-run-no-source-revision-not-claim-evidence" if source_revision is None
              else "scratch-run-outside-results-generated" if not retained
              else "validated-clean-evidence")
    logs = a.output / "logs"
    logs.mkdir(parents=True)
    threads = str(len(base))
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", ULTRAVEC_KV_BIN=str(binary),
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               TOKENIZERS_PARALLELISM="false")
    output_rel = a.output.resolve().relative_to(ROOT)
    models = quality_models()
    chosen = [m for m in models.values() if not a.models or m.id in a.models.split(",")]
    commands, cells = [], {}
    for length, model in cell_order(chosen):
        layers = json.loads((Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model.id.replace("/", "--"))
                             / "snapshots" / model.revision / "config.json").read_text())["num_hidden_layers"]
        n = {8192: num_8k, 16384: num_long, 32768: num_32k}.get(length, num)
        cpus = cell_cpus(base, allowed)
        os.sched_setaffinity(0, cpus)          # the eval process inherits it
        jobs = str(len(cpus))
        env.update(RAYON_NUM_THREADS=jobs, ULTRAVEC_TRELLIS_JOBS=jobs)
        cell = f"{model.tag}/{length}"
        out = a.output / f"{model.tag}-{length}.jsonl"
        argv = [PYTHON, "scripts/kv_longctx_eval.py", "--model", model.id, "--samples", str(samples / cell),
                "--num", str(n), "--output", str(output_rel / out.name)]
        argv += ["--timing-only", "--check-generate"] if a.pilot else []
        # recorded with the samples directory as a placeholder: no authoring-machine path in the bundle
        commands.append(["python3", *[f"<ULTRAVEC_RULER_SAMPLES>/{cell}" if x == str(samples / cell) else x
                                      for x in argv[1:]]])
        print(f"== {cell}: {n} samples per task on cores {','.join(map(str, cpus))} "
              f"({dt.datetime.now(dt.UTC).isoformat(timespec='seconds')})", flush=True)
        t_cell = time.time()
        with open(logs / f"{model.tag}-{length}.txt", "w", encoding="utf-8") as log:
            done = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if done.returncode:
            raise RuntimeError(f"{cell} failed; see {logs}")
        records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        if len(records) != n * len(TASKS):
            raise RuntimeError(f"{cell}: {len(records)} records, expected {n * len(TASKS)}")
        summary: dict[str, object] = {
            "samples_per_task": n, "layers": layers, "cpus": cpus,
            "wall_seconds": time.time() - t_cell,
            "mean_sample_seconds": float(np.mean([r["sample_s"] for r in records])),
            "mean_context_tokens": float(np.mean([r["context_tokens"] for r in records])),
            "arm_seconds": {arm: float(np.mean([r["arms"][arm]["quantize_s"] + r["arms"][arm]["decode_s"] for r in records]))
                            for arm in ARMS},
            "resident_bytes": {arm: resident_bytes(arm, length, layers) for arm in ARMS},
        }
        checks = [r for r in records if "generate_same_cache_equal" in r]
        if checks:
            summary["generate_same_cache_equal"] = sum(r["generate_same_cache_equal"] for r in checks)
            summary["generate_unsplit_equal"] = sum(r["generate_unsplit_equal"] for r in checks)
            summary["generate_checked"] = len(checks)
            if summary["generate_same_cache_equal"] != len(checks):
                raise RuntimeError(f"{cell}: the bf16 arm differs from HF generate on the same cache (correctness gate)")
        if not a.pilot:
            scores = {arm: np.array([[r["arms"][arm]["score"] for r in records if r["task"] == t] for t in TASKS])
                      for arm in ARMS}
            summary["task_means"] = {arm: dict(zip(TASKS, scores[arm].mean(axis=1).tolist())) for arm in ARMS}
            summary["average"] = {arm: float(scores[arm].mean(axis=1).mean()) for arm in ARMS}
            pairs = [(arm, "bf16") for arm in ARMS if arm != "bf16"] + list(VS_KIVI)
            summary["differences"] = bootstrap(scores, pairs)
            summary["non_inferiority"] = {arm: verdict(summary["differences"][f"{arm} - bf16"]["ci95"])
                                          for arm in ARMS if arm != "bf16"}
        cells[cell] = summary
        print(json.dumps({cell: {k: summary[k] for k in summary if k in ("mean_sample_seconds", "average", "non_inferiority")}}), flush=True)

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
                          "--format=csv,noheader"], text=True, capture_output=True, check=True).stdout.strip()
    manifest = {
        "schema_version": 1,
        "status": status,
        "experiment": EXPERIMENT,
        "command": ["python3", "scripts/run_longctx_5090.py", "--output", str(output_rel), "--num", str(num),
                    "--num-long", str(num_long), "--num-8k", str(num_8k),
                    "--num-32k", str(num_32k)] + (["--pilot"] if a.pilot else []),
        "step_commands": commands,
        "seed": 42,
        "date_utc": dt.datetime.now(dt.UTC).isoformat(),
        "source_revision": source_revision,
        "source_dirty": bool(dirty),
        "computation_sha256": computation_sha256(),
        "calibration_sha256": hashlib.sha256(b"").hexdigest(),
        "model_revisions": {m.id: m.revision for m in chosen},
        "dataset_revisions": {"NVIDIA/RULER": sample_manifest["ruler_commit"], **sample_manifest["data_sha256"]},
        "samples": sample_manifest,
        "preregistration": {"file": "results/PREREG-longctx.md", "sha256": sha256(ROOT / "results/PREREG-longctx.md"),
                            "margin_points": MARGIN, "bootstrap": {"resamples": 10_000, "seed": 0, "stratified_by": "task"}},
        "hardware": {"nvidia_smi": gpu, "co_resident_gpu_processes_at_start": others, "gpu_free_mib_at_start": free,
                     "cpu_cores_base": len(base), "cpu_cores_by_cell": {c: len(v["cpus"]) for c, v in cells.items()}},
        "environment": {p: metadata.version(p) for p in ("torch", "transformers", "datasets", "numpy")},
        "result_files": {p.name: sha256(p) for p in sorted(a.output.glob("*.jsonl"))},
        "validation": {"arms": list(ARMS), "tasks": list(TASKS), "cells": cells},
        "limitations": [
            "RULER at native context lengths only (4K/8K; Qwen also 16K/32K), no RoPE scaling",
            "base (completion) templates; codec against bf16 on the same model, not absolute scores",
            "context prefilled in bf16; the suffix and answer read the quantized cache; the current forward call's own rows are unquantized (KIVI: its own windows)",
            "no multiplicity correction across cells",
        ],
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.output / "stdout.txt").write_text("\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.iterdir())), encoding="utf-8")
    print(f"bundle written: {a.output} status={status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
