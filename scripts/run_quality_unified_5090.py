#!/usr/bin/env python3
"""Produce the retained offline cache-replay bundles: `quality-unified` (every value codec, control and baseline) and, with `--experiment`, `quality-hybrid`, `quality-turboquant-3bit` and `quality-g16-rotated`.

Runs `kv_quality_unified.py` on every quality-protocol model of `configs/models.toml` at
its declared windows (Qwen2.5-7B-Instruct and Llama-3-8B: eight 8,192-token windows;
Mistral-7B-v0.1: sixteen 4,095-token windows) over the declared arm set, gates the run,
and writes a manifest in the form the other retained bundles use: source revision,
computation-tree hash, model and dataset pins, the pinned `ultravec` crate revision,
hardware, environment, a validation block with the numbers the paper binds to, and the
concatenated logs as `stdout.txt`.

The published baselines (KIVI, vLLM's TurboQuant) are ports; before any model runs, the
driver checks them against their upstream code -- KIVI's quantizer at the pinned revision
(ULTRAVEC_KIVI_SOURCE) and vLLM 0.20.0's TurboQuant store and dequant kernels on this
GPU (ULTRAVEC_VLLM_SOURCE) -- and retains the comparison in the bundle.

The bundle is claim evidence only when produced from a clean tree; otherwise its status
says scratch. The GPU must be idle (no utilization, at least 24,000 MiB free) when it starts;
idle co-resident processes are recorded in the manifest.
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
EXPERIMENTS = ("quality-unified", "quality-hybrid", "quality-turboquant-3bit", "quality-g16-rotated")
# Manifest limitations, stated for each experiment's default arms.
REPLAY_LIMITATION = 'offline cache replay: every position attends to the quantized cache of every earlier position; native serving is measured separately (native-s8)'
KEY_LIMITATIONS = {
    'quality-unified': (
        "keys on the paper's H128 + int8 path in every k8h+ arm; fp8 and fp8s, the un-rotated K8V4 control (k8+v4), the all-trellis record (r0m6), the tiered-bf16 control and the published baselines use their own key rows; the trellis is applied to values"
    ),
    'quality-hybrid': (
        "keys on the paper's H128 + int8 path in the T4 arm (k8h+tv4m6); KIVI and the tiered-bf16 control keep their own key rows, and the three hybrid arms (dhk2r8+tv3m6, dhk4r16+tv4m6, kivik4+tv4m6) replace the key row by design, at 47, 87 and 80 key bytes against the H128 int8 row's 130; the trellis is applied to values"
    ),
    'quality-turboquant-3bit': (
        "keys on the paper's H128 + int8 path in the T4 arm (k8h+tv4m6); the TurboQuant presets quantize keys with their own rows; the trellis is applied to values"
    ),
    'quality-g16-rotated': (
        "keys on the paper's H128 + int8 path in every k8h+ arm; the trellis is applied to values"
    ),
}
BASELINE_LIMITATIONS = {
    'quality-unified': (
        "KIVI and TurboQuant are torch ports of the pinned upstream code, checked against it in validation.baseline_ports; KIVI keeps its own bf16 recent-token windows, TurboQuant (b2 arms) vLLM's bf16 boundary layers"
    ),
    'quality-hybrid': (
        'KIVI is a torch port of the pinned upstream code, checked against it in validation.baseline_ports, and keeps its own bf16 recent-token windows'
    ),
    'quality-turboquant-3bit': (
        "TurboQuant is a torch port of the pinned vLLM 0.20 code, checked against it in validation.baseline_ports; the b2 arms keep vLLM's bf16 boundary layers"
    ),
}
PYTHON = os.environ.get("ULTRAVEC_PYTHON", sys.executable)
PYTHON_RECORDED = "python3"  # the manifest records the tier's command, not this host's path
sys.path.insert(0, str(ROOT / "scripts"))
from quality_protocol import DATASET, DATASET_REVISION, quality_models, select  # noqa: E402

MODELS = quality_models()
DEFAULT_ARMS = ("bf16,k8+v4,k8h+v4h,k8h+v4g16,k8h+v4hs8,fp8,fp8s,k8h+tv3m8,k8h+tv4m6,k8h+tv4m8,k8h+tv4m10,"
                "k8h+tv4m6r8,k8h+tv4m10r8,r0m6,kivi2,kivi4,tiered-bf16,tqk8v4,tq4nc,tqk8v4b2,tq4ncb2")
# The supplementary bundle: hybrid key rows with trellis values, beside the rows they are
# compared with (bf16, T4, KIVI-2/-4 and its control), which must reproduce quality-unified's
# rows bit for bit on the same machine and environment.
HYBRID_ARMS = "bf16,k8h+tv4m6,kivi2,kivi4,tiered-bf16,dhk2r8+tv3m6,dhk4r16+tv4m6,kivik4+tv4m6"
SHARED_WITH_UNIFIED = ("bf16", "k8h+tv4m6", "kivi2", "kivi4", "tiered-bf16")
# vLLM 0.20's two three-bit TurboQuant presets, beside the bf16 and T4 rows that must
# reproduce quality-unified's bit for bit.
TURBOQUANT_3BIT_ARMS = "bf16,k8h+tv4m6,tqk3v4nc,tq3nc,tqk3v4ncb2,tq3ncb2"
# the group-16 control with the H128 rotation on values, beside the unrotated G16 and T4 rows it is read against
G16_ROTATED_ARMS = "bf16,k8h+tv4m6,k8h+v4g16,k8h+v4hg16"
KIVI_ARMS = {"kivi2", "kivi4", "tiered-bf16", "kivik4+tv4m6"}
TQ_ARMS = {"tqk8v4", "tq4nc", "tqk8v4b2", "tq4ncb2", "tqk3v4nc", "tq3nc", "tqk3v4ncb2", "tq3ncb2"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_processes() -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def gpu_activity() -> tuple[int, int]:
    """Peak utilization (%) over a short sample and free memory (MiB)."""
    peak, free = 0, 0
    for _ in range(5):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, check=True,
        ).stdout.strip().split(",")
        peak, free = max(peak, int(out[0])), int(out[1])
        time.sleep(1)
    return peak, free


def git(*args: str) -> str | None:
    """None when this tree is not a git checkout (a release tarball): the run then has no
    source revision and cannot be claim evidence, but it still runs and writes its bundle."""
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def ultravec_crate_revision() -> str:
    """Revision of the pinned `ultravec` crate (the trellis codec), read from Cargo.lock."""
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    marker = 'name = "ultravec"\n'
    at = lock.index(marker)
    source = lock[at:].split("source = ", 1)[1].split("\n", 1)[0].strip('"')
    return source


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


def source_identity(path: Path, kind: str) -> str:
    """What an upstream checkout is, without recording where it lives on this host."""
    if kind == "git":
        done = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, capture_output=True)
        return done.stdout.strip() if done.returncode == 0 else "unknown"
    info = path / "PKG-INFO"
    if info.is_file():
        version = next((line.split(":", 1)[1].strip() for line in info.read_text(encoding="utf-8").splitlines()
                        if line.startswith("Version:")), "unknown")
        return f"vllm {version} sdist"
    return "unknown"


def check_ports(arms: list[str], output: Path, logs: Path, env: dict) -> dict:
    """Run the baseline ports against their upstream code before any model is scored, and
    keep the comparison: KIVI's quantizer codes (scripts/test_kivi_port.py) and vLLM's
    TurboQuant kernels on this GPU (scripts/check_turboquant_port.py)."""
    result: dict[str, object] = {}
    if any(arm in KIVI_ARMS for arm in arms):
        source = os.environ.get("ULTRAVEC_KIVI_SOURCE")
        if not source:
            raise SystemExit("the KIVI arms need ULTRAVEC_KIVI_SOURCE: a checkout of github.com/jy-yuan/KIVI at the pinned revision")
        import kivi_port
        if source_identity(Path(source), "git") != kivi_port.REVISION:
            raise SystemExit(f"ULTRAVEC_KIVI_SOURCE is not KIVI {kivi_port.REVISION}")
        with open(logs / "port-kivi.txt", "w", encoding="utf-8") as log:
            done = subprocess.run([PYTHON, "-m", "unittest", "-v", "scripts/test_kivi_port.py"], cwd=ROOT, env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
        text = (logs / "port-kivi.txt").read_text(encoding="utf-8")
        if done.returncode or "skipped" in text:
            raise RuntimeError("the KIVI port does not match KIVI's own quantizer, or a check was skipped; see logs/port-kivi.txt")
        result["kivi"] = {"revision": kivi_port.REVISION, "unit_tests": "scripts/test_kivi_port.py", "passed": True}
    if any(arm in TQ_ARMS for arm in arms):
        source = os.environ.get("ULTRAVEC_VLLM_SOURCE")
        if not source:
            raise SystemExit("the TurboQuant arms need ULTRAVEC_VLLM_SOURCE: the vLLM 0.20.0 source tree")
        if source_identity(Path(source), "sdist") != "vllm 0.20.0 sdist":
            raise SystemExit("ULTRAVEC_VLLM_SOURCE is not the vLLM 0.20.0 sdist")
        report = output.resolve() / "turboquant-port.json"
        with open(logs / "port-turboquant.txt", "w", encoding="utf-8") as log:
            done = subprocess.run([PYTHON, "scripts/check_turboquant_port.py", "--device", "cuda", "--tokens", "8192",
                                   "--output", str(report.relative_to(ROOT))], cwd=ROOT, env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        if done.returncode:
            raise RuntimeError("the TurboQuant port check failed; see logs/port-turboquant.txt")
        comparison = json.loads(report.read_text(encoding="utf-8"))
        for name, ok in comparison["within_stated_tolerance"].items():
            if not ok:
                raise RuntimeError(f"{name}: the TurboQuant port differs from vLLM's kernels beyond the stated "
                                   f"tolerance: {comparison['presets'][name]}")
        if comparison["presets_not_compared"]:
            raise RuntimeError(f"TurboQuant presets not compared: {comparison['presets_not_compared']}")
        result["turboquant"] = {"vllm": "0.20.0", "comparison": comparison}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=None,
                    help="bundle directory; default is a fresh scratch directory under "
                         "results/runs. Only a bundle written under results/generated from a "
                         "clean git tree is claim evidence.")
    ap.add_argument("--experiment", choices=EXPERIMENTS, default="quality-unified")
    ap.add_argument("--arms", default=None, help="default: the experiment's arm set")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="", help="comma-separated subset; default every protocol model")
    ap.add_argument("--quick", action="store_true",
                    help="one 512-token window per model into a scratch bundle; never claim evidence")
    a = ap.parse_args()
    EXPERIMENT = a.experiment
    if a.arms is None:
        a.arms = {"quality-hybrid": HYBRID_ARMS, "quality-turboquant-3bit": TURBOQUANT_3BIT_ARMS, "quality-g16-rotated": G16_ROTATED_ARMS}.get(EXPERIMENT, DEFAULT_ARMS)
    if a.output is None:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        a.output = ROOT / "results/runs" / f"{EXPERIMENT}-{stamp}"
    chosen = select(a.models, MODELS)
    protocol = {m.id: (m.revision, 512, 1) if a.quick else (m.revision, m.tokens, m.windows) for m in chosen}
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if a.output.exists():
        raise SystemExit(f"refusing to overwrite {a.output}")
    if not a.output.resolve().is_relative_to(ROOT):
        raise SystemExit("the bundle must live under the artifact (paths are recorded relative to it)")
    output_rel = a.output.resolve().relative_to(ROOT)
    binary = ROOT / "target/release/ultravec-kv"
    if not binary.exists():
        raise SystemExit("build the release binary first: cargo build --locked --release")
    # The protocol times nothing, so an idle co-resident process does
    # not touch the numbers; a busy GPU or a short memory budget can, so both refuse.
    others = [re.sub(r",\s*\S*/([^/,]+),", r", \1,", p)
              for p in gpu_processes() if not p.startswith(f"{os.getpid()},")]
    peak, free = gpu_activity()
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

    logs = a.output / "logs"
    logs.mkdir(parents=True)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               ULTRAVEC_KV_BIN=str(binary))
    ports = check_ports(arms, a.output, logs, env)
    calibration = None
    if any("+" in arm and arm.split("+")[0].startswith("dhk") for arm in arms):
        import dehub_key
        source = os.environ.get("ULTRAVEC_CALIB_TEXT")
        if not source:
            raise SystemExit("the de-hub arms need ULTRAVEC_CALIB_TEXT: the pinned AG-News calibration rows")
        dehub_key.calibration_text(Path(source))  # refuses any other text
        calibration = {"source": dehub_key.CALIBRATION_SOURCE, "sha256": dehub_key.CALIBRATION_SHA256}
    reports: dict[str, dict] = {}
    commands = []
    for model in protocol:
        revision, tokens, chunks = protocol[model]
        tag = model.split("/")[-1]
        report = a.output / f"{tag}.json"
        argv = [PYTHON, "scripts/kv_quality_unified.py", "--model", model, "--tokens", str(tokens),
                "--chunks", str(chunks), "--attn", "sdpa", "--arms", a.arms, "--seed", str(a.seed),
                "--output", str(output_rel / report.name)]
        commands.append([PYTHON_RECORDED, *argv[1:]])
        print(f"== {model}: {chunks} x {tokens} tokens, arms {a.arms}", flush=True)
        with open(logs / f"{tag}.txt", "w", encoding="utf-8") as log:
            completed = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"{model} failed; see {logs / (tag + '.txt')}")
        reports[model] = json.loads(report.read_text(encoding="utf-8"))
        if reports[model]["revision"] != revision:
            raise RuntimeError(f"{model}: driver used revision {reports[model]['revision']}, pinned {revision}")
        control = reports[model]["arms"].get("tiered-bf16")
        # The KIVI arms attend through a position-dependent path (a masked SDPA over the
        # quantized and original copies) and are scored against unquantized rows through
        # that same path. With unquantized rows the path differs from the flash pass only
        # by kernel rounding; a wrong mask would move the model by far more than this.
        if control and (control["top1_agreement"] < 0.98 or abs(control["ppl_ratio"] - 1) > 5e-3):
            raise RuntimeError(f"{model}: the tiered attention path alone moves the model ({control})")

    # Gates. The bf16 replay must reproduce the teacher-forced pass exactly, which pins the
    # cache injection; every arm must have scored the full protocol.
    validation: dict[str, object] = {}
    for model, rep in reports.items():
        tag = model.split("/")[-1]
        bf16 = rep["arms"]["bf16"]
        if bf16["top1_agreement"] != 1.0 or bf16["p99_target_logprob_drift"] != 0.0:
            raise RuntimeError(f"{model}: bf16 replay is not exact ({bf16})")
        _, tokens, chunks = protocol[model]
        if rep["scored_tokens"] != chunks * (tokens - 1):
            raise RuntimeError(f"{model}: scored {rep['scored_tokens']} tokens, expected {chunks * (tokens - 1)}")
        validation[tag] = {
            "bf16_ppl": rep["bf16_ppl"],
            "scored_tokens": rep["scored_tokens"],
            "arms": {
                arm: {k: v[k] for k in ("k_bytes", "v_bytes", "ppl_ratio", "top1_agreement",
                                        "p99_target_logprob_drift", "mean_kv_bytes_per_token", "bf16_layers",
                                        "bf16_window_tokens", "reference", "vs_bf16") if k in v}
                for arm, v in rep["arms"].items()
            },
        }
    if ports:
        validation["baseline_ports"] = ports
    if EXPERIMENT != "quality-unified" and not a.quick:
        # The rows this bundle shares with quality-unified must be that bundle's rows: same
        # protocol, same machine, same environment, so the comparison across bundles holds.
        unified = ROOT / "results/generated/quality-unified"
        for model, rep in reports.items():
            tag = model.split("/")[-1]
            reference = json.loads((unified / f"{tag}.json").read_text(encoding="utf-8"))["arms"]
            for arm in SHARED_WITH_UNIFIED:
                if arm not in rep["arms"]:
                    continue
                for metric in ("ppl_ratio", "top1_agreement", "p99_target_logprob_drift", "loss"):
                    if rep["arms"][arm][metric] != reference[arm][metric]:
                        raise RuntimeError(f"{model} {arm}: {metric} differs from quality-unified "
                                           f"({rep['arms'][arm][metric]} vs {reference[arm][metric]})")
        validation["shared_rows_equal_quality_unified"] = [
            arm for arm in SHARED_WITH_UNIFIED if all(arm in rep["arms"] for rep in reports.values())]

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
         "--format=csv,noheader"], text=True, capture_output=True, check=True,
    ).stdout.strip()
    manifest = {
        "schema_version": 1,
        "status": status,
        "experiment": EXPERIMENT,
        "command": [PYTHON_RECORDED, "scripts/run_quality_unified_5090.py", "--experiment", EXPERIMENT,
                    "--output", str(output_rel), "--arms", a.arms, "--seed", str(a.seed)],
        "step_commands": commands,
        "seed": a.seed,
        "date_utc": dt.datetime.now(dt.UTC).isoformat(),
        "source_revision": source_revision,
        "source_dirty": bool(dirty),
        "computation_sha256": computation_sha256(),
        # No codec of quality-unified is calibrated; the SHA-256 of empty input marks an
        # uncalibrated run, as in `native-s8`. The de-hub rows of
        # quality-hybrid are fit on the pinned calibration text, whose hash this is.
        "calibration_sha256": calibration["sha256"] if calibration else hashlib.sha256(b"").hexdigest(),
        "calibration": calibration,
        "ultravec_crate": ultravec_crate_revision(),
        "model_revisions": {m: MODELS[m].revision for m in reports},
        "dataset_revisions": {DATASET: DATASET_REVISION},
        "protocol": {m: {"tokens": protocol[m][1], "windows": protocol[m][2], "attention": "sdpa"} for m in reports},
        "hardware": {"nvidia_smi": gpu, "co_resident_gpu_processes_at_start": others,
                     "gpu_free_mib_at_start": free},
        "environment": {
            package: metadata.version(package)
            for package in ("torch", "transformers", "datasets", "numpy")
        },
        "result_files": {p.name: sha256(p) for p in sorted(a.output.glob("*.json")) if p.name != "manifest.json"},
        "validation": validation,
        "limitations": [
            REPLAY_LIMITATION,
            f"{len(reports)} checkpoints and one frozen text corpus",
            KEY_LIMITATIONS[EXPERIMENT],
            *([BASELINE_LIMITATIONS[EXPERIMENT]] if EXPERIMENT in BASELINE_LIMITATIONS else []),
            "bytes are logical row bytes; page alignment is the paper's ledger",
        ],
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (a.output / "stdout.txt").write_text(
        "\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.iterdir())), encoding="utf-8"
    )
    print(f"bundle written: {a.output} status={status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
