#!/usr/bin/env python3
"""Strict tier runner for the standalone UltraVec-KV artifact."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments.toml"
COMPUTATION_DIRS = ("src", "scripts", "configs", "integrations", "kernels")
COMPUTATION_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "requirements.txt",
    "experiments.toml",
)


class GateError(RuntimeError):
    pass


def load_config() -> dict:
    with CONFIG.open("rb") as handle:
        config = tomllib.load(handle)
    if config.get("schema_version") != 1 or not isinstance(config.get("tiers"), dict):
        raise GateError("experiments.toml has an unsupported schema")
    return config


def expand_steps(name: str, tiers: dict, stack: tuple[str, ...] = ()) -> list[dict]:
    if name in stack:
        raise GateError(f"recursive tier reference: {' -> '.join(stack + (name,))}")
    if name not in tiers:
        raise GateError(f"unknown tier {name!r}")
    output: list[dict] = []
    for step in tiers[name].get("steps", []):
        if "tier" in step:
            output.extend(expand_steps(step["tier"], tiers, stack + (name,)))
        elif isinstance(step.get("argv"), list) and step["argv"]:
            output.append(step)
        else:
            raise GateError(f"malformed step in tier {name}: {step!r}")
    return output


def inherited_values(name: str, tiers: dict, key: str, stack: tuple[str, ...] = ()) -> list:
    if name in stack:
        raise GateError(f"recursive tier reference: {' -> '.join(stack + (name,))}")
    tier = tiers[name]
    values = list(tier.get(key, []))
    for step in tier.get("steps", []):
        if "tier" in step:
            values.extend(inherited_values(step["tier"], tiers, key, stack + (name,)))
    return list(dict.fromkeys(values))


def computation_sha256() -> str:
    paths = [ROOT / name for name in COMPUTATION_FILES]
    for directory in COMPUTATION_DIRS:
        paths.extend(path for path in (ROOT / directory).rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(ROOT)
        if "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        digest.update(str(relative).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def gpu_name() -> str | None:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=False,
    ) if shutil.which("nvidia-smi") else None
    if result is None or result.returncode:
        return None
    return result.stdout.splitlines()[0].strip() if result.stdout.strip() else None


def distribution_errors(requirements: list[str]) -> list[str]:
    errors = []
    for requirement in requirements:
        name, separator, expected = requirement.partition("==")
        if not separator:
            errors.append(f"malformed distribution requirement {requirement!r}")
            continue
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"{name}=={expected} is not installed")
        else:
            if actual != expected:
                errors.append(f"{name}: expected {expected}, found {actual}")
    return errors


def preflight(name: str, tiers: dict, allow_gpu: bool) -> list[str]:
    tier = tiers[name]
    errors = []
    for tool in inherited_values(name, tiers, "required_tools"):
        if shutil.which(tool) is None:
            errors.append(f"missing tool: {tool}")
    for variable in inherited_values(name, tiers, "required_env"):
        if not os.environ.get(variable):
            errors.append(f"missing environment variable: {variable}")
    for relative in inherited_values(name, tiers, "required_files"):
        if not (ROOT / relative).is_file():
            errors.append(f"missing file: {relative}")
    errors.extend(distribution_errors(inherited_values(name, tiers, "required_distributions")))
    if tier.get("gpu"):
        if not allow_gpu:
            errors.append("GPU tier requires --allow-gpu")
        detected = gpu_name()
        if detected is None:
            errors.append("no working NVIDIA GPU detected")
        wanted = tier.get("gpu_name_contains")
        alternatives = tier.get("gpu_name_contains_any", [])
        if detected and wanted and wanted not in detected:
            errors.append(f"tier requires {wanted!r}, detected {detected!r}")
        if detected and alternatives and not any(value in detected for value in alternatives):
            errors.append(f"tier requires one of {alternatives!r}, detected {detected!r}")
    return errors


def doctor(config: dict) -> int:
    print(f"artifact root: {ROOT}")
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print(f"platform: {platform.platform()}")
    print(f"GPU: {gpu_name() or 'unavailable'}")
    print(f"computation sha256: {computation_sha256()}")
    for name in config["tiers"]:
        # doctor only reports: a GPU tier is READY when its tools, data and GPU are present;
        # running one still requires --allow-gpu
        errors = preflight(name, config["tiers"], allow_gpu=True)
        print(f"tier {name}: {'READY' if not errors else 'NOT READY'}")
        for error in errors:
            print(f"  {error}")
    return 0


def run(name: str, config: dict, allow_gpu: bool) -> int:
    errors = preflight(name, config["tiers"], allow_gpu)
    if errors:
        for error in errors:
            print(f"not ready: {error}", file=sys.stderr)
        return 2
    run_root = ROOT / "results" / "runs"
    run_root.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    for index, step in enumerate(expand_steps(name, config["tiers"]), 1):
        argv = [str(value) for value in step["argv"]]
        print(f"[{index}] {step['name']}: {' '.join(argv)}", flush=True)
        completed = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, check=False)
        sys.stdout.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        if "experiment" in step:
            bundle = run_root / f"{timestamp}-{step['experiment']}"
            bundle.mkdir(parents=True, exist_ok=False)
            (bundle / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (bundle / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
            manifest = {
                "schema_version": 1,
                "status": "scratch-run-not-claim-evidence",
                "experiment": step["experiment"],
                "command": argv,
                "seed": step.get("seed"),
                "returncode": completed.returncode,
                "computation_sha256": computation_sha256(),
                "timestamp_utc": timestamp,
                "gpu": gpu_name(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
            }
            (bundle / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if completed.returncode:
            return completed.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", nargs="?", default="doctor")
    parser.add_argument("--allow-gpu", action="store_true")
    args = parser.parse_args()
    config = load_config()
    if args.tier == "doctor":
        return doctor(config)
    return run(args.tier, config, args.allow_gpu)


if __name__ == "__main__":
    raise SystemExit(main())
