#!/usr/bin/env python3
"""Validate experiment, model, dataset, and integration protocol invariants."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]

def errors() -> list[str]:
    output: list[str] = []
    with (ROOT / "experiments.toml").open("rb") as handle:
        experiments = tomllib.load(handle)
    with (ROOT / "configs/models.toml").open("rb") as handle:
        models = tomllib.load(handle)
    with (ROOT / "datasets/manifest.toml").open("rb") as handle:
        datasets = tomllib.load(handle)
    with (ROOT / "baselines/manifest.toml").open("rb") as handle:
        baselines = tomllib.load(handle)

    if experiments.get("schema_version") != 1:
        output.append("experiments.toml schema_version must be 1")
    tiers = experiments.get("tiers", {})
    gpu_tiers = (
        "quality-unified", "quality-seeds", "quality-hybrid", "kernel-unified", "codec-diag",
        "longctx-ruler", "kernel-sanitizers", "quality-turboquant-3bit", "quality-seeds-m10",
        "codec-diag-llama", "quality-g16-rotated", "codec-diag-g16-rotated",
    )
    required_tiers = {"check", "smoke", *gpu_tiers}
    if not required_tiers.issubset(tiers):
        output.append(f"missing tiers: {sorted(required_tiers - set(tiers))}")
    definitions: dict[str, tuple[list, int]] = {}
    for tier_name, tier in tiers.items():
        for step in tier.get("steps", []):
            experiment = step.get("experiment")
            if not experiment:
                continue
            if not isinstance(step.get("seed"), int):
                output.append(f"{tier_name}/{experiment}: experiment has no integer seed")
                continue
            value = (step.get("argv", []), step["seed"])
            if experiment in definitions and definitions[experiment] != value:
                output.append(f"{experiment}: inconsistent duplicate definitions")
            definitions[experiment] = value
    for tier_name in gpu_tiers:
        if tier_name in tiers and not tiers[tier_name].get("gpu"):
            output.append(f"{tier_name}: must be explicitly GPU-gated")

    records = models.get("model", [])
    ids = [record.get("id") for record in records]
    if len(ids) != len(set(ids)) or len(ids) < 3:
        output.append("models.toml must list at least three models with unique IDs")
    for record in records:
        for key in ("id", "revision", "tokenizer_revision", "role"):
            if not record.get(key):
                output.append(f"model record lacks {key}: {record!r}")
    data_records = datasets.get("dataset", [])
    if {record.get("id") for record in data_records} != {"wikitext-2-raw-v1", "ruler"}:
        output.append("dataset manifest must cover WikiText-2 and RULER")
    baseline_ids = {record.get("id") for record in baselines.get("baseline", [])}
    for required in ("vllm", "vllm-turboquant", "kivi"):
        if required not in baseline_ids:
            output.append(f"baseline manifest lacks {required}")

    required_files = (
        "integrations/reference_attention.py",
        "integrations/vllm/allocation_contract.py",
        "integrations/vllm/check_install.py",
        "integrations/vllm/PATCH-CONTRACT.md",
        "kernels/ABI.md",
        "kernels/build.py",
        "kernels/probe_r0_d128.py",
        "integrations/vllm/check_plugin.py",
        "results/PAPER-MAP.md",
        "scripts/validate_release.py",
    )
    for relative in required_files:
        if not (ROOT / relative).is_file():
            output.append(f"missing protocol file: {relative}")
    return output


def main() -> int:
    found = errors()
    if found:
        for error in found:
            print(f"ERROR: {error}")
        return 1
    print("UltraVec-KV protocol: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
