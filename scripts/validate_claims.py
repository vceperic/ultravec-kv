#!/usr/bin/env python3
"""Fail closed when a paper claim lacks clean, immutable evidence."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "results/claims.toml"


def validate(strict: bool = False) -> list[str]:
    with CLAIMS.open("rb") as handle:
        claims = tomllib.load(handle)
    errors: list[str] = []
    if claims.get("schema_version") != 1 or not isinstance(claims.get("claim"), list):
        return ["results/claims.toml has an unsupported schema"]
    identifiers = [claim.get("id") for claim in claims["claim"]]
    if len(identifiers) != len(set(identifiers)) or any(not value for value in identifiers):
        errors.append("claim IDs must be present and unique")
    enabled = []
    for claim in claims["claim"]:
        if not isinstance(claim.get("enabled"), bool):
            errors.append(f"claim {claim.get('id')}: enabled must be boolean")
            continue
        required = claim.get("required_experiments")
        if not isinstance(required, list) or not required:
            errors.append(f"claim {claim.get('id')}: required_experiments must be non-empty")
            continue
        if not claim.get("enabled"):
            continue
        enabled.append(claim["id"])
        for experiment in required:
            bundle = ROOT / "results/generated" / experiment
            manifest_path = bundle / "manifest.json"
            if not manifest_path.is_file():
                errors.append(f"claim {claim['id']}: missing bundle {experiment}")
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as error:
                errors.append(f"claim {claim['id']}: invalid {manifest_path}: {error}")
                continue
            if manifest.get("status") != "validated-clean-evidence":
                errors.append(f"claim {claim['id']}: {experiment} is not validated clean evidence")
            if manifest.get("experiment") != experiment:
                errors.append(f"claim {claim['id']}: bundle ID mismatch for {experiment}")
            for key in (
                "command", "seed", "computation_sha256", "model_revisions",
                "dataset_revisions", "calibration_sha256", "hardware", "environment",
            ):
                if manifest.get(key) in (None, "", [], {}):
                    errors.append(f"claim {claim['id']}: {experiment} lacks {key}")
    if claims.get("status") == "implementation-only-no-validated-paper-evidence" and enabled:
        errors.append("implementation-only status cannot have enabled claims")
    if strict:
        primary = {
            "unified_value_codec_quality",
            "longctx_task_noninferiority",
            "unified_trellis_kernels",
            "sparse_rescue_two_model_quality",
        }
        missing = primary - set(enabled)
        if missing:
            errors.append(f"strict release lacks enabled primary claims: {sorted(missing)}")
        for manifest in (
            ROOT / "baselines/manifest.toml",
            ROOT / "datasets/manifest.toml",
            ROOT / "configs/models.toml",
        ):
            if "PIN_" in manifest.read_text(encoding="utf-8"):
                errors.append(f"strict release contains unresolved pins: {manifest.relative_to(ROOT)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    errors = validate(args.strict)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    mode = "strict evidence" if args.strict else "claim schema"
    print(f"UltraVec-KV {mode}: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
