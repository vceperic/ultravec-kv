#!/usr/bin/env python3
"""Release-hygiene gate: machine paths, private addresses and credential shapes."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
# Result bundles under results/generated are shipped and are scanned like everything else.
SKIP_PARTS = {"target", "build", "__pycache__", "runs"}
FORBIDDEN = {
    # Absolute paths that identify the authoring machine, stated generically so that no
    # machine or checkout name appears in the release. /var/lib is excluded: Dockerfiles
    # legitimately clean /var/lib/apt. Names specific to one machine come from
    # ULTRAVEC_RELEASE_DENY at release time (see below).
    "home directory path": re.compile(r"/(?:home|root|Users)/"),
    "nested worktree path": re.compile(r"/\.[A-Za-z0-9_-]+/worktrees/"),
    "ephemeral worktree path": re.compile(r"/tmp/[A-Za-z0-9_.-]*worktree"),
    "machine-local install path": re.compile(r"/(?:opt|srv|mnt|media)/[A-Za-z0-9_.-]+/"),
    "private IPv4 address": re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"),
    "private key": re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "GitHub fine-grained token": re.compile(r"github_pat_[A-Za-z0-9_]{50,}"),
    "HuggingFace token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "Slack token": re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    # A quoted long literal after a secret-like key name. Unquoted is left alone: it is almost
    # always an expression (`resident_bytes_per_token = page_bytes / 16`).
    "assigned secret literal": re.compile(
        r"""(?i)(?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*["'][A-Za-z0-9_\-]{20,}["']"""),
}
# Result files record the evaluated models' answers verbatim; a model may write a dotted
# number that looks like a private IPv4 address, which says nothing about the release.
ANSWER_TEXT_RULES = {"private IPv4 address"}
ANSWER_FILE_SUFFIX = ".jsonl"


def deny_list() -> list[re.Pattern]:
    """Extra case-insensitive patterns from ULTRAVEC_RELEASE_DENY (comma separated): names
    specific to one machine, which therefore cannot be written down here."""
    raw = os.environ.get("ULTRAVEC_RELEASE_DENY", "")
    return [re.compile(term.strip(), re.IGNORECASE) for term in raw.split(",") if term.strip()]


def release_files() -> list[Path]:
    """Return the files Git tracks or would admit (not ignored)."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "--", "."],
            text=True, capture_output=True, check=False,
        )
    except FileNotFoundError:   # no git on this machine
        completed = None
    if completed is not None and completed.returncode == 0:
        return sorted(
            ROOT / relative
            for relative in completed.stdout.splitlines()
            if (ROOT / relative).is_file()
        )
    # Without a Git index (a source archive), scan the filesystem.
    return sorted(path for path in ROOT.rglob("*") if path.is_file())


def release_errors() -> list[str]:
    errors: list[str] = []
    required = (
        ".dockerignore", ".gitignore", "CITATION.cff", "Dockerfile",
        "DERIVATION.md", "LICENSE", "NOTICE", "README.md", "RELEASE.md",
        "Cargo.lock", "rust-toolchain.toml",
    )
    for relative in required:
        if not (ROOT / relative).is_file():
            errors.append(f"missing release file: {relative}")
    # The artifact may be its own repository, but not one nested inside another checkout.
    if (ROOT / ".git").exists() and any((parent / ".git").exists() for parent in ROOT.parents):
        errors.append("artifact is a Git repository nested inside another Git repository")
    with (ROOT / "Cargo.toml").open("rb") as handle:
        cargo = tomllib.load(handle)
    if cargo.get("package", {}).get("license") != "MIT":
        errors.append("Cargo package license is not MIT")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if "license: MIT" not in citation:
        errors.append("CITATION.cff license is not MIT")
    for field in ("repository-code:", "date-released:"):  # the repository is public (RELEASE.md step 5)
        if field not in citation:
            errors.append(f"CITATION.cff lacks {field[:-1]}")
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for marker in (
        "/target/", "/results/runs/", "__pycache__/", "*.pyc",
    ):
        if marker not in ignore:
            errors.append(f".gitignore lacks {marker}")
    denied = deny_list()
    for path in release_files():
        if any(part in SKIP_PARTS for part in path.relative_to(ROOT).parts):
            continue
        if path.name in {"validate_release.py", "test_release.py", "test_bundle_hygiene.py", "ci.yml"}:
            # These files necessarily contain the detector patterns and
            # synthetic negative fixtures.
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for description, pattern in FORBIDDEN.items():
            if path.suffix == ANSWER_FILE_SUFFIX and description in ANSWER_TEXT_RULES:
                continue
            if pattern.search(text):
                errors.append(f"{path.relative_to(ROOT)} contains {description}")
        for pattern in denied:
            if pattern.search(text):
                errors.append(f"{path.relative_to(ROOT)} contains a denied name ({pattern.pattern})")
    return errors


def main() -> int:
    errors = release_errors()
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("UltraVec-KV release hygiene: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
