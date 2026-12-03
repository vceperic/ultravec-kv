#!/usr/bin/env python3
"""Ensure committed evidence does not carry authoring-machine paths.

Retained bundles record the commands that produced them. Those commands must name
the artifact root as "." and external checkouts by variable name; an absolute
path identifies the machine and checkout the evidence was produced on, which
is exactly what a public release must not ship.
"""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Absolute paths that identify the machine the evidence was produced on. Kept
# generic on purpose: naming a specific checkout root here would publish it.
FORBIDDEN = re.compile(
    r"""(
          /(home|root|Users)/                    # a user's home directory
        | /\.[A-Za-z0-9_-]+/worktrees/           # a nested worktree layout
        | /tmp/[A-Za-z0-9_.-]*worktree           # an ephemeral worktree
        | -----BEGIN\ (RSA\ |OPENSSH\ |EC\ )?PRIVATE\ KEY
        | /(opt|srv|mnt|media)/[A-Za-z0-9_.-]+/  # another project's install prefix
    )""",
    re.VERBOSE,
)


def tracked_files() -> list[Path]:
    """Only shipped files; fall back to source-archive contents without Git."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", "."], cwd=ROOT, capture_output=True, check=False
    )
    if out.returncode == 0 and out.stdout:
        return [ROOT / raw.decode() for raw in out.stdout.split(b"\0") if raw]
    excluded = {".git", "target", "build", "__pycache__", ".pytest_cache", "runs"}
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not excluded.intersection(path.relative_to(ROOT).parts)
    ]


class BundleHygiene(unittest.TestCase):
    def test_no_machine_paths_in_tracked_files(self) -> None:
        offenders: list[str] = []
        for path in tracked_files():
            # These files state the patterns they forbid, so they contain them.
            if path.name in {"test_bundle_hygiene.py", "validate_release.py", "test_release.py", "ci.yml"}:
                continue
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # binary -- nothing to leak in text form
            for number, line in enumerate(text.splitlines(), start=1):
                if FORBIDDEN.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{number}")
        self.assertEqual(
            offenders,
            [],
            "tracked files carry authoring-machine paths; a runner that writes evidence "
            "must normalize the artifact root to '.' and external checkouts to "
            "their variable names at the point of write:\n  " + "\n  ".join(offenders[:40]),
        )

    def test_forbidden_pattern_catches_the_shapes_it_names(self) -> None:
        for sample in (
            "--output /work/.tool/worktrees/x/results",
            "/tmp/some-worktree/checkout",
            "/home/someone/checkout",
            "/root/.cache/huggingface",
            "618753, /opt/some-env/bin/python, 3242 MiB",
        ):
            self.assertIsNotNone(FORBIDDEN.search(sample), sample)
        for clean in ("--output ./results/generated/x", "--source <SOURCE_DIR>",
                      "&& rm -rf /var/lib/apt/lists/*", "an OpenAI-compatible serving endpoint",
                      ):
            self.assertIsNone(FORBIDDEN.search(clean), clean)


if __name__ == "__main__":
    unittest.main()
