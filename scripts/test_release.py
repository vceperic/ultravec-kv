from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/validate_release.py"
SPEC = importlib.util.spec_from_file_location("validate_release", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ReleaseTests(unittest.TestCase):
    def test_credential_patterns_reject_examples(self) -> None:
        self.assertTrue(MODULE.FORBIDDEN["private key"].search("BEGIN PRIVATE KEY"))
        self.assertTrue(MODULE.FORBIDDEN["AWS access key"].search("AKIA1234567890ABCDEF"))

    def test_current_tree_passes(self) -> None:
        self.assertEqual(MODULE.release_errors(), [])

    def test_release_surface_keeps_evidence_and_excludes_scratch(self) -> None:
        files = {path.relative_to(ROOT) for path in MODULE.release_files()}
        self.assertIn(
            Path(
                "results/generated/native-s8/"
                "summary.json"
            ),
            files,
        )
        self.assertNotIn(
            Path("results/runs/production-validation-20260816T000000Z/manifest.json"), files
        )


if __name__ == "__main__":
    unittest.main()
