from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/reproduce.py"
SPEC = importlib.util.spec_from_file_location("reproduce", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ReproduceTests(unittest.TestCase):
    def test_expansion_rejects_cycles(self) -> None:
        tiers = {"a": {"steps": [{"tier": "b"}]}, "b": {"steps": [{"tier": "a"}]}}
        with self.assertRaises(MODULE.GateError):
            MODULE.expand_steps("a", tiers)


if __name__ == "__main__":
    unittest.main()
