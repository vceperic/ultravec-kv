from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "integrations/vllm/allocation_contract.py"
SPEC = importlib.util.spec_from_file_location("allocation_contract", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class AllocationContractTests(unittest.TestCase):
    def test_combined_page_shape_matches_ledger(self) -> None:
        report = {
            "logical_slot_bytes": 196,
            "physical_page_bytes": 3136,
        }
        shape = MODULE.shape_from_report(report, block_size=16, num_kv_heads=4, tokens=17)
        self.assertEqual(shape.tensor_shape, (2, 4, 3136))
        self.assertEqual(shape.allocated_bytes, 25088)

    def test_grouped_value_page_shape_matches_ledger(self) -> None:
        report = {
            "logical_slot_bytes": 212,
            "physical_page_bytes": 3392,
        }
        shape = MODULE.shape_from_report(report, block_size=16, num_kv_heads=4, tokens=17)
        self.assertEqual(shape.tensor_shape, (2, 4, 3392))
        self.assertEqual(shape.allocated_bytes, 27136)

    def test_alignment_rejects_non_power_of_two(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.align_up(7, 3)


if __name__ == "__main__":
    unittest.main()
