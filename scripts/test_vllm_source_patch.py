#!/usr/bin/env python3
"""Test the idempotent vLLM 0.20 cache-dtype source seam."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "integrations/vllm/patch_vllm_source.py"
SPEC = importlib.util.spec_from_file_location("patch_vllm_source", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_tree(root: Path, contents: dict[str, str]) -> None:
    for relative, text in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class VllmSourcePatchTests(unittest.TestCase):
    def test_apply_and_check_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_tree(root, {rel: before for rel, (before, _) in MODULE.PATCHES.items()})
            applicable = MODULE.patch_source(root, check_only=True)
            self.assertTrue(all(state.startswith("applicable:") for state in applicable))
            patched = MODULE.patch_source(root, check_only=False)
            self.assertTrue(all(state.startswith("patched:") for state in patched))
            again = MODULE.patch_source(root, check_only=False)
            self.assertEqual(patched, again)
            for relative in MODULE.PATCHES:
                source = (root / relative).read_text(encoding="utf-8")
                for dtype in MODULE.CACHE_DTYPES:
                    self.assertEqual(source.count(f'"{dtype}"'), 1)

    def test_other_dtype_strings_do_not_duplicate_the_seam(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extra = {rel: line.format("ultravec_custom") for rel, line in MODULE.LINE_FORMATS.items()}
            write_tree(root, {rel: after + extra[rel] for rel, (_, after) in MODULE.PATCHES.items()})
            for check_only in (True, False):
                states = MODULE.patch_source(root, check_only=check_only)
                self.assertTrue(all(state.startswith("patched:") for state in states))
            for relative in MODULE.PATCHES:
                source = (root / relative).read_text(encoding="utf-8")
                for entry in MODULE.ENTRIES[relative]:
                    self.assertEqual(source.count(entry), 1)

    def test_a_partially_registered_tree_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_tree(root, {
                rel: before + MODULE.ENTRIES[rel][0]
                for rel, (before, _) in MODULE.PATCHES.items()
            })
            with self.assertRaisesRegex(RuntimeError, "only some UltraVec dtypes"):
                MODULE.patch_source(root, check_only=True)

    def test_a_changed_seam_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_tree(root, {rel: "" for rel in MODULE.PATCHES})
            with self.assertRaisesRegex(RuntimeError, "seam changed"):
                MODULE.patch_source(root, check_only=True)


if __name__ == "__main__":
    unittest.main()
