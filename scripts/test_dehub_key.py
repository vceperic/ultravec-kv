#!/usr/bin/env python3
"""The de-hub key head: fit, split and byte accounting."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dehub_key  # noqa: E402


HUBS = torch.linalg.qr(torch.randn(128, 4, generator=torch.Generator().manual_seed(99)))[0].T


def keys_with_hubs(layers=2, tokens=512, heads=2, d=128, seed=0) -> torch.Tensor:
    """Rows dominated by a few fixed directions (HUBS), as post-RoPE keys are."""
    g = torch.Generator().manual_seed(seed)
    weights = torch.randn(layers, tokens, heads, 4, generator=g) * torch.tensor([20.0, 12.0, 8.0, 5.0])
    return weights @ HUBS + torch.randn(layers, tokens, heads, d, generator=g)


class Fit(unittest.TestCase):
    def test_basis_is_orthonormal_and_finds_the_hubs(self) -> None:
        k = keys_with_hubs()
        head = dehub_key.fit(k)
        b = head.basis[0, 0]
        torch.testing.assert_close(b.T @ b, torch.eye(128), atol=1e-5, rtol=0)
        unit = k / k.norm(dim=-1, keepdim=True)
        captured = (torch.einsum("lthi,lhir->lthr", unit, head.basis[..., :4]) ** 2).sum(-1).mean()
        by_hubs = ((unit @ HUBS.T) ** 2).sum(-1).mean()
        self.assertGreaterEqual(float(captured), float(by_hubs) - 1e-6)  # PCA is optimal at rank 4

    def test_split_is_exact_up_to_the_head_quantizer(self) -> None:
        k = keys_with_hubs(seed=1)
        head = dehub_key.fit(k)
        norm, head_part, resid = dehub_key.split(k, head, 8)
        unit = k / k.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(head_part + resid, unit, atol=1e-6, rtol=0)
        torch.testing.assert_close(norm, k.norm(dim=-1, keepdim=True).to(torch.float16).float())
        # the residual of the rows the head was fit on is small next to the unit row
        self.assertLess(float(resid.norm(dim=-1).mean()), 0.5)

    def test_frozen_head_on_new_rows(self) -> None:
        fit_rows, new_rows = keys_with_hubs(seed=2), keys_with_hubs(seed=3)
        head = dehub_key.fit(fit_rows)
        _, head_part, resid = dehub_key.split(new_rows, head, 8)
        self.assertTrue(bool(torch.isfinite(head_part).all() and torch.isfinite(resid).all()))


class Bytes(unittest.TestCase):
    def test_key_and_basis_bytes(self) -> None:
        # norm 2 + head 8 + residual record (32 emission + 1 start + 4 gains)
        self.assertEqual(dehub_key.key_bytes(8, 2, 6), 47)
        self.assertEqual(dehub_key.key_bytes(16, 4, 6), 87)
        self.assertEqual(dehub_key.basis_bytes(8), 2 * 8 * 128 + 32)


if __name__ == "__main__":
    unittest.main()
