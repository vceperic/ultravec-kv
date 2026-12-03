#!/usr/bin/env python3
"""The KIVI replay arm: the cache-state rule against KIVI's decode loop, the tiered
attention against an explicit per-query computation, the quantizer against KIVI's own
code (when ULTRAVEC_KIVI_SOURCE names a checkout of the pinned revision), and the
transformers wiring against a per-position brute force (when transformers is present)."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kivi_port  # noqa: E402


def kivi_decode_states(prefill: int, steps: int, residual: int) -> dict[int, tuple[set[int], set[int]]]:
    """Token-index bookkeeping of models/llama_kivi.py (pinned revision): for every decode
    position, the tokens whose key and whose value that step reads quantized."""
    if prefill % residual:
        key_quant, key_full = set(range(prefill - prefill % residual)), list(range(prefill - prefill % residual, prefill))
    else:
        key_quant, key_full = set(range(prefill)), []
    if prefill <= residual:
        value_quant, value_full = set(), list(range(prefill))
    else:
        value_quant, value_full = set(range(prefill - residual)), list(range(prefill - residual, prefill))
    states = {}
    for i in range(prefill, prefill + steps):
        key_full.append(i)
        value_full.append(i)
        states[i] = (set(key_quant), set(value_quant))   # attention happens here
        if len(key_full) == residual:
            key_quant |= set(key_full)
            key_full = []
        if len(value_full) > residual:
            assert len(value_full) == residual + 1
            value_quant.add(value_full.pop(0))
    return states


class WindowRule(unittest.TestCase):
    def test_rule_is_kivis_decode_state_for_every_prefill(self) -> None:
        residual = 8
        for prefill in (0, 1, 7, 8, 9, 16, 23):
            for i, (keys, values) in kivi_decode_states(prefill, 40, residual).items():
                ii, j = torch.tensor([[i]]), torch.arange(i + 1)[None, :]
                kq, vq, _ = kivi_port.selection(ii, j, residual, residual)
                self.assertEqual(set(torch.nonzero(kq[0]).flatten().tolist()), keys, (prefill, i))
                self.assertEqual(set(torch.nonzero(vq[0]).flatten().tolist()), values, (prefill, i))

    def test_equal_windows_use_three_copies(self) -> None:
        self.assertEqual(kivi_port.blocks(64, 8, 8), [(True, True), (True, False), (False, False)])


class TieredAttention(unittest.TestCase):
    def test_matches_an_explicit_per_query_attention(self) -> None:
        g = torch.Generator().manual_seed(3)
        heads, kv_heads, tokens, d, window = 4, 2, 37, 16, 8
        q = torch.randn(1, heads, tokens, d, generator=g, dtype=torch.float64)
        k, v = (torch.randn(1, kv_heads, tokens, d, generator=g, dtype=torch.float64) for _ in range(2))
        kq, vq = (torch.randn(1, kv_heads, tokens, d, generator=g, dtype=torch.float64) for _ in range(2))
        combos = kivi_port.blocks(tokens, window, window)
        key = torch.cat([kq if a else k for a, _ in combos], dim=2)
        value = torch.cat([vq if b else v for _, b in combos], dim=2)
        got = kivi_port.tiered_attention(q, key, value, tokens, combos, window, window, d ** -0.5, chunk=5)
        for i in range(tokens):
            for h in range(heads):
                kh = h // (heads // kv_heads)
                rows_k = torch.stack([kq[0, kh, j] if j < i // window * window else k[0, kh, j] for j in range(i + 1)])
                rows_v = torch.stack([vq[0, kh, j] if j < i - window else v[0, kh, j] for j in range(i + 1)])
                w = torch.softmax(rows_k @ q[0, h, i] * d ** -0.5, dim=0)
                torch.testing.assert_close(got[0, i, h], w @ rows_v, rtol=1e-10, atol=1e-10)


class Quantizer(unittest.TestCase):
    def test_row_bytes_follow_the_paper_configuration(self) -> None:
        self.assertEqual(kivi_port.row_bytes(2, 128), (48, 48))
        self.assertEqual(kivi_port.row_bytes(4, 128), (80, 80))

    def test_keys_outside_a_completed_block_are_left_alone(self) -> None:
        k = torch.randn(2, 300, 3, 128).to(torch.bfloat16)
        out = kivi_port.quantize_keys(k, 2)
        self.assertTrue(torch.equal(out[:, 256:], k[:, 256:].float()))
        self.assertFalse(torch.equal(out[:, :256], k[:, :256].float()))

    @unittest.skipUnless(os.environ.get("ULTRAVEC_KIVI_SOURCE"), "set ULTRAVEC_KIVI_SOURCE to a KIVI checkout")
    def test_codes_match_kivis_own_quantizer(self) -> None:
        if importlib.util.find_spec("triton") is None:
            self.skipTest("KIVI's quant/new_pack.py imports triton")
        path = Path(os.environ["ULTRAVEC_KIVI_SOURCE"]) / "quant/new_pack.py"
        spec = importlib.util.spec_from_file_location("kivi_new_pack", path)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        g = torch.Generator().manual_seed(11)
        layers, tokens, heads, d = 2, 256, 3, 128
        x = (torch.randn(layers, tokens, heads, d, generator=g) * torch.logspace(-2, 1, d)).to(torch.bfloat16)
        x[..., 5] *= 40.0
        for bits in (2, 4):
            # keys: KIVI's [B, nh, T, D] with groups along T
            kref = x.to(torch.float16).permute(0, 2, 1, 3).contiguous()
            code, scale, mn = ref.quant_and_pack_kcache(kref, kivi_port.GROUP, bits)
            ref_codes = ref.unpack_tensor(code, bits, pack_dim=2).to(torch.int32)
            x16 = x.to(torch.float16).reshape(layers, tokens // kivi_port.GROUP, kivi_port.GROUP, heads, d)
            mine, s16, m16 = kivi_port.group_quantize(x16, bits, dim=2)
            mine = mine.reshape(layers, tokens, heads, d).permute(0, 2, 1, 3)
            self.assertTrue(torch.equal(mine, ref_codes), f"key codes differ at {bits} bits")
            self.assertTrue(torch.equal(s16.permute(0, 3, 1, 2, 4).reshape(scale.shape), scale))
            self.assertTrue(torch.equal(m16.permute(0, 3, 1, 2, 4).reshape(mn.shape), mn))
            # values: per token, groups along D
            vref = x.to(torch.float16).permute(0, 2, 1, 3).contiguous()
            code, scale, mn = ref.quant_and_pack_vcache(vref, kivi_port.GROUP, bits)
            ref_codes = ref.unpack_tensor(code, bits, pack_dim=3).to(torch.int32)
            v16 = x.to(torch.float16).reshape(layers, tokens, heads, d // kivi_port.GROUP, kivi_port.GROUP)
            mine, s16, m16 = kivi_port.group_quantize(v16, bits, dim=4)
            mine = mine.reshape(layers, tokens, heads, d).permute(0, 2, 1, 3)
            self.assertTrue(torch.equal(mine, ref_codes), f"value codes differ at {bits} bits")
            self.assertTrue(torch.equal(s16.permute(0, 2, 1, 3, 4).reshape(scale.shape), scale))


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("datasets"),
                     "the replay driver needs transformers and datasets")
class ReplayWiring(unittest.TestCase):
    def test_tiered_replay_equals_a_per_position_brute_force(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM
        import kv_quality_unified as replay

        torch.manual_seed(0)
        config = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
        config._attn_implementation = "sdpa"
        model = LlamaForCausalLM(config).eval().double()
        tokens, window = 29, 4
        ids = torch.randint(0, 97, (1, tokens))
        with torch.no_grad():
            _, _, base_logp, cache = replay.forward_stats(model, ids)
        layers = len(cache)
        k = [cache[l][0] for l in range(layers)]
        v = [cache[l][1] for l in range(layers)]
        kq = [x + 0.3 * torch.randn_like(x) for x in k]
        vq = [x + 0.3 * torch.randn_like(x) for x in v]
        tiers = kivi_port.TieredRows(torch.empty(0), window, window)
        combos = kivi_port.blocks(tokens, window, window)
        tiered = replay.TieredReplayCache(list(zip(kq, vq)), list(zip(k, v)), combos)
        with torch.no_grad(), replay.tiered_attention(model, tokens, tiers, combos):
            _, _, got, _ = replay.forward_stats(model, ids, tiered)
        self.assertEqual(model.config._attn_implementation, "sdpa")
        for i in range(tokens - 1):
            keys = [torch.where((torch.arange(i + 1) < i // window * window)[None, None, :, None], kq[l][:, :, :i + 1], k[l][:, :, :i + 1]) for l in range(layers)]
            values = [torch.where((torch.arange(i + 1) < i - window)[None, None, :, None], vq[l][:, :, :i + 1], v[l][:, :, :i + 1]) for l in range(layers)]
            prefix = torch.cat((ids[:, :i + 1], ids[:, i + 1:i + 2]), dim=1)
            with torch.no_grad():
                _, _, want, _ = replay.forward_stats(model, prefix, replay.ReplayCache(
                    [torch.cat((x, x[:, :, -1:]), dim=2) for x in keys],
                    [torch.cat((x, x[:, :, -1:]), dim=2) for x in values]))
            torch.testing.assert_close(got[i], want[i], rtol=1e-9, atol=1e-9)
        self.assertFalse(torch.allclose(got, base_logp))


if __name__ == "__main__":
    unittest.main()
