#!/usr/bin/env python3
"""The long-context evaluation harness (kv_longctx_eval.py) on a tiny random model, on the
CPU: the bf16 arm reproduces Hugging Face `generate`, KIVI's decode path with an identity
quantizer reproduces the bf16 arm (with and without a sliding window), the arm cache's
write rule, the tiered attention at an offset, and RULER's scoring."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kivi_port  # noqa: E402

HAVE_HF = importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("datasets") is not None


class TieredOffset(unittest.TestCase):
    def test_offset_queries_with_a_sliding_window_match_an_explicit_loop(self) -> None:
        g = torch.Generator().manual_seed(7)
        heads, kv_heads, tokens, d, window, slide, q = 4, 2, 45, 16, 8, 20, 6
        query = torch.randn(1, heads, q, d, generator=g, dtype=torch.float64)
        k, v, kq, vq = (torch.randn(1, kv_heads, tokens, d, generator=g, dtype=torch.float64) for _ in range(4))
        combos = [(True, True), (True, False), (False, False)]
        key = torch.cat([kq if a else k for a, _ in combos], dim=2)
        value = torch.cat([vq if b else v for _, b in combos], dim=2)
        got = kivi_port.tiered_attention(query, key, value, tokens, combos, window, window, d ** -0.5, chunk=4,
                                         query_offset=tokens - q, sliding_window=slide)
        for qi in range(q):
            i = tokens - q + qi
            for h in range(heads):
                kh = h // (heads // kv_heads)
                js = [j for j in range(i + 1) if j > i - slide]
                rk = torch.stack([kq[0, kh, j] if j < i // window * window else k[0, kh, j] for j in js])
                rv = torch.stack([vq[0, kh, j] if j < i - window else v[0, kh, j] for j in js])
                w = torch.softmax(rk @ query[0, h, qi] * d ** -0.5, dim=0)
                torch.testing.assert_close(got[0, qi, h], w @ rv, rtol=1e-10, atol=1e-10)


@unittest.skipUnless(HAVE_HF, "the scorer lives in the harness module, which needs transformers")
class Scoring(unittest.TestCase):
    def test_ruler_metrics(self) -> None:
        import kv_longctx_eval as ev
        self.assertEqual(ev.score("niah_multivalue", "1, 2 and 4", ["1", "2", "3", "4"]), 75.0)
        self.assertEqual(ev.score("qa_1", "It was Paris.", ["paris", "Lyon"]), 100.0)
        self.assertEqual(ev.postprocess("  a\x01b \n"), "a\nb")


@unittest.skipUnless(HAVE_HF, "the harness needs transformers")
class Harness(unittest.TestCase):
    def setUp(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM
        torch.manual_seed(0)
        self.llama = LlamaForCausalLM(LlamaConfig(
            vocab_size=101, hidden_size=128, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=1024, eos_token_id=100)).eval().double()
        self.mistral = MistralForCausalLM(MistralConfig(
            vocab_size=101, hidden_size=128, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=1024, sliding_window=96, eos_token_id=100)).eval().double()
        for m in (self.llama, self.mistral):
            m.config._attn_implementation = "sdpa"
            m.generation_config.eos_token_id = 100

    def context(self, model, ids, cut):
        from transformers.cache_utils import DynamicCache
        import kv_longctx_eval as ev
        base = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=ids[:, :cut], past_key_values=base, use_cache=True)
        return ev.context_rows(base)

    def test_bf16_arm_equals_generate(self) -> None:
        from transformers import GenerationConfig
        from transformers.cache_utils import DynamicCache
        import kv_longctx_eval as ev
        ids = torch.randint(0, 100, (1, 300))
        cut = 280
        keys, values = self.context(self.llama, ids, cut)
        ours = ev.run_arm(self.llama, "bf16", keys, values, ids[:, cut:], 24, {100}, None)
        pre = DynamicCache()
        with torch.no_grad():
            self.llama.model(input_ids=ids[:, :cut], past_key_values=pre, use_cache=True)
            config = GenerationConfig(max_new_tokens=24, do_sample=False, eos_token_id=[100], pad_token_id=100)
            same = self.llama.generate(input_ids=ids, past_key_values=pre, generation_config=config)
            plain = self.llama.generate(input_ids=ids, generation_config=config)
        self.assertEqual(same[0, ids.shape[1]:].tolist(), ours)
        self.assertEqual(plain[0, ids.shape[1]:].tolist(), ours)

    def test_kivi_path_with_identity_quantizer_equals_bf16(self) -> None:
        import kv_longctx_eval as ev
        identity_k = lambda k, bits, group=32, block=128: k.float()
        identity_v = lambda v, bits, group=32: v.float()
        for model, length in ((self.llama, 330), (self.mistral, 330)):   # past 128-blocks; past Mistral's window
            ids = torch.randint(0, 100, (1, length))
            cut = length - 20
            keys, values = self.context(model, ids, cut)
            want = ev.run_arm(model, "bf16", keys, values, ids[:, cut:], 30, {100}, None)
            with mock.patch.object(kivi_port, "quantize_keys", identity_k), mock.patch.object(kivi_port, "quantize_values", identity_v):
                got = ev.run_arm(model, "kivi4", keys, values, ids[:, cut:], 30, {100}, None)
            self.assertEqual(got, want, type(model).__name__)
            self.assertEqual(model.config._attn_implementation, "sdpa")

    def test_kivi_path_quantizes(self) -> None:
        import kv_longctx_eval as ev
        ids = torch.randint(0, 100, (1, 330))
        keys, values = self.context(self.llama, ids, 310)
        cache = ev.build_cache("kivi2", keys, values)
        # a completed block's keys and every value are KIVI-quantized; the open block's keys are not
        self.assertFalse(torch.equal(cache.qk[0][:, :, :256], keys[0:1, :, :256]))
        self.assertTrue(torch.equal(cache.qk[0][:, :, 256:], keys[0:1, :, 256:]))
        self.assertFalse(torch.equal(cache.qv[0], values[0:1]))

    def test_arm_cache_writes_quantized_rows_after_the_call(self) -> None:
        import kv_longctx_eval as ev
        ids = torch.randint(0, 100, (1, 120))
        keys, values = self.context(self.llama, ids, 100)
        quantized = (keys + 1.0, values + 1.0)
        seen = {}

        def quantize(k, v):
            seen["rows"] = k.shape[2]
            return k * 0, v * 0
        cache = ev.build_cache("fp8", keys, values, quantized)
        cache.quantize = quantize
        before = cache.layers[0].keys[0, :, :100].clone()
        with torch.no_grad():
            self.llama(input_ids=ids[:, 100:], past_key_values=cache, use_cache=True)
        stored_during = cache.layers[0].keys[0, :, 100:].clone()
        cache.finalize()
        self.assertEqual(seen["rows"], 20)
        self.assertTrue(bool(stored_during.abs().sum() > 0))                       # the call saw its own rows unquantized
        self.assertTrue(torch.equal(cache.layers[0].keys[0, :, 100:], torch.zeros_like(stored_during)))
        self.assertTrue(torch.equal(cache.layers[0].keys[0, :, :100], before))     # context rows are the arm's


@unittest.skipUnless(HAVE_HF, "the harness needs transformers")
class RowwiseBlocks(unittest.TestCase):
    def test_layer_blocks_give_the_same_rows(self) -> None:
        import tempfile
        import kv_longctx_eval as ev
        torch.manual_seed(1)
        keys = (torch.randn(6, 4, 50, 128) * 3).to(torch.bfloat16)
        values = torch.randn(6, 4, 50, 128).to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as work:
            for arm in ev.ROWWISE_ARMS:
                quantize = ev.make_quantizer(arm, 42, Path(work))
                whole = quantize(keys, values)
                with mock.patch.object(ev, "ROW_BLOCK", 2 * 4 * 50 + 7):      # blocks of two layers
                    blocks = quantize(keys, values)
                for a, b in zip(whole, blocks):
                    self.assertTrue(torch.equal(a, b), arm)
                self.assertFalse(torch.equal(whole[1], values), arm)


class DriverCores(unittest.TestCase):
    def test_cores_per_cell_and_order(self) -> None:
        import tempfile
        import run_longctx_5090 as drv
        with tempfile.TemporaryDirectory() as t:
            wide = Path(t) / "cpus"
            wide.write_text("0,2,4\n")
            with mock.patch.object(drv, "CPUS_FILE", wide):
                with mock.patch.object(drv, "shared_job_running", return_value=True):
                    self.assertEqual(drv.cell_cpus([24], {0, 2, 4, 24}), [24])
                with mock.patch.object(drv, "shared_job_running", return_value=False):
                    self.assertEqual(drv.cell_cpus([24], {0, 2, 4, 24}), [0, 2, 4])
                    with self.assertRaises(SystemExit):
                        drv.cell_cpus([24], {0, 24})
            with mock.patch.object(drv, "CPUS_FILE", Path(t) / "absent"), \
                    mock.patch.object(drv, "shared_job_running", return_value=False):
                self.assertEqual(drv.cell_cpus([24], {24}), [24])
        models = list(drv.quality_models().values())
        order = [(length, m.tag) for length, m in drv.cell_order(models)]
        self.assertEqual([length for length, _ in order], sorted(length for length, _ in order))
        self.assertEqual(order[-2:], [(16384, "Qwen2.5-7B-Instruct"), (32768, "Qwen2.5-7B-Instruct")])
        self.assertEqual(len(order), 8)


class Sizing(unittest.TestCase):
    def test_counts_rule(self) -> None:
        import datetime as dt
        import longctx_sizing as sz
        start = dt.datetime(2026, 11, 8, 10, tzinfo=dt.UTC)
        never = start + dt.timedelta(days=30)
        # one minute per sample per task in every cell: N everywhere costs 8N minutes
        cost = {name: {"base": 60.0, "wide": 30.0, "fixed": 0.0} for name in sz.ORDER}
        self.assertEqual(sz.choose(cost, start, never, cap=8 * 30 / 60), sz.counts(30))
        # spare budget goes to the three 8K cells, in VALUES steps
        self.assertEqual(sz.choose(cost, start, never, cap=(8 * 30 + 3 * 10) / 60), sz.counts(30, n8=40))
        # 20 does not fit everywhere: 20 elsewhere and 32K at what fits
        self.assertEqual(sz.choose(cost, start, never, cap=(7 * 20 + 12) / 60), sz.counts(20, n32=12))
        # a cell starting after the widening runs at the wide rate
        hours, rows = sz.simulate(cost, sz.counts(20), start, start + dt.timedelta(minutes=20 * 6))
        self.assertEqual([r["cores"] for r in rows], ["base"] * 6 + ["wide"] * 2)
        self.assertAlmostEqual(hours, (6 * 20 + 2 * 10) / 60)


if __name__ == "__main__":
    unittest.main()
