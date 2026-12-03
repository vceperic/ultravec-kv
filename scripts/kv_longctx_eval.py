#!/usr/bin/env python3
"""RULER long-context evaluation of the KV-cache rows (results/PREREG-longctx.md).

For every sample: the context part of the prompt is prefilled once in bf16 and shared;
per arm, the stored context cache is quantized with the replay's row codecs and arm rules
(`kv_quality_unified.apply_arm`), the query suffix (question plus answer prefix) is run in
one forward call against it, and greedy decoding follows. Tokens of the current forward
call attend to their own keys and values unquantized and are written to the cache under
the arm's rule when the call ends; KIVI's arms instead follow KIVI's own windows at every
position (kivi_port). Attention follows each model's definition, Mistral's 4,096-token
sliding window included.

Output: one JSON line per sample, with each arm's prediction, RULER score and timings under "arms".

Usage
  ULTRAVEC_KV_BIN=target/release/ultravec-kv python3 scripts/kv_longctx_eval.py \\
      --model mistralai/Mistral-7B-v0.1 --samples DIR/<tag>/<length> --num 25 --output out.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kivi_port  # noqa: E402
import kv_quality_unified as replay  # noqa: E402

TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
# RULER constants at the pinned commit: tokens to generate and the metric per task family
FAMILY = {t: ("niah" if t.startswith("niah") else "qa" if t.startswith("qa") else t) for t in TASKS}
TOKENS_TO_GENERATE = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}
# Where the question starts: the first character of each template's post-context text.
SPLIT_MARKER = {
    "niah": "\nWhat ",
    "vt": "\nQuestion: Find all variables",
    "cwe": "\nQuestion: What are the 10 most common words",
    "fwe": "\nQuestion: Do not provide any explanation.",
    "qa": "\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion:",
}
ARMS = ("bf16", "fp8", "kivi2", "kivi4", "tqk8v4b2", "tq4ncb2", "k8h+tv4m6", "k8h+v4hs8")
TRELLIS_ARMS = ("k8h+tv4m6",)
# arms whose codec is a function of each row alone: quantized a block of whole layers at a
# time (same rows, same bits), so a 32K context's f32 intermediates fit next to the model
ROWWISE_ARMS = ("fp8", "k8h+v4hs8")
ROW_BLOCK = 1 << 20


# ---------------------------------------------------------------- RULER scoring

def postprocess(pred: str) -> str:
    """RULER scripts/eval/evaluate.py: strip, non-printable characters to newlines."""
    return re.sub(r"[\x00-\x1f]", "\n", pred.strip()).strip()


def score(task: str, pred: str, refs: list[str]) -> float:
    """RULER string_match_all (NIAH, vt, cwe, fwe) or string_match_part (qa), in [0, 100]."""
    pred = pred.lower()
    hits = [1.0 if r.lower() in pred else 0.0 for r in refs]
    return 100.0 * (max(hits) if FAMILY[task] == "qa" else sum(hits) / len(hits))


# ---------------------------------------------------------------- caches

class ArmCache(DynamicCache):
    """A full (non-sliding) dynamic cache whose stored rows are the arm's quantized rows.
    During a forward call the call's own rows are stored in bf16, so the call attends to
    them unquantized; `finalize` then replaces them by their quantized form."""

    def __init__(self, arm: str, quantize):
        super().__init__()
        self.arm, self.quantize, self.pending = arm, quantize, None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        start = self.get_seq_length(layer_idx) if layer_idx < len(self.layers) else 0
        if self.pending is None:
            self.pending = (start, key.shape[-2])
        return super().update(key, value, layer_idx, cache_kwargs)

    def finalize(self) -> None:
        if self.pending is None:
            return
        start, n = self.pending
        self.pending = None
        if self.arm == "bf16":
            return
        keys = torch.stack([layer.keys[0, :, start:start + n] for layer in self.layers])      # [L, H, n, d]
        values = torch.stack([layer.values[0, :, start:start + n] for layer in self.layers])
        qk, qv = self.quantize(keys, values)
        for l, layer in enumerate(self.layers):
            layer.keys[0, :, start:start + n] = qk[l]
            layer.values[0, :, start:start + n] = qv[l]


def rows_of(keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """[L, H, n, d] keys and values -> the replay's layer-major [L*n*H, 2d] bf16 rows."""
    return torch.cat((keys.permute(0, 2, 1, 3), values.permute(0, 2, 1, 3)), dim=-1).reshape(-1, 2 * keys.shape[-1])


def unrows(rows: torch.Tensor, layers: int, n: int, heads: int, d: int):
    grid = rows.reshape(layers, n, heads, 2, d)
    return grid[:, :, :, 0].permute(0, 2, 1, 3), grid[:, :, :, 1].permute(0, 2, 1, 3)


def make_quantizer(arm: str, seed: int, work: Path):
    """A function quantizing [L, H, n, d] bf16 keys/values with the replay's row codec for a
    position-independent arm; returns bf16 tensors of the same shape."""
    def quantize(keys: torch.Tensor, values: torch.Tensor):
        layers, heads, n, d = keys.shape
        device = keys.device
        if arm in ROWWISE_ARMS:
            step = max(1, ROW_BLOCK // (n * heads))
            parts = []
            for l0 in range(0, layers, step):
                l1 = min(layers, l0 + step)
                out = replay.apply_arm(arm, rows_of(keys[l0:l1], values[l0:l1]), replay.KVShape(l1 - l0, n, heads, d),
                                       seed, work, {})
                parts.append(out.to(torch.bfloat16))
                del out
            return unrows(torch.cat(parts), layers, n, heads, d)
        rows = rows_of(keys, values)
        if arm in TRELLIS_ARMS:
            rows = rows.cpu()
        # a private directory per call: the next context's encode (prefetch thread) and the
        # current decode's per-call encodes run concurrently and must not share files
        with tempfile.TemporaryDirectory(dir=work) as private:
            out = replay.apply_arm(arm, rows, replay.KVShape(layers, n, heads, d), seed, Path(private), {})
        qk, qv = unrows(out.to(device=device, dtype=torch.bfloat16), layers, n, heads, d)
        return qk, qv
    return quantize


class KiviCache(DynamicCache):
    """KIVI's cache state: original rows (stored as the dynamic cache's own layers, so the
    model's bookkeeping sees an ordinary cache) and their KIVI-quantized copies; values are
    quantized per token as they arrive, keys per completed 128-token block. Which copy a
    query reads is KIVI's rule (kivi_port.selection), applied by `kivi_attention`."""

    def __init__(self, bits: int):
        super().__init__()
        self.bits, self.qk, self.qv, self.done = bits, [], [], []

    def update(self, key, value, layer_idx, cache_kwargs=None):
        keys, values = super().update(key, value, layer_idx, cache_kwargs)
        if layer_idx == len(self.qk):
            self.qk.append(keys.clone())
            self.qv.append(torch.empty_like(values))
            self.done.append(0)
        else:
            self.qk[layer_idx] = torch.cat((self.qk[layer_idx], key), dim=2)
            self.qv[layer_idx] = torch.cat((self.qv[layer_idx], torch.empty_like(value)), dim=2)
        total, n = keys.shape[2], key.shape[2]
        # values: per token, groups of 32 channels
        new_v = values[:, :, total - n:].permute(0, 2, 1, 3)                       # [1, n, H, d]
        self.qv[layer_idx][:, :, total - n:] = kivi_port.quantize_values(new_v, self.bits).permute(0, 2, 1, 3).to(values.dtype)
        # keys: every newly completed 128-token block, per channel in groups of 32 tokens
        complete = total // kivi_port.RESIDUAL * kivi_port.RESIDUAL
        if complete > self.done[layer_idx]:
            a = self.done[layer_idx]
            block = keys[:, :, a:complete].permute(0, 2, 1, 3)                      # [1, m, H, d]
            self.qk[layer_idx][:, :, a:complete] = kivi_port.quantize_keys(block, self.bits).permute(0, 2, 1, 3).to(keys.dtype)
            self.done[layer_idx] = complete
        return keys, values


KIVI_DECODE = "ultravec_kivi_decode"
_ACTIVE_KIVI: dict = {}


def kivi_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    """Queries at the last positions of the cache read, per earlier token, the quantized or the
    original key and value as KIVI's state selects (three copies, a mask per query), within the
    model's sliding window if it has one."""
    cache: KiviCache = _ACTIVE_KIVI["cache"]
    layer = module.layer_idx
    total, length = key.shape[2], query.shape[2]
    if length == 1:
        # One query at i = total - 1: its keys in the completed blocks (j < floor(i/R)*R) and its values
        # more than R back are the quantized copies; one mixed copy, attended exactly as the
        # bf16 arm's decode step is (the same SDPA call, no mask), within the sliding window.
        i = total - 1
        kb = i // kivi_port.RESIDUAL * kivi_port.RESIDUAL
        vb = max(i - kivi_port.RESIDUAL, 0)
        keys = torch.cat((cache.qk[layer][:, :, :kb], key[:, :, kb:]), dim=2)
        values = torch.cat((cache.qv[layer][:, :, :vb], value[:, :, vb:]), dim=2)
        if sliding_window is not None and total > sliding_window:
            keys, values = keys[:, :, total - sliding_window:], values[:, :, total - sliding_window:]
        return sdpa_attention_forward(module, query, keys, values, None, dropout=dropout, scaling=scaling)
    combos = [(True, True), (True, False), (False, False)]
    keys = torch.cat([cache.qk[layer] if a else key for a, _ in combos], dim=2)
    values = torch.cat([cache.qv[layer] if b else value for _, b in combos], dim=2)
    out = kivi_port.tiered_attention(query, keys, values, total, combos, kivi_port.RESIDUAL, kivi_port.RESIDUAL,
                                     scaling, query_offset=total - length, sliding_window=sliding_window)
    return out, None


AttentionInterface.register(KIVI_DECODE, kivi_attention)


# ---------------------------------------------------------------- generation

def split_prompt(tok, sample: dict, task: str):
    """Token ids of the whole prompt and the index where the query suffix starts."""
    prompt = sample["input"] + sample["answer_prefix"]
    marker = SPLIT_MARKER[FAMILY[task]]
    at = sample["input"].rfind(marker)
    if at <= 0:
        raise ValueError(f"{task}: question marker not found")
    enc = tok(prompt, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    cut = next(i for i, (s, e) in enumerate(offsets) if s >= at and e > s)
    return torch.tensor([ids]), cut


def eos_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, (list, tuple)) else [eos])


@torch.no_grad()
def greedy(model, cache, suffix: torch.Tensor, max_new: int, stop: set[int], finalize) -> list[int]:
    out = model(input_ids=suffix, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finalize()
    tokens = []
    nxt = int(out.logits[0, -1].argmax())
    while True:
        tokens.append(nxt)
        if nxt in stop or len(tokens) >= max_new:
            break
        out = model(input_ids=torch.tensor([[nxt]], device=suffix.device), past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
        finalize()
        nxt = int(out.logits[0, -1].argmax())
    return tokens


def context_rows(cache: DynamicCache) -> tuple[torch.Tensor, torch.Tensor]:
    keys = torch.stack([layer.keys[0] for layer in cache.layers])     # [L, H, s, d]
    values = torch.stack([layer.values[0] for layer in cache.layers])
    return keys, values


def build_cache(arm: str, keys: torch.Tensor, values: torch.Tensor, quantized=None):
    """The arm's cache over the context: quantized rows for position-independent arms, the
    KIVI state for KIVI's."""
    if arm in ("kivi2", "kivi4"):
        cache = KiviCache(int(arm[-1]))
        for l in range(keys.shape[0]):
            cache.update(keys[l:l + 1].clone(), values[l:l + 1].clone(), l)
        return cache
    cache = ArmCache(arm, None)
    qk, qv = (keys, values) if arm == "bf16" else quantized
    for l in range(keys.shape[0]):
        DynamicCache.update(cache, qk[l].unsqueeze(0).contiguous(), qv[l].unsqueeze(0).contiguous(), l)
    return cache


def run_arm(model, arm: str, keys, values, suffix, max_new, stop, quantizer, quantized=None) -> list[int]:
    cache = build_cache(arm, keys, values, quantized)
    if isinstance(cache, KiviCache):
        previous = model.config._attn_implementation
        model.config._attn_implementation = KIVI_DECODE
        _ACTIVE_KIVI["cache"] = cache
        try:
            return greedy(model, cache, suffix, max_new, stop, lambda: None)
        finally:
            model.config._attn_implementation = previous
            _ACTIVE_KIVI.clear()
    cache.quantize = quantizer
    return greedy(model, cache, suffix, max_new, stop, cache.finalize)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=Path, required=True, help="RULER output dir of one model and length")
    ap.add_argument("--num", type=int, required=True, help="first N samples of every task")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--seed", type=int, default=42, help="trellis rotation seed (the replay's)")
    ap.add_argument("--check-generate", action="store_true",
                    help="also run HF generate (same prefilled cache, and the unsplit prompt) for the bf16 arm")
    ap.add_argument("--timing-only", action="store_true",
                    help="record timings only, not predictions or scores (the pilot pairs it with --check-generate)")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    tasks = [x for x in a.tasks.split(",") if x]
    revision = replay.MODELS[a.model]
    from huggingface_hub import constants as hf_constants
    snapshot = Path(hf_constants.HF_HUB_CACHE) / ("models--" + a.model.replace("/", "--")) / "snapshots" / revision
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(snapshot), dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True, local_files_only=True).cuda().eval()
    stop = eos_ids(model)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    with tempfile.TemporaryDirectory(prefix="kvlong-") as tmp, open(a.output, "w", encoding="utf-8") as sink:
        work = Path(tmp)
        quantizers = {arm: make_quantizer(arm, a.seed, work / arm.replace("+", "_")) for arm in arms}
        for q in quantizers:
            (work / q.replace("+", "_")).mkdir()
        items = []
        for task in tasks:
            rows = (a.samples / task / "validation.jsonl").read_text(encoding="utf-8").splitlines()[:a.num]
            if len(rows) < a.num:
                raise RuntimeError(f"{task}: only {len(rows)} samples")
            items += [(task, json.loads(r)) for r in rows]
        t_start = time.time()

        def prepare(task, sample):
            ids, cut = split_prompt(tok, sample, task)
            ids = ids.cuda()
            t0 = time.time()
            with torch.no_grad():
                base = DynamicCache()
                model.model(input_ids=ids[:, :cut], past_key_values=base, use_cache=True)
            keys, values = context_rows(base)
            del base
            futures = {arm: pool.submit(quantizers[arm], keys, values) for arm in arms if arm in TRELLIS_ARMS}
            return {"task": task, "sample": sample, "ids": ids, "cut": cut, "keys": keys, "values": values,
                    "futures": futures, "t0": t0, "prefill_s": time.time() - t0}

        ahead = prepare(*items[0]) if items else None
        for position in range(len(items)):
            job, ahead = ahead, None
            task, sample, ids, cut = job["task"], job["sample"], job["ids"], job["cut"]
            keys, values, futures = job["keys"], job["values"], job["futures"]
            max_new = TOKENS_TO_GENERATE[FAMILY[task]]
            t0 = time.time()
            record = {"task": task, "index": sample["index"], "context_tokens": cut, "suffix_tokens": ids.shape[1] - cut,
                      "length": sample["length"], "prefill_s": job["prefill_s"], "arms": {}}
            for arm in sorted(arms, key=lambda x: x in TRELLIS_ARMS):
                if arm in TRELLIS_ARMS and ahead is None and position + 1 < len(items):
                    ahead = prepare(*items[position + 1])      # the CPU starts on the next context now
                t1 = time.time()
                if arm in TRELLIS_ARMS:
                    quantized = futures[arm].result()
                elif arm in ("bf16", "kivi2", "kivi4"):
                    quantized = None
                else:
                    quantized = quantizers[arm](keys, values)
                t2 = time.time()
                tokens = run_arm(model, arm, keys, values, ids[:, cut:], max_new, stop, quantizers[arm], quantized)
                entry = {"new_tokens": len(tokens), "quantize_s": t2 - t1, "decode_s": time.time() - t2}
                if not a.timing_only:
                    pred = postprocess(tok.decode([t for t in tokens if t not in stop], skip_special_tokens=True))
                    entry.update(pred=pred, score=score(task, pred, sample["outputs"]))
                record["arms"][arm] = entry
                if arm == "bf16":
                    record["bf16_tokens"] = tokens
                del quantized
            if ahead is None and position + 1 < len(items):
                ahead = prepare(*items[position + 1])
            if a.check_generate and "bf16" in arms:
                with torch.no_grad():
                    pre = DynamicCache()
                    model.model(input_ids=ids[:, :cut], past_key_values=pre, use_cache=True)
                    # pure greedy, as RULER runs Hugging Face models (no repetition penalty)
                    config = GenerationConfig(max_new_tokens=max_new, do_sample=False, num_beams=1,
                                              eos_token_id=sorted(stop), pad_token_id=sorted(stop)[0])
                    g = model.generate(input_ids=ids, past_key_values=pre, generation_config=config)
                    plain = model.generate(input_ids=ids, generation_config=config)
                record["generate_same_cache_equal"] = g[0, ids.shape[1]:].tolist() == record["bf16_tokens"]
                record["generate_unsplit_equal"] = plain[0, ids.shape[1]:].tolist() == record["bf16_tokens"]
            if a.timing_only:
                record.pop("bf16_tokens", None)
            record["sample_s"] = time.time() - t0
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            shown = "" if a.timing_only else " ".join(f"{arm}={record['arms'][arm]['score']:.0f}" for arm in arms)
            check = (f" generate={record['generate_same_cache_equal']}/{record['generate_unsplit_equal']}"
                     if "generate_same_cache_equal" in record else "")
            print(f"{task} #{sample['index']} ctx {cut} {shown}{check} [{record['sample_s']:.1f}s, total "
                  f"{time.time() - t_start:.0f}s]", flush=True)
            del job, keys, values, futures
            torch.cuda.empty_cache()
    pool.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
