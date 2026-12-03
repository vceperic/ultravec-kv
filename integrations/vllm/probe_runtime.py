#!/usr/bin/env python3
"""Exercise the vLLM runtime's Qwen GQA7 batching directly, without starting a vLLM engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "integrations/vllm"))

from ultravec_vllm.runtime import Runtime  # noqa: E402


def hadamard_128(rows: torch.Tensor) -> torch.Tensor:
    transformed = rows.float().clone()
    stride = 1
    while stride < 128:
        stage = transformed.view(*transformed.shape[:-1], -1, stride * 2)
        left = stage[..., :stride].clone()
        right = stage[..., stride:].clone()
        stage[..., :stride] = left + right
        stage[..., stride:] = left - right
        stride *= 2
    return transformed * 0.0883883461356163


def signed_hadamard_128(rows: torch.Tensor) -> torch.Tensor:
    words = (0x282D656F, 0x9F755C0E, 0xADC3D279, 0x18D5977F)
    signs = torch.tensor(
        [
            -1.0 if (words[index // 32] >> (index & 31)) & 1 else 1.0
            for index in range(128)
        ],
        device=rows.device,
    )
    return hadamard_128(rows.float() * signs)


def sparse8_fp8_quantize(rows: torch.Tensor) -> torch.Tensor:
    values = rows.float()
    pairs = values.reshape(*values.shape[:-1], 64, 2)
    pair_coordinate = pairs.abs().argmax(dim=-1)
    protected_pairs = pairs.abs().amax(dim=-1).topk(8, dim=-1).indices
    protected = protected_pairs * 2 + pair_coordinate.gather(
        -1, protected_pairs
    )
    dense = values.clone()
    dense.scatter_(-1, protected, 0.0)
    scale = (dense.abs().amax(-1, keepdim=True) / 7.0).half().float()
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    decoded = torch.round(values / safe_scale).clamp(-7, 7) * scale
    protected_values = values.gather(-1, protected).clamp(-448.0, 448.0)
    protected_values = protected_values.to(torch.float8_e4m3fn).float()
    decoded.scatter_(-1, protected, protected_values)
    return decoded


def sparse8_i5f8_quantize(rows: torch.Tensor) -> torch.Tensor:
    """Mirror v10's implicit-position, nearest-FP8-scale signed-I5 rescues."""
    values = rows.float()
    pairs = values.reshape(*values.shape[:-1], 64, 2)
    pair_coordinate = pairs.abs().argmax(dim=-1)
    protected_pairs = pairs.abs().amax(dim=-1).topk(8, dim=-1).indices
    protected_pairs = protected_pairs.sort(dim=-1).values
    protected = protected_pairs * 2 + pair_coordinate.gather(
        -1, protected_pairs
    )
    dense = values.clone()
    dense.scatter_(-1, protected, 0.0)
    scale = (dense.abs().amax(-1, keepdim=True) / 7.0).half().float()
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    decoded = torch.round(values / safe_scale).clamp(-7, 7) * scale

    exact = values.gather(-1, protected)
    target_scale = exact.abs().amax(-1, keepdim=True) / 15.0
    rescue_scale_fp8 = target_scale.clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    rescue_scale = rescue_scale_fp8.float()
    safe_rescue_scale = torch.where(
        rescue_scale == 0, torch.ones_like(rescue_scale), rescue_scale
    )
    rescue = (
        torch.round(exact / safe_rescue_scale).clamp(-15, 15)
        * rescue_scale
    )
    decoded.scatter_(-1, protected, rescue)
    return decoded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--batches", default="1,4,16")
    parser.add_argument("--seed", type=int, default=5090)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument(
        "--codec",
        choices=(
            "k8v4", "k8v4g16", "k8v4h128", "k8v4h128k",
            "k8v4sh128k", "k8v4h128s8", "k8v4h128s8i5",
        ),
        default="k8v4",
    )
    parser.add_argument(
        "--splits", type=int, choices=Runtime.supported_splits,
        help="override the split planner for profile sweeps",
    )
    parser.add_argument(
        "--shared-context",
        action="store_true",
        help="give every request one fully shared physical context",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    batches = [int(value) for value in args.batches.split(",")]
    if args.tokens < 1 or not batches or min(batches) < 1:
        parser.error("tokens and batches must be positive")
    torch.manual_seed(args.seed)
    q_heads, kv_heads = 28, 4
    runtime = Runtime.shared(
        q_heads, kv_heads, max(batches),
        max_model_len=args.tokens,
        codec=args.codec,
    )
    blocks = (args.tokens + 15) // 16
    cache = torch.zeros(
        blocks, kv_heads, runtime.page_bytes, device="cuda", dtype=torch.uint8
    )
    key = torch.randn(
        args.tokens, kv_heads, 128, device="cuda", dtype=torch.bfloat16
    )
    value = torch.randn_like(key)
    slots = torch.arange(args.tokens, device="cuda", dtype=torch.int64)
    runtime.store(key, value, cache, slots)
    rows = []
    for batch in batches:
        query = torch.randn(
            batch, q_heads, 128, device="cuda", dtype=torch.bfloat16
        )
        output = torch.empty_like(query)
        block_table = torch.arange(
            blocks, device="cuda", dtype=torch.int32
        ).repeat(batch, 1).contiguous()
        seq_lens = torch.tensor(
            [
                args.tokens
                if args.shared_context
                else max(1, args.tokens - request * 17)
                for request in range(batch)
            ],
            device="cuda",
            dtype=torch.int32,
        )
        attention_options = {
            "splits_override": args.splits,
            "shared_prefix_len_override": (
                args.tokens if args.shared_context else 0
            ),
        }
        splits = runtime.attention(
            query,
            cache,
            block_table,
            seq_lens,
            output,
            **attention_options,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(output).all():
            raise RuntimeError(f"non-finite GQA7 output at batch {batch}")
        if not torch.all(runtime.counters[:batch] == 0):
            raise RuntimeError(f"dirty arrival counters at batch {batch}")
        if batch == 1:
            key_limit = 127 if runtime.codec == "k8v4" else 7
            reference_key = (
                signed_hadamard_128(key)
                if runtime.transform == "sh128k"
                else hadamard_128(key)
                if runtime.transform in ("h128", "h128k", "h128s8", "h128s8i5")
                else key.float()
            )
            reference_query = (
                signed_hadamard_128(query)
                if runtime.transform == "sh128k"
                else hadamard_128(query)
                if runtime.transform in ("h128", "h128k", "h128s8", "h128s8i5")
                else query.float()
            )
            key_scale = (
                reference_key.abs().amax(-1, keepdim=True) / key_limit
            ).half().float()
            key_dequant = (
                torch.round(reference_key / key_scale)
                .clamp(-key_limit, key_limit) * key_scale
            )
            if runtime.transform == "h128s8i5":
                value_dequant = sparse8_i5f8_quantize(value)
            elif runtime.transform == "h128s8":
                value_dequant = sparse8_fp8_quantize(value)
            else:
                value_scale = (
                    value.float().abs().amax(-1, keepdim=True) / 7.0
                ).half().float()
                value_dequant = (
                    torch.round(value.float() / value_scale).clamp(-7, 7)
                    * value_scale
                )
            query_scale = (
                reference_query.abs().amax(-1, keepdim=True) / 127.0
            ).half().float()
            query_dequant = (
                torch.round(reference_query / query_scale).clamp(-127, 127)
                * query_scale
            ).reshape(kv_heads, 7, 128)
            scores = torch.einsum(
                "hqd,thd->hqt", query_dequant, key_dequant
            ) / (128.0 ** 0.5)
            reference = torch.einsum(
                "hqt,thd->hqd", torch.softmax(scores, dim=-1), value_dequant
            ).reshape_as(output).to(torch.bfloat16)
            reference_max_abs = float(
                (output.float() - reference.float()).abs().max()
            )
            if reference_max_abs > 0.004:
                raise RuntimeError(
                    f"GQA7 attention mismatch against the dequantized reference (batch 1): max_abs={reference_max_abs}"
                )
            del key_dequant, value_dequant, scores, reference
        else:
            reference_max_abs = None
        if batch == 4:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                runtime.attention(
                    query,
                    cache,
                    block_table,
                    seq_lens,
                    output,
                    **attention_options,
                )
            graph.replay()
            torch.cuda.synchronize()
            first = output.clone()
            graph.replay()
            torch.cuda.synchronize()
            graph_identical = torch.equal(first, output)
            if not graph_identical:
                raise RuntimeError("runtime graph replay diverged")
        else:
            graph_identical = None
        for _ in range(10):
            runtime.attention(
                query,
                cache,
                block_table,
                seq_lens,
                output,
                **attention_options,
            )
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.repetitions):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            runtime.attention(
                query,
                cache,
                block_table,
                seq_lens,
                output,
                **attention_options,
            )
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000.0)
        rows.append(
            {
                "batch_size": batch,
                "splits": splits,
                "active_ctas": batch * kv_heads * splits,
                "min_seq_len": int(seq_lens.min()),
                "graph_replay_identical": graph_identical,
                "reference_max_abs": reference_max_abs,
                "decode_median_microseconds": statistics.median(samples),
            }
        )
    report = {
        "schema_version": 2,
        "status": "qwen-gqa7-vllm-runtime-validation",
        "codec": args.codec,
        "codec_family": runtime.codec,
        "transform": runtime.transform,
        "shared_context": args.shared_context,
        "decode_mode": runtime.decode_kernel,
        "gpu": torch.cuda.get_device_name(),
        "tokens": args.tokens,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "page_bytes_per_head": runtime.page_bytes,
        "allocated_cache_bytes": cache.numel(),
        "rows": rows,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
