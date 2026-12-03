#!/usr/bin/env python3
"""Compare one UltraVec decode implementation with vLLM's paged BF16 FA2."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "integrations/vllm"))

from ultravec_vllm.runtime import Runtime  # noqa: E402
from vllm.v1.attention.backends.fa_utils import (  # noqa: E402
    flash_attn_varlen_func,
    get_flash_attn_version,
)


DECODE_MODES = (
    "auto",
    "scalar",
    "conditional",
    "pair2",
    "pair3",
    "pair4",
    "pair2_4w",
    "pair4_4w",
    "scalar_staged",
    "tile16",
    "triton",
    "triton8",
    "triton16",
    "triton32",
    "group2",
    "group4",
    "tensor16",
    "tensor64",
    "tensor_page16",
    "tensor_twopass",
    "tensor_twopass_fused",
    "tensor_twopass_n8",
    "tensor_twopass_pair2",
    "tensor_twopass_group4",
    "tensor_twopass_cascade",
    "tensor_twopass_cascade_fused_tail",
    "tensor_twopass_dynamic",
    "tensor_twopass_dense_prefix",
)


def measure(
    run: Callable[[], None], repetitions: int, warmups: int,
) -> dict[str, float]:
    for _ in range(warmups):
        run()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000.0)
    ordered = sorted(samples)

    def percentile(fraction: float) -> float:
        return ordered[round((len(ordered) - 1) * fraction)]

    return {
        "median": statistics.median(samples),
        "p10": percentile(0.10),
        "p90": percentile(0.90),
    }


def graph_is_stable(run: Callable[[], None], output: torch.Tensor) -> bool:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    first = output.clone()
    graph.replay()
    torch.cuda.synchronize()
    return torch.equal(first, output)


def measure_graph(
    run: Callable[[], None], output: torch.Tensor, repetitions: int,
    warmups: int,
) -> dict[str, float | bool]:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(warmups):
        graph.replay()
    torch.cuda.synchronize()
    first = output.clone()
    samples = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000.0)
    return {
        "median": statistics.median(samples),
        "p10": sorted(samples)[round((len(samples) - 1) * 0.10)],
        "p90": sorted(samples)[round((len(samples) - 1) * 0.90)],
        "replay_identical": bool(torch.equal(first, output)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--batches", default="1,4,8,16")
    parser.add_argument("--mode", choices=DECODE_MODES, default="scalar")
    parser.add_argument(
        "--codec",
        choices=(
            "k8v4", "k8v4g16", "k8v4h128", "k8v4h128k",
            "k8v4sh128k", "k8v4h128s8", "k8v4h128s8i5",
        ),
        help="physical layout (default: infer from serving environment)",
    )
    parser.add_argument(
        "--splits", type=int, choices=Runtime.supported_splits,
        help="override the runtime split planner for candidate sweeps",
    )
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument(
        "--cache-layout",
        choices=("shared", "unique", "both"),
        default="shared",
        help=(
            "shared repeats one physical KV cache across requests; unique "
            "allocates independent pages for every request"
        ),
    )
    parser.add_argument("--seed", type=int, default=5090)
    parser.add_argument(
        "--shared-prefix-tokens",
        type=int,
        help="shared prefix length of the shared cache layout (default: full context)",
    )
    parser.add_argument(
        "--device-prefix-override",
        action="store_true",
        help="pass the graph-stable scheduler prefix scalar used by native vLLM",
    )
    parser.add_argument(
        "--dense-prefix-tokens",
        type=int,
        default=0,
        help="bounded BF16 execution-shadow capacity for hybrid decode",
    )
    parser.add_argument(
        "--graph-branch-flip",
        action="store_true",
        help=(
            "capture the dynamic wrapper once, then replay its shared and "
            "unique device-scalar branches without recapture"
        ),
    )
    parser.add_argument(
        "--skip-bf16-graph",
        action="store_true",
        help="skip the control FA2 graph replay when sanitizing only UltraVec",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    batches = [int(value) for value in args.batches.split(",")]
    if (
        args.tokens < 1
        or args.repetitions < 1
        or args.warmups < 0
        or not batches
        or min(batches) < 1
        or (
            args.shared_prefix_tokens is not None
            and not 0 <= args.shared_prefix_tokens <= args.tokens
        )
    ):
        parser.error("tokens, batches and repetitions must be positive, warmups non-negative, and --shared-prefix-tokens within [0, tokens]")
    if args.graph_branch_flip and (
        args.mode not in (
            "tensor_twopass_dynamic", "tensor_twopass_dense_prefix"
        )
        or not args.device_prefix_override
        or args.shared_prefix_tokens is None
    ):
        parser.error(
            "graph-branch-flip requires a dynamic two-pass mode, "
            "device-prefix-override, and shared-prefix-tokens"
        )
    if (
        args.dense_prefix_tokens < 0
        or args.dense_prefix_tokens % 16
        or (
            args.mode == "tensor_twopass_dense_prefix"
            and args.dense_prefix_tokens == 0
        )
    ):
        parser.error(
            "dense-prefix-tokens must be a nonnegative multiple of 16 and "
            "positive for tensor_twopass_dense_prefix"
        )

    # Runtime reads ULTRAVEC_KV_DECODE at construction and Runtime.shared caches one
    # instance per mode, so the mode under test is set before constructing it; the
    # scalar reference below is built the same way.
    os.environ["ULTRAVEC_KV_DECODE"] = args.mode
    transform = os.environ.get("ULTRAVEC_KV_TRANSFORM", "none")
    codec = args.codec or {
        "h128": "k8v4h128",
        "h128k": "k8v4h128k",
        "sh128k": "k8v4sh128k",
        "h128s8": "k8v4h128s8",
        "h128s8i5": "k8v4h128s8i5",
    }.get(
        transform,
        "k8v4g16"
        if os.environ.get("ULTRAVEC_KV_VALUE_GROUP_SIZE") == "16"
        else "k8v4",
    )
    torch.manual_seed(args.seed)
    q_heads, kv_heads, block_size = 28, 4, 16
    blocks = (args.tokens + block_size - 1) // block_size
    padded_tokens = blocks * block_size
    runtime = Runtime.shared(
        q_heads, kv_heads, max(batches), max_model_len=args.tokens,
        codec=codec,
    )
    dense_prefix = runtime.create_dense_prefix_cache(
        args.dense_prefix_tokens
    )
    if args.mode == "scalar":
        scalar_runtime = runtime
    else:
        os.environ["ULTRAVEC_KV_DECODE"] = "scalar"
        scalar_runtime = Runtime.shared(
            q_heads, kv_heads, max(batches), max_model_len=args.tokens,
            codec=codec,
        )
    scalar_reference_splits = max(8, args.splits) if args.splits else None

    partial_shared_layout = (
        args.shared_prefix_tokens is not None
        and args.shared_prefix_tokens < args.tokens
    )
    max_contexts = (
        max(batches)
        if args.cache_layout in ("unique", "both") or partial_shared_layout
        else 1
    )
    key = torch.randn(
        max_contexts * padded_tokens,
        kv_heads,
        128,
        device="cuda",
        dtype=torch.bfloat16,
    )
    value = torch.randn_like(key)
    compressed_cache = torch.zeros(
        max_contexts * blocks,
        kv_heads,
        runtime.page_bytes,
        device="cuda",
        dtype=torch.uint8,
    )
    slots = torch.cat(
        [
            torch.arange(args.tokens, device="cuda", dtype=torch.int64)
            + context * padded_tokens
            for context in range(max_contexts)
        ]
    )
    valid_rows = torch.cat(
        [
            torch.arange(args.tokens, device="cuda", dtype=torch.int64)
            + context * padded_tokens
            for context in range(max_contexts)
        ]
    )
    runtime.store(
        key[valid_rows], value[valid_rows], compressed_cache, slots,
        dense_prefix=dense_prefix,
    )
    key_pages = key.view(max_contexts * blocks, block_size, kv_heads, 128)
    value_pages = value.view_as(key_pages)
    fa_version = get_flash_attn_version(head_size=128)
    if fa_version is None:
        raise RuntimeError("vLLM paged FlashAttention is unavailable")

    layouts = (
        ("shared", "unique") if args.cache_layout == "both"
        else (args.cache_layout,)
    )
    rows = []
    for batch in batches:
        query = torch.randn(
            batch, q_heads, 128, device="cuda", dtype=torch.bfloat16
        )
        compressed_output = torch.empty_like(query)
        scalar_output = (
            compressed_output if args.mode == "scalar" else torch.empty_like(query)
        )
        bf16_output = torch.empty_like(query)
        seq_lens = torch.full(
            (batch,), args.tokens, device="cuda", dtype=torch.int32
        )
        query_start = torch.arange(
            batch + 1, device="cuda", dtype=torch.int32
        )

        for layout in layouts:
            physical_rows = torch.arange(
                batch, device="cuda", dtype=torch.int32
            )
            if layout == "shared" and not partial_shared_layout:
                physical_rows.zero_()
            block_table = (
                physical_rows[:, None] * blocks
                + torch.arange(blocks, device="cuda", dtype=torch.int32)[None, :]
            ).contiguous()
            if layout == "shared" and partial_shared_layout:
                shared_blocks = args.shared_prefix_tokens // block_size
                block_table[:, :shared_blocks] = torch.arange(
                    shared_blocks, device="cuda", dtype=torch.int32
                )
            device_prefix = None
            if args.device_prefix_override:
                prefix = 0
                if layout == "shared":
                    prefix = (
                        args.tokens
                        if args.shared_prefix_tokens is None
                        else args.shared_prefix_tokens
                    )
                device_prefix = torch.tensor(
                    [prefix], device="cuda", dtype=torch.int32
                )

            def run_compressed() -> None:
                runtime.attention(
                    query,
                    compressed_cache,
                    block_table,
                    seq_lens,
                    compressed_output,
                    splits_override=args.splits,
                    max_seq_len_override=args.tokens,
                    shared_prefix_len_override=(
                        (
                            args.tokens
                            if args.shared_prefix_tokens is None
                            else args.shared_prefix_tokens
                        )
                        if layout == "shared"
                        else 0
                    ),
                    shared_prefix_len_tensor_override=device_prefix,
                    dense_prefix=dense_prefix,
                )

            def run_bf16() -> None:
                flash_attn_varlen_func(
                    q=query,
                    k=key_pages,
                    v=value_pages,
                    out=bf16_output,
                    cu_seqlens_q=query_start,
                    max_seqlen_q=1,
                    seqused_k=seq_lens,
                    max_seqlen_k=args.tokens,
                    softmax_scale=128.0 ** -0.5,
                    causal=True,
                    block_table=block_table,
                    fa_version=fa_version,
                )

            def run_scalar() -> None:
                scalar_runtime.attention(
                    query,
                    compressed_cache,
                    block_table,
                    seq_lens,
                    scalar_output,
                    splits_override=scalar_reference_splits,
                    max_seq_len_override=args.tokens,
                    shared_prefix_len_override=(
                        (
                            args.tokens
                            if args.shared_prefix_tokens is None
                            else args.shared_prefix_tokens
                        )
                        if layout == "shared"
                        else 0
                    ),
                )

            run_compressed()
            run_scalar()
            run_bf16()
            torch.cuda.synchronize()
            if not torch.isfinite(compressed_output).all() or not torch.isfinite(
                bf16_output
            ).all():
                raise RuntimeError(
                    f"non-finite {layout} decode output at batch {batch}"
                )
            if not torch.all(scalar_runtime.counters[:batch] == 0):
                raise RuntimeError(f"dirty scalar arrival counters at batch {batch}")
            candidate_scalar_max_abs = float(
                (compressed_output.float() - scalar_output.float()).abs().max()
            )
            candidate_scalar_close = bool(
                torch.allclose(
                    compressed_output.float(), scalar_output.float(),
                    rtol=0.02, atol=0.002,
                )
            )
            if not candidate_scalar_close:
                raise RuntimeError(
                    f"{args.mode}/{layout} diverged from scalar at batch {batch}: "
                    f"max_abs={candidate_scalar_max_abs}"
                )

            branch_flip = None
            if args.graph_branch_flip and layout == "shared":
                assert device_prefix is not None
                original_prefix = int(device_prefix.item())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run_compressed()
                graph.replay()
                torch.cuda.synchronize()
                shared_graph_output = compressed_output.clone()
                device_prefix.zero_()
                graph.replay()
                torch.cuda.synchronize()
                unique_graph_output = compressed_output.clone()
                scalar_runtime.attention(
                    query,
                    compressed_cache,
                    block_table,
                    seq_lens,
                    scalar_output,
                    splits_override=scalar_reference_splits,
                    max_seq_len_override=args.tokens,
                    shared_prefix_len_override=0,
                )
                torch.cuda.synchronize()
                unique_max_abs = float(
                    (unique_graph_output.float() - scalar_output.float()).abs().max()
                )
                unique_close = bool(torch.allclose(
                    unique_graph_output.float(), scalar_output.float(),
                    rtol=0.02, atol=0.002,
                ))
                device_prefix.fill_(original_prefix)
                graph.replay()
                torch.cuda.synchronize()
                shared_replay_stable = bool(
                    torch.equal(shared_graph_output, compressed_output)
                )
                if not unique_close or not shared_replay_stable:
                    raise RuntimeError(
                        "dynamic graph branch flip failed: "
                        f"unique_max_abs={unique_max_abs}, "
                        f"shared_replay_stable={shared_replay_stable}"
                    )
                branch_flip = {
                    "captured_prefix_tokens": original_prefix,
                    "unique_vs_scalar_max_abs": unique_max_abs,
                    "unique_within_rtol_0_02_atol_0_002": unique_close,
                    "shared_replay_bit_stable_after_unique": shared_replay_stable,
                }

            compressed_stats = measure(
                run_compressed, args.repetitions, args.warmups
            )
            scalar_stats = (
                compressed_stats
                if args.mode == "scalar"
                else measure(run_scalar, args.repetitions, args.warmups)
            )
            bf16_stats = measure(run_bf16, args.repetitions, args.warmups)
            compressed_us = compressed_stats["median"]
            scalar_us = scalar_stats["median"]
            bf16_us = bf16_stats["median"]
            compressed_graph_stats = (
                measure_graph(
                    run_compressed,
                    compressed_output,
                    args.repetitions,
                    args.warmups,
                )
                if batch == 8
                else None
            )
            scalar_graph_stats = (
                compressed_graph_stats
                if batch == 8 and args.mode == "scalar"
                else measure_graph(
                    run_scalar,
                    scalar_output,
                    args.repetitions,
                    args.warmups,
                )
                if batch == 8
                else None
            )
            rows.append(
                {
                    "batch_size": batch,
                    "cache_layout": layout,
                    "compressed_median_microseconds": compressed_us,
                    "compressed_p10_microseconds": compressed_stats["p10"],
                    "compressed_p90_microseconds": compressed_stats["p90"],
                    "scalar_median_microseconds": scalar_us,
                    "scalar_p10_microseconds": scalar_stats["p10"],
                    "scalar_p90_microseconds": scalar_stats["p90"],
                    "candidate_over_scalar_speed": (
                        scalar_us / compressed_us
                    ),
                    "bf16_fa2_median_microseconds": bf16_us,
                    "bf16_fa2_p10_microseconds": bf16_stats["p10"],
                    "bf16_fa2_p90_microseconds": bf16_stats["p90"],
                    "compressed_over_bf16_speed": bf16_us / compressed_us,
                    "candidate_vs_scalar_max_abs": candidate_scalar_max_abs,
                    "candidate_vs_scalar_within_rtol_0_02_atol_0_002": (
                        candidate_scalar_close
                    ),
                    "dynamic_graph_branch_flip": branch_flip,
                    "compressed_graph_microseconds": compressed_graph_stats,
                    "scalar_graph_microseconds": scalar_graph_stats,
                    "candidate_over_scalar_graph_speed": (
                        scalar_graph_stats["median"]
                        / compressed_graph_stats["median"]
                        if (
                            compressed_graph_stats is not None
                            and scalar_graph_stats is not None
                        )
                        else None
                    ),
                    "compressed_graph_replay_identical": (
                        graph_is_stable(run_compressed, compressed_output)
                        if batch in (4, 8) or args.graph_branch_flip
                        else None
                    ),
                    "bf16_graph_replay_identical": (
                        graph_is_stable(run_bf16, bf16_output)
                        if (
                            (batch == 4 or args.graph_branch_flip)
                            and not args.skip_bf16_graph
                        )
                        else None
                    ),
                }
            )

    compressed_bytes = compressed_cache.numel()
    bf16_bytes = key_pages.numel() * key_pages.element_size() * 2
    report = {
        "schema_version": 1,
        "status": "ultravec-paged-decode-versus-vllm-fa2",
        "gpu": torch.cuda.get_device_name(),
        "tokens": args.tokens,
        "shared_prefix_tokens": args.shared_prefix_tokens,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "decode_mode": args.mode,
        "codec": codec,
        "transform": runtime.transform,
        "page_bytes_per_head": runtime.page_bytes,
        "cache_layout": args.cache_layout,
        "splits_override": args.splits,
        "scalar_reference_splits": scalar_reference_splits,
        "fa_version": fa_version,
        "compressed_cache_bytes": compressed_bytes,
        "bf16_cache_bytes": bf16_bytes,
        "cache_compression_ratio": bf16_bytes / compressed_bytes,
        "dense_prefix_tokens": args.dense_prefix_tokens,
        "dense_prefix_bytes": (
            0
            if dense_prefix is None
            else dense_prefix.key.numel() * dense_prefix.key.element_size() * 2
        ),
        "rows": rows,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
