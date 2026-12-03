#!/usr/bin/env python3
"""Byte, attention, graph, and latency probe for K8V4 on RTX 5090."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import torch
from cuda.bindings import driver as cu

from probe_r0_d128 import Arguments, check, launch
from k8v4_reference import (
    PAGE_TOKENS, hadamard_128, page_layout, reference_bytes, signed_hadamard_128,
)

ROOT = Path(__file__).resolve().parents[1]
PTX = ROOT / "kernels/build/ultravec_k8v4g128_d128_s32_sm_120.ptx"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=257)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--q-heads", type=int, default=28)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--splits", type=int,
        choices=(1, 2, 4, 8, 16, 32, 64, 96, 128),
        default=32,
    )
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--value-group-size", type=int, choices=(16, 128), default=128,
        help="value quantization group encoded by the selected PTX",
    )
    parser.add_argument(
        "--transform",
        choices=("none", "h128", "h128k", "sh128k", "h128s8", "h128s8i5"),
        default="none",
        help="page format encoded by the selected PTX: the Q/K basis and, for h128s8/h128s8i5, the value-rescue trailer",
    )
    parser.add_argument(
        "--range-begin", type=int, default=0,
        help="first attended token for the tail_fused diagnostic",
    )
    parser.add_argument(
        "--attention-mode",
        choices=(
            "group2", "group4", "tensor64", "tensor_page16",
            "tensor_twopass", "tensor_twopass_fused", "tensor_twopass_n8",
            "tensor_twopass_pair2", "tensor_twopass_group4", "tensor16",
            "tail_fused",
            "scalar_staged", "tile16", "conditional", "pair2", "pair3",
            "pair4", "pair2_4w", "pair4_4w", "scalar",
        ),
        default="scalar",
    )
    parser.add_argument(
        "--skip-byte-reference", action="store_true",
        help="skip the slow independent Python byte oracle for long timing runs",
    )
    parser.add_argument("--module", type=Path, default=PTX)
    parser.add_argument("--seed", type=int, default=5090)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        args.tokens < 1 or args.batch < 1
        or not 0 <= args.range_begin < args.tokens
    ):
        parser.error("tokens and batch must be positive and --range-begin within [0, tokens)")
    if args.q_heads % args.heads or args.q_heads // args.heads not in (4, 5, 7):
        parser.error("K8V4 supports GQA groups 4, 5, and 7")
    if args.attention_mode == "tile16" and args.q_heads // args.heads != 7:
        parser.error("tile16 requires GQA7")
    ptx = args.module.resolve()
    if not ptx.is_file():
        raise FileNotFoundError(ptx)

    torch.cuda.init()
    torch.manual_seed(args.seed)
    torch.empty(1, device="cuda")
    error, module = cu.cuModuleLoadData(ptx.read_bytes())
    check(error, "K8V4 module load")
    functions = {}
    gqa = args.q_heads // args.heads
    for label, symbol in {
        "store": "ultravec_k8v4_store_paged_d128",
        "decode": "ultravec_k8v4_decode_paged_d128",
        "materialize": "ultravec_k8v4_materialize_bf16_d128",
        "query": "ultravec_q8_encode_query_d128",
        "attention_scalar": f"ultravec_k8v4_attention_d128_gqa{gqa}",
        "attention_conditional": f"ultravec_k8v4_attention_conditional_d128_gqa{gqa}",
        "attention_pair2": f"ultravec_k8v4_attention_pair2_d128_gqa{gqa}",
        "attention_pair3": f"ultravec_k8v4_attention_pair3_d128_gqa{gqa}",
        "attention_pair4": f"ultravec_k8v4_attention_pair4_d128_gqa{gqa}",
        "attention_pair2_4w": f"ultravec_k8v4_attention_pair2_4w_d128_gqa{gqa}",
        "attention_pair4_4w": f"ultravec_k8v4_attention_pair4_4w_d128_gqa{gqa}",
        "attention_tile16": "ultravec_k8v4_attention_tile16_d128_gqa7",
        "attention_tensor16": f"ultravec_k8v4_attention_tc_d128_gqa{gqa}",
        "attention_tensor64": f"ultravec_k8v4_attention_tc64_d128_gqa{gqa}",
        "attention_tensor_page16": f"ultravec_k8v4_attention_tc_page16_d128_gqa{gqa}",
        "attention_twopass_score": f"ultravec_k8v4_attention_twopass_score_d128_gqa{gqa}",
        "attention_twopass_value": f"ultravec_k8v4_attention_twopass_value_d128_gqa{gqa}",
        "attention_twopass_fused": f"ultravec_k8v4_attention_twopass_fused_d128_gqa{gqa}",
        "attention_twopass_n8_value": f"ultravec_k8v4_attention_twopass_n8_value_d128_gqa{gqa}",
        "attention_twopass_pair2_score": f"ultravec_k8v4_attention_twopass_pair2_score_d128_gqa{gqa}",
        "attention_twopass_pair2_value": f"ultravec_k8v4_attention_twopass_pair2_value_d128_gqa{gqa}",
        "attention_twopass_group4_score": f"ultravec_k8v4_attention_twopass_group4_score_d128_gqa{gqa}",
        "attention_twopass_group4_value": f"ultravec_k8v4_attention_twopass_group4_value_d128_gqa{gqa}",
        "attention_tail_fused": f"ultravec_k8v4_attention_tail_fused_d128_gqa{gqa}",
        "attention_group2": f"ultravec_k8v4_attention_group2_d128_gqa{gqa}",
        "attention_group4": f"ultravec_k8v4_attention_group4_d128_gqa{gqa}",
        "reduce": "ultravec_q4_reduce_d128",
    }.items():
        error, function = cu.cuModuleGetFunction(module, symbol.encode())
        check(error, f"{symbol} lookup")
        functions[label] = function

    device = torch.device("cuda")
    _, _, _, _, page_bytes = page_layout(
        args.value_group_size,
        16 if args.transform == "h128s8" else 6 if args.transform == "h128s8i5" else 0,
    )
    tokens, heads = args.tokens, args.heads
    blocks = (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
    key_storage = torch.randn(
        tokens, heads + 2, 128, device=device, dtype=torch.bfloat16
    )
    value_storage = torch.randn(
        tokens, heads + 3, 128, device=device, dtype=torch.bfloat16
    )
    key = key_storage[:, 1 : heads + 1]
    value = value_storage[:, 2 : heads + 2]
    key[0].zero_()
    value[0].zero_()
    slots = torch.arange(tokens, device=device, dtype=torch.int64)
    cache_bytes = blocks * heads * page_bytes
    storage = torch.full((cache_bytes + 32,), 0xA5, device=device, dtype=torch.uint8)
    cache = storage[:cache_bytes].reshape(blocks, heads, page_bytes)
    cache.zero_()
    launch(
        functions["store"], tokens * heads, 64,
        Arguments(
            key,
            value,
            cache,
            slots,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            tokens,
            heads,
        ),
    )
    torch.cuda.synchronize()
    if not torch.all(storage[-32:] == 0xA5):
        raise RuntimeError("K8V4 store overwrote the page sentinel")
    byte_mismatches = None
    if not args.skip_byte_reference:
        expected = torch.frombuffer(
            bytearray(reference_bytes(
                key, value, args.value_group_size, args.transform
            )),
            dtype=torch.uint8,
        )
        actual = cache.cpu().reshape(-1)
        byte_mismatches = int((actual != expected).sum())
        if byte_mismatches:
            first = int((actual != expected).nonzero()[0])
            raise RuntimeError(
                f"K8V4 byte mismatch count={byte_mismatches}, first={first}, "
                f"gpu={int(actual[first])}, reference={int(expected[first])}"
            )

    decoded = torch.empty(tokens, heads, 256, device=device, dtype=torch.float32)
    launch(
        functions["decode"], tokens * heads, 64,
        Arguments(cache, slots, decoded, tokens, heads),
    )
    dense = torch.empty(2, tokens, heads, 128, device=device, dtype=torch.bfloat16)
    identity_blocks = torch.arange(blocks, device=device, dtype=torch.int32)
    launch(
        functions["materialize"], blocks * heads, 256,
        Arguments(
            cache, identity_blocks, dense[0], dense[1], tokens, blocks, heads
        ),
    )
    query = torch.randn(args.batch, args.q_heads, 128, device=device, dtype=torch.bfloat16)
    query_q8 = torch.empty_like(query, dtype=torch.int8)
    query_scales = torch.empty(args.batch, args.q_heads, device=device, dtype=torch.float16)
    launch(
        functions["query"], args.batch * args.q_heads, 64,
        Arguments(query, query_q8, query_scales, args.batch * args.q_heads),
    )
    block_table = torch.arange(blocks, device=device, dtype=torch.int32).repeat(args.batch, 1)
    seq_lens = torch.tensor(
        [
            tokens
            if args.attention_mode in (
                "tensor_twopass_pair2", "tensor_twopass_group4"
            )
            else max(1, tokens - request * 7)
            for request in range(args.batch)
        ],
        device=device, dtype=torch.int32,
    )
    partials = torch.empty(
        args.batch, args.q_heads, args.splits, 130, device=device, dtype=torch.float32
    )
    logits = torch.empty(
        args.batch, args.q_heads, tokens, device=device, dtype=torch.float32
    )
    counters = torch.zeros(args.batch, heads, device=device, dtype=torch.int32)
    output = torch.empty_like(query)
    value_args = None
    if args.attention_mode == "tensor16":
        attention_args = Arguments(
            query, cache, block_table, seq_lens, blocks, args.batch,
            heads, args.q_heads, float(128**-0.5), partials, args.splits,
        )
    elif args.attention_mode in ("tensor64", "tensor_page16"):
        attention_args = Arguments(
            query_q8, query_scales, cache, block_table, seq_lens, blocks,
            args.batch, heads, args.q_heads, float(128**-0.5), partials,
            args.splits,
        )
    elif args.attention_mode in (
        "tensor_twopass", "tensor_twopass_n8", "tensor_twopass_pair2",
        "tensor_twopass_group4",
    ):
        attention_args = Arguments(
            query_q8, query_scales, cache, block_table, seq_lens, blocks,
            args.batch, heads, args.q_heads, float(128**-0.5), logits,
            tokens, partials, args.splits,
        )
        value_args = Arguments(
            cache, block_table, seq_lens, blocks, args.batch, heads,
            args.q_heads, logits, tokens, partials, args.splits,
        )
    elif args.attention_mode == "tensor_twopass_fused":
        attention_args = Arguments(
            query_q8, query_scales, cache, block_table, seq_lens, blocks,
            args.batch, heads, args.q_heads, float(128**-0.5), partials,
            args.splits,
        )
    elif args.attention_mode in (
        "group2", "group4", "tile16", "pair2_4w", "pair4_4w",
    ):
        attention_args = Arguments(
            query_q8, query_scales, cache, block_table, seq_lens, blocks,
            args.batch, heads, args.q_heads, partials, args.splits,
        )
    elif args.attention_mode == "tail_fused":
        attention_args = Arguments(
            query_q8, query_scales, cache, block_table, seq_lens, blocks,
            args.batch, heads, args.q_heads, partials, args.splits,
            args.range_begin,
        )
    else:
        attention_args = Arguments(
            query_q8, query_scales, cache, block_table, seq_lens, blocks,
            args.batch, heads, args.q_heads, partials,
            -args.splits if args.attention_mode == "scalar_staged" else args.splits,
            counters, output,
        )

    def launch_attention() -> None:
        if args.attention_mode == "tensor_twopass_fused":
            launch(
                functions["attention_twopass_fused"],
                args.batch * heads * args.splits, 128, attention_args,
            )
            launch(
                functions["reduce"], args.batch * args.q_heads, 128,
                Arguments(partials, args.batch * args.q_heads, args.splits, output),
            )
            return
        if args.attention_mode in (
            "tensor_twopass", "tensor_twopass_n8", "tensor_twopass_pair2",
            "tensor_twopass_group4",
        ):
            requests_per_group = (
                4 if args.attention_mode == "tensor_twopass_group4"
                else 2 if args.attention_mode == "tensor_twopass_pair2"
                else 1
            )
            grid = (
                (args.batch + requests_per_group - 1) // requests_per_group
            ) * heads * args.splits
            launch(
                functions[
                    "attention_twopass_group4_score"
                    if requests_per_group == 4
                    else "attention_twopass_pair2_score"
                    if requests_per_group == 2
                    else "attention_twopass_score"
                ], grid, 128,
                attention_args,
            )
            assert value_args is not None
            launch(
                functions[
                    "attention_twopass_group4_value"
                    if requests_per_group == 4
                    else "attention_twopass_pair2_value"
                    if requests_per_group == 2
                    else "attention_twopass_n8_value"
                    if args.attention_mode == "tensor_twopass_n8"
                    else "attention_twopass_value"
                ], grid,
                256 if requests_per_group > 1 or args.attention_mode == "tensor_twopass_n8" else 128,
                value_args,
            )
            launch(
                functions["reduce"], args.batch * args.q_heads, 128,
                Arguments(partials, args.batch * args.q_heads, args.splits, output),
            )
            return
        chunk = (
            int(args.attention_mode.removeprefix("group"))
            if args.attention_mode.startswith("group")
            else gqa
        )
        query_groups = (gqa + chunk - 1) // chunk
        block_threads = (
            128
            if args.attention_mode in (
                "tile16", "pair2_4w", "pair4_4w", "tensor_page16",
                "tail_fused",
            )
            else 256
        )
        launch(
            functions[
                "attention_scalar"
                if args.attention_mode == "scalar_staged"
                else f"attention_{args.attention_mode}"
            ],
            args.batch * heads * query_groups * args.splits,
            block_threads,
            attention_args,
        )
        if (
            args.attention_mode.startswith(("tensor", "group", "tile"))
            or args.attention_mode in ("pair2_4w", "pair4_4w")
            or args.attention_mode == "tail_fused"
            or args.attention_mode == "scalar_staged"
        ):
            launch(
                functions["reduce"], args.batch * args.q_heads, 128,
                Arguments(partials, args.batch * args.q_heads, args.splits, output),
            )

    launch_attention()
    torch.cuda.synchronize()
    materialized = decoded.cpu().reshape(tokens, heads, 2, 128)
    dense_reference = torch.stack(
        (materialized[:, :, 0], materialized[:, :, 1])
    ).to(torch.bfloat16)
    materialize_maximum = float(
        (dense.cpu().float() - dense_reference.float()).abs().max()
    )
    if materialize_maximum != 0.0:
        raise RuntimeError(
            f"K8V4 dense materialization mismatch max_abs={materialize_maximum}"
        )
    keys = materialized[:, :, 0].permute(1, 0, 2)
    if args.transform == "sh128k":
        keys = signed_hadamard_128(keys)
    elif args.transform in ("h128", "h128k", "h128s8", "h128s8i5"):
        # Decode and materialization return original-basis K (the basis FA2 reads);
        # compressed attention contracts the stored H128-basis K directly.
        keys = hadamard_128(keys)
    values = materialized[:, :, 1].permute(1, 0, 2)
    queries = (
        query.cpu().float()
        if args.attention_mode == "tensor16"
        else query_q8.cpu().float() * query_scales.cpu().float().unsqueeze(-1)
    ).reshape(args.batch, heads, gqa, 128)
    references = []
    for request, length in enumerate(seq_lens.cpu().tolist()):
        begin = args.range_begin if args.attention_mode == "tail_fused" else 0
        scores = torch.einsum(
            "hgd,htd->hgt", queries[request], keys[:, begin:length]
        ) / (128**0.5)
        references.append(
            torch.einsum(
                "hgt,htd->hgd", torch.softmax(scores, -1),
                values[:, begin:length],
            )
            .reshape(args.q_heads, 128)
        )
    reference = torch.stack(references).to(torch.bfloat16)
    maximum = float((output.cpu().float() - reference.float()).abs().max())
    within_tolerance = bool(torch.allclose(
        output.cpu().float(), reference.float(), rtol=0.02, atol=0.002
    ))
    if not within_tolerance:
        raise RuntimeError(f"K8V4 attention mismatch max_abs={maximum}")
    if args.attention_mode in (
        "scalar", "conditional", "pair2", "pair3", "pair4"
    ) and not torch.all(counters == 0):
        raise RuntimeError("K8V4 counters did not self-reset")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_attention()
    graph.replay()
    torch.cuda.synchronize()
    graph_output = output.clone()
    graph.replay()
    torch.cuda.synchronize()
    graph_stable = bool(torch.equal(graph_output, output))
    if not graph_stable:
        raise RuntimeError("K8V4 CUDA graph replay diverged")

    for _ in range(10):
        launch_attention()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            launch_attention()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / args.iterations)

    report = {
        "schema_version": 1,
        "status": f"k8v4g{args.value_group_size}-byte-attention-validation",
        "gpu": torch.cuda.get_device_name(),
        "tokens": tokens,
        "batch": args.batch,
        "q_heads": args.q_heads,
        "kv_heads": heads,
        "splits": args.splits,
        "attention_mode": args.attention_mode,
        "value_group_size": args.value_group_size,
        "transform": args.transform,
        "page_bytes": page_bytes,
        "logical_slot_bytes": page_bytes / PAGE_TOKENS,
        "logical_compression_ratio": 512 / (page_bytes / PAGE_TOKENS),
        "byte_mismatches": byte_mismatches,
        "attention_max_abs": maximum,
        "within_rtol_0_02_atol_0_002": within_tolerance,
        "materialize_max_abs": materialize_maximum,
        "cuda_graph_bit_stable": graph_stable,
        "attention_microseconds": samples,
        "attention_median_microseconds": statistics.median(samples),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
