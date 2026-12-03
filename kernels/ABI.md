# Compressed-attention kernel ABI

The Rust serializer is normative. A GPU kernel is accepted only when it consumes
and produces those bytes exactly; an aligned device slot may have trailing zeros,
but no hidden side buffer is permitted.

Wire `format_version=1` fixes `arithmetic_order=deterministic_v1`: input and
trellis-code norms use a left-to-right f64 sum and f64 square root before one
f32 rounding; transforms and Viterbi use their documented f32 order. The
record stores decoder-ready fp16 gains, so attention never renormalizes a
trellis codeword. Contraction and fast math are disabled wherever a byte
decision depends on the result, and equal Viterbi costs choose the numerically
lowest predecessor. A backend must reject an unknown version or arithmetic
order.

No backend may retain an unpriced record side buffer or a persistent dense KV cache. Runtime
scratch (the decode workspaces below and the reusable BF16 prefill buffer of
`integrations/vllm/PATCH-CONTRACT.md`) holds no KV state between steps; the one persistent dense
copy is the vLLM plugin's opt-in `ULTRAVEC_KV_DENSE_PREFIX_TOKENS` diagnostic (off by default; no
retained result uses it).

## Implemented RTX 5090 specialization

This release builds two fail-closed rank-zero `sm_120` trellis profiles with bf16
input/output, head dimension 128, K rate 3, V rate 2, block size 16, and batch
one, at exact `M` in `{4,6}`. It provides contiguous and paged writes,
scalar/parallel decoders and correctness oracles, a warp-local exact-Viterbi
writer, and a 32-way split-K paged attention kernel specialized for GQA group
four. Cache write launches one 32-thread CTA per K or V component. The M4
writer assigns two lanes to each of 16 states and preserves the scalar strict
tie rule. The attention CTA is 256 threads arranged as 16 rows by 16 lanes; it
computes the trellis dots without materializing K and shares each decoded row
across four query heads. Combinations outside the implemented profiles are not compiled (see "Parameters outside the implemented profiles" below).

The scalar attention kernel merges paired 16-lane decode groups within a warp
before its eight-way shared-memory merge. Only the modes listed here are compiled and exposed.

The split kernel uses `q_heads * splits * 130 * sizeof(float)` bytes of
ephemeral partial-reduction workspace, `q_heads * (128 + protected_rank + (protected_rank > 0)) * sizeof(float)` bytes for transformed queries (128 floats per query head at rank zero), and one u32 arrival counter per KV head. That workspace is
reported separately from KV cache and persistent plan metadata; it is not a
hidden record side buffer.

## Cache-write inputs

- bf16/fp16 post-RoPE `K[token, kv_head, head_dim]`;
- bf16/fp16 `V[token, kv_head, head_dim]`;
- uint8 plan/config IDs per layer and KV head;
- physical slot mapping and block table.

## Cache slot for protected/trellis formats

Each logical row is `[K record | V record]`. Rows are packed without gaps in
a per-head subpage; zero alignment padding appears only at the end of each
physical subpage. Heterogeneous plans concatenate subpages using immutable
per-head offsets.
This is the layout priced by `KvRecordLayout` and
`integrations/vllm/allocation_contract.py`.

K record:

1. packed protected coefficient indices (none at rank zero, the profiles this release builds);
2. packed complement trellis emissions;
3. little-endian free-start state in exactly `ceil(M/8)` bytes;
4. fp16 protected-coordinate/full-row gain;
5. fp16 composed complement gain
   (`row_gain * complement_norm / trellis_code_norm`).

V record:

1. packed trellis emissions;
2. little-endian free-start state in exactly `ceil(M/8)` bytes;
3. fp16 composed direction gain (`row_norm / trellis_code_norm`).

## K8V4G128 v3 page

The un-rotated K8V4 page is exposed as `ultravec_k8v4g128_v3`. One 3,136-byte `(physical block, KV head)` page is:

1. bytes 0..31: sixteen little-endian fp16 K scales;
2. bytes 32..63: sixteen little-endian fp16 V scales;
3. bytes 64..2111: `K[16,128]` signed INT8 in token-major order;
4. bytes 2112..3135: `V[16,128]` signed INT4 in token-major nibble order.

There is no padding or side metadata. Every page format has its own versioned dtype
name (`integrations/vllm/PATCH-CONTRACT.md` says how the plugin selects it); the unversioned name
`ultravec_k8v4g128` is not accepted.

## K8V4G16 v4 page

K8V4's group-16 variant (un-rotated int8 keys; the replay's G16 row keys through H128) is exposed as
`ultravec_k8v4g16_v4`. One 3,392-byte `(physical block, KV head)` page is:

1. bytes 0..31: sixteen little-endian fp16 K scales;
2. bytes 32..287: eight little-endian fp16 V scales per token, in
   `[token, value_group]` order for 16-coordinate groups;
3. bytes 288..319: zero alignment padding;
4. bytes 320..2367: `K[16,128]` signed INT8 in token-major order;
5. bytes 2368..3391: `V[16,128]` signed INT4 in token-major nibble order.

The slot is 212 bytes and the logical BF16-to-packed ratio is 2.415x. Like
v3, version 4 uses `deterministic_v2` scale arithmetic, but it is not wire-compatible with v3:
the dtype, format version, page size, scale count, and payload offsets must all
match before a page is accepted. This ABI is opt-in through
`ULTRAVEC_KV_VALUE_GROUP_SIZE=16`; otherwise the K8V4 page is v3.

## H128, S8 and I5 pages

The rotated pages the manuscript reports (`ultravec_k8v4h128_v5`,
`ultravec_k8v4h128s8_v8` and `ultravec_k8v4h128s8i5_v10`) are specified by
`src/k8v4h128.rs`, `src/k8v4h128s8.rs` and `src/k8v4h128s8i5.rs`; their page sizes are
3,136, 3,392 and 3,232 bytes per sixteen tokens and KV head.

## Decode-attention operation

The decode-attention kernels must:

1. decode K records into registers/shared memory per tile;
2. apply scaled QK and an online softmax;
3. decode V only for the probability-times-V accumulation;
4. never materialize a persistent fp16/bf16 K or V cache (outside the opt-in dense-prefix diagnostic);
5. support GQA without expanding KV heads;
6. produce fp32 accumulation and bf16/fp16 output.

The correctness ladder is: serialized Rust record → scalar decoded attention →
GPU cache-write byte identity → GPU output within the declared tolerance →
sanitizer/race checks → whole-serving-loop A/B. Microbenchmark improvements
cannot establish a systems claim without the final serving A/B.

K8V4 exposes diagnostic `group2`, `group4`, `tensor16`, `tensor64`,
`tensor_page16`, and shared-logit fused symbols plus selected tensor two-pass
families. The unpaired two-pass score kernel performs INT8-WMMA QK over
64-token tiles and
writes transient fp32 logits. Four warps independently own its four 16-token
panels. The selected value kernel transposes P-times-V into V-transpose times
P-transpose and uses BF16 `mma.sync.aligned.m16n8k16` with fp32 accumulation.
It maps GQA7 onto 7/8 N columns, keeps V packed in shared memory, expands codes
directly into MMA operand registers, and folds each token's V scale into its
probability. The `pair2` variant uses two eight-column panels for two requests
and is valid only where both requests address the same physical prefix pages.

The common-prefix family emits separate prefix and tail partial records. The prefix shares tiles across four requests at batch four or more and across request pairs below that; the tail is unpaired and may use a different
compiled split profile. `ultravec_q4_reduce_two_d128` merges those two partial
arrays with the same fp32 max/denominator algebra as
`ultravec_q4_reduce_d128`. Prefix and tail split counts must sum to at most the
capture-time partial workspace (the largest loaded split profile plus four). The default paths compute the private
tail with the same separate score and value kernels; the explicit
`tensor_twopass_cascade_fused_tail` selector instead computes a tail of up to 512
tokens (QK, online softmax and packed-V accumulation) in one four-warp pass that
emits the same partial record, removing one launch and the tail logit round trip. Two-pass paths require at
least 64 tokens per split and fail closed otherwise. Transient fp32 logits and
partials are runtime scratch, never a persistent dense K/V cache.

All variants obey the same byte, partial-record, graph, and correctness
contracts. The default `auto` selector retains scalar below 4K and for unsupported
codecs/GQA groups; for the int-record dtypes at GQA7 it selects the two-pass path at batch four or larger and 8K or longer: the common-prefix form for a prefix of at least 4K shorter than the active context, four-request shared tiles for a fully shared active context, and the device-prefix dynamic path otherwise. RTX 5090 tuning selects split 64 for every two-pass decode at 8K or longer, and split 96 for `tensor_twopass_n8` at batch four and 16K+. The fused shared-logit kernel is
an explicit diagnostic that `auto` never selects.

## Parameters outside the implemented profiles

The trellis kernels are specialized at compile time: `kernels/src/ultravec_r0_d128.cu` compiles only the rank and memory combinations it specializes (rank zero at `M` in `{4,6}` for this release's profiles) and stops with `#error` otherwise, and `kernels/build.py` builds only the profiles in its table (head dimension 128, key rate 3, value rate 2, block size 16), besides the int pages. The Rust record format (`src/layout.rs`) is wider (trellis rates 1–4, memory from the rate up to 16, coefficient widths 1–8), and the replay's M=8 and M=10 rows use it. Writer and decode kernels for the T4 page's four-bit value rate are the manuscript's next step (Sec. 8) and are not built here.

Kernels never reinterpret a combination they were not built for.
