# vLLM 0.20.0 integration contract

UltraVec-KV is a version-pinned general plugin plus a source seam in two vLLM
files (`vllm/config/cache.py`, `vllm/utils/torch_utils.py`). The seam registers
seven versioned byte dtypes as validated `CacheDType`s backed by `torch.uint8`:
`ultravec_k8v4g128_v3`, `ultravec_k8v4g16_v4`, `ultravec_k8v4h128_v5`,
`ultravec_k8v4h128k_v6`, `ultravec_k8v4sh128k_v7`, `ultravec_k8v4h128s8_v8` (S8, the
record the manuscript serves) and `ultravec_k8v4h128s8i5_v10` (the compact I5
candidate). It does not modify or relabel TurboQuant. Apply it to
an isolated vLLM 0.20.0 source checkout with:

```bash
python3 integrations/vllm/patch_vllm_source.py /path/to/vllm-0.20.0 --check
python3 integrations/vllm/patch_vllm_source.py /path/to/vllm-0.20.0
```

Build that checkout against Torch 2.11.0+cu128 and CUDA 12.8 without build
isolation. vLLM 0.20's stable-LibTorch extension uses the Torch 2.10+ boxed-op
ABI and does not compile against Torch 2.9.1 headers (the replay environment's).
The CUDA 13 vLLM 0.20.0 wheel is ABI-incompatible with cu128 Torch and was not
used for the retained bundles.
The validated source-build envelope is SM120-only Release code with
`CUDA_HOME=/usr/local/cuda-12.8`, `TORCH_CUDA_ARCH_LIST=12.0`, and the vLLM
`use_existing_torch.py` rewrite. A local version suffix such as `+cu128` is
accepted only when the base version remains exactly 0.20.0.
The vLLM build used for the retained RTX 5090 bundles includes the dense-model `_C`, stable
LibTorch, and FlashAttention 2 modules. It omits unrelated FlashAttention 3
and MoE extension targets, so the validation does not imply those targets were
built or tested.

The plugin owns an exact packed full-attention specification. For the K8V4 v3
page and block size 16 it allocates `(num_blocks, num_kv_heads, 3136)` bytes: 196 bytes per token
per KV head. V3 stores the 64-byte scale header first, all sixteen 128-byte K
rows second, and all sixteen 64-byte V rows last. The allocator-visible
page formula is `16 * num_kv_heads * 196`, the page of the Rust serializer (`src/k8v4.rs`);
`check_plugin.py` checks that vLLM's page accounting equals the plugin's slot size, and the native
S8 bundle records the page format it served (`format` in `summary.json`). The S8 page is 212 bytes per token and KV head
(3,392 per block), laid out by `src/k8v4h128s8.rs`.

The implemented backend supports BF16 model tensors, head dimension 128,
GQA groups 4/5/7, ragged decode batches, mixed decode/prefill, allocation-bounded
initial and continuation prefill, and block size 16. Decode uses fixed capture-safe
workspaces and selects an available compiled 1/2/4/8/16/32/48/56/64/72/80/96/128 split profile from context length. The selected long-context two-pass path uses a
transient fp32 logit workspace sized at engine initialization; it is scratch,
not a persistent dense K/V shadow. Store consumes vLLM's separate K/V tensors
directly and performs no concatenation allocation.

`ULTRAVEC_KV_DECODE` is a diagnostic selector; its values (listed in `ultravec_vllm/runtime.py`) include `scalar`, `scalar_staged`,
the pair micro-tiles, `group2`, `group4`, `tensor16`, `tensor64`,
`tensor_page16`, `tensor_twopass`, `tensor_twopass_n8`,
`tensor_twopass_fused`, `tensor_twopass_pair2`,
`tensor_twopass_cascade`, and `tensor_twopass_cascade_fused_tail`. The default selector is `auto`. For the int-record dtypes at GQA7 it keeps the scalar kernel below 4K tokens. At batch four or more and 8K+ it uses the cascade form when the common prefix is at least 4K and shorter than the active context, four-request shared tiles (`tensor_twopass_group4`) when the prefix covers the whole context, and otherwise `tensor_twopass_dynamic`, which reads the prefix length from a graph-stable device scalar (`tensor_twopass_n8` when no such scalar is passed). Below batch four or 8K it uses the pair micro-tiles (`pair4` at batch one, `pair2` otherwise; `pair3` is an explicit selector). The private
tail uses separate tensor score/value stages; the explicit
`tensor_twopass_cascade_fused_tail` selector runs a tail of at most 512 tokens in one
four-warp online-softmax pass instead. The two-pass runtime fails closed
below 64 tokens per split. Unsupported codecs and GQA groups retain scalar.

The metadata builder does not accept vLLM's cascade attention, which would take decode out of the full-model CUDA graph. It keeps a common prefix of at least 4K (without ALiBi, sliding/local attention or decode-context parallelism) in a device scalar that the captured decode dispatches on. The prefix kernel shares K/V tiles across four requests at batch four or more, and across request pairs below that. The per-request
tail has its own split plan, and `ultravec_q4_reduce_two_d128` merges the two
softmax states inside the captured graph. Forced paired mode rejects a prefix
shorter than the active context rather than aliasing request-specific pages.

Cache update writes each scheduled chunk before attention. Initial chunks use
their raw BF16 K/V with bundled FlashAttention 2. Continuations materialize up to `ULTRAVEC_KV_PREFILL_BATCH` requests (default 8) from their physical pages into one reusable BF16 scratch buffer before FlashAttention 2. They allocate neither a quadratic attention matrix nor a persistent dense shadow cache; the opt-in `ULTRAVEC_KV_DENSE_PREFIX_TOKENS` diagnostic (off by default) allocates a persistent per-layer BF16 prefix copy. Sliding windows, ALiBi
and logit caps are rejected with an explicit error; speculative decoding is neither supported
nor tested (the backend does not treat draft tokens as decode). The
record the manuscript serves is S8 (`ultravec_k8v4h128s8_v8`); the other
dtypes are the un-rotated K8V4 page (v3), its group-16 variant (v4), the H128 int4 page (v5), the compact I5 candidate (v10) and two key-only rotations (v6, v7) that no retained result uses. The plugin serves one page format
per process: `ULTRAVEC_KV_TRANSFORM` (`none`, `h128`, `h128k`, `sh128k`, `h128s8`, `h128s8i5`) and
`ULTRAVEC_KV_VALUE_GROUP_SIZE` (128, or 16 for the un-rotated group-16 page) select it, and
`--kv-cache-dtype` must name the matching dtype; S8 is `ULTRAVEC_KV_TRANSFORM=h128s8` with
`--kv-cache-dtype ultravec_k8v4h128s8_v8` (the native driver sets both).

## Comparison protocol

The native campaign (`scripts/run_production_validation_5090.py`, backends `bf16` and `ultravec`) uses the same pinned model, weight dtype, request trace, memory-utilization cap, CUDA-graph policy and scheduler limits for BF16 and the UltraVec dtype, and reports record bytes, observed vLLM allocation, and throughput at each trace and concurrency over three seeds. FP8 and TurboQuant are compared only offline (the replay and RULER protocols) and are not served natively in this release.

The retained native-vLLM evidence for S8 is
`results/generated/native-s8/` (the I5 candidate's is `results/generated/native-i5-candidate/`,
which carries no claim), whose quality, sanitizer and serving-matrix results come from
`scripts/run_production_validation_5090.py`; `results/PAPER-MAP.md` states what it
supports, including the measured serving boundary.
