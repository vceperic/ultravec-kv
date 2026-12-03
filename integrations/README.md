# Serving integrations

The Rust record serializer and memory ledger are normative. Integration code
may change tensor shapes and add trailing alignment zeros, but it may not add
unpriced record side buffers, keep a persistent dense KV cache (outside the opt-in
`ULTRAVEC_KV_DENSE_PREFIX_TOKENS` diagnostic, off by default; runtime scratch holds no KV state
between steps) or reinterpret records.

- `vllm/` is the vLLM 0.20 plugin: it extends vLLM's packed-cache allocation seam
  with versioned UltraVec cache dtypes and leaves TurboQuant unmodified as a baseline
  (`vllm/PATCH-CONTRACT.md`).
- `ruler/qa-retry-floor.patch` is the one patch applied to RULER's QA generator for the
  long-context evaluation (`results/PREREG-longctx.md`).
- `reference_attention.py` is the dependency-free online-softmax oracle.

Compatibility checks establish that the expected seam exists; performance results
come from frozen, validated result bundles.
