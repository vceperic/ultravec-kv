# State-indexed trellis kernel (timing ablation)

`ultravec_r0_d128.cu` here is the state-indexed variant of `kernels/src/ultravec_r0_d128.cu`,
kept byte for byte as measured (sha256 `f4dce99f…`, recorded as `state_table_source_sha256` in the `kernel-unified` and `kernel-ab-sized` manifests): its writer, decoders and attention
kernel index the reconstruction table by the `M`-bit state, so the table has `2^M` entries
where the window-indexed kernel's has `2^(M+b)`.

It exists for one measurement, the interleaved attention A/B that prices the window table: the `kernel-unified` bundle and its one-process-per-context rerun, `kernel-ab-sized`. `kernels/build.py --profile m6-state-table` builds it
against the window-indexed kernel's generated tables and the pinned toolchain, which makes it a timing ablation only --
it reads the first `2^M` entries of a `2^(M+b)`-entry table and is not byte exact to the
pinned codec. Do not measure quality with it.
