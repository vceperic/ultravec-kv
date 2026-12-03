# Result bundles

- `runs/` is ignored scratch output and cannot support a claim.
- `generated/<experiment>/` contains the retained, immutable bundles; the claim-bearing ones are `validated-clean-evidence`.
- Every generated bundle includes `manifest.json` and its declared result files.
- A claim-bearing `manifest.json` must declare `status: validated-clean-evidence`; a
  bundle with any other status (for example the RULER pilot's `pilot-not-claim-evidence`,
  or the compact candidate's `validated-scoped-quality-and-systems-sanitizer-blocked`) may
  support explicit diagnostics but cannot enable a registry claim. Every manifest
  records the exact experiment ID (the RULER pilot records its tier's, `longctx-ruler`), source hash, command, seed, data/model revisions, calibration hash, hardware, and environment. The S8 bundle's `summary.json` carries its campaign's own status (`validated-scoped-quality-and-systems-diagnostics`: the quality and sanitizer gates pass, and the systems measurements are reported as measured); a bundle's evidence status is the one in its manifest.

The bundles the manuscript reads (all `validated-clean-evidence` except the RULER pilot and the I5 candidate below, codec = the `ultravec` crate at tag `v0.1.0`; the last paragraph names the commit each bundle recorded):

- `generated/quality-unified/`: the value-codec quality table, 21 arms on
  Qwen2.5-7B-Instruct and Llama-3-8B (8 x 8,192 tokens each) and Mistral-7B-v0.1
  (16 x 4,095) under the offline replay protocol, with the TurboQuant port check
  (`turboquant-port.json`); its bf16 replay control is exact on all three models; carries
  `unified_value_codec_quality`.
- `generated/quality-hybrid/`: the supplementary hybrid key-row test against KIVI; its
  shared rows equal `quality-unified`'s; no registry claim.
- `generated/quality-seeds/`: the two head-to-head cells under five rotation seeds;
  the scalar rows run once, and they and the seed-42 trellis rows equal `quality-unified`'s; second required bundle of the same claim.
- `generated/kernel-unified/`: byte parity of the window-indexed kernels on all six
  trellis profiles (36,000 rows, zero byte mismatches, exact decode) and the interleaved
  state-vs-window attention A/B; carries
  `unified_trellis_kernels`.
- `generated/codec-diag/`: direction-error ladders and Gaussianity statistics on
  real post-RoPE rows; diagnostic.
- `generated/codec-diag-llama/`: the same ladders and statistics on Llama-3-8B, over
  the same (layer, head) cells; diagnostic.
- `generated/quality-turboquant-3bit/`: vLLM 0.20's two three-bit TurboQuant presets under
  the replay, with their own port check (`turboquant-port.json`, all four presets); its bf16
  and T4 rows must equal `quality-unified`'s; supplementary.
- `generated/quality-seeds-m10/`: the M=10 trellis rows, plain and rescued, under the five
  rotation seeds; its seed-42 rows must equal `quality-unified`'s; supplementary.
- `generated/quality-g16-rotated/`: the group-16 int4 value control with the H128 rotation, beside the unrotated G16 and T4 rows, which equal `quality-unified`'s (the run's own check covers bf16 and T4); supplementary.
- `generated/codec-diag-g16-rotated/`: the direction-error ladders of all three models with the rotated group-16 row added; its other direction errors equal `codec-diag`'s and `codec-diag-llama`'s bit for bit (the per-model attention-KL, logit-error and value-error figures agree with `codec-diag` to within 5e-7 relative, and the per-cell attention KLs to within 6e-6; Llama's are identical); diagnostic.
- `generated/kernel-ab-sized/`: the window-table A/B rerun with one process per context, so that the bf16 reference kernel is sized to the context; supplementary.
- `generated/kernel-sanitizers/`: the two rank-zero trellis profiles under memcheck,
  racecheck, synccheck and initcheck, eight cases, byte parity rechecked in each;
  supplementary.

- `generated/longctx-ruler/`: the pre-registered RULER long-context evaluation
  (`PREREG-longctx.md`), eight model-and-length cells, eight arms, 30 samples per task;
  T4 and S8 the only arms non-inferior to bf16 in all eight; carries `longctx_task_noninferiority`.
  `generated/longctx-ruler-pilot/` is its timing pilot and correctness check
  (`pilot-not-claim-evidence`; no accuracy computed; the bf16 arm equals Hugging Face
  `generate` on the same prefilled cache on 104 of 104 samples).
  `longctx-samples-regeneration.json` records the sample files before and after the
  RULER QA-loop patch (`integrations/ruler/qa-retry-floor.patch`).

`generated/native-s8/` holds the sparse-FP8 record's
byte parity (zero mismatches), its sanitizer suite (17 of 17 cases), its native-vLLM
two-model quality and the three-seed Qwen2.5-7B serving matrix (2.202× bf16 capacity), and carries
`sparse_rescue_two_model_quality`.

`generated/native-i5-candidate/` holds the compact rescue candidate and carries no claim.

The vLLM path of this release writes each scheduled chunk into its compressed page before
attention (`integrations/vllm/PATCH-CONTRACT.md`), so in every chunk after a window's first the current token is attended from its page; the first chunk attends to its own raw bf16 K/V, as the plugin's prefill does when no earlier page exists.

Commit identifiers in the manifests and in `PREREG-longctx.md` refer to the source repository
in which the bundles were produced, and `computation_sha256` identifies the source tree each
bundle was computed from (it differs from the hash of the released files). `quality-unified`,
`quality-seeds` and `quality-hybrid` record the `ultravec` crate at `d78bdd79`, the commit
`Cargo.lock` pins. The supplementary bundles (`quality-turboquant-3bit`, `quality-seeds-m10`, `quality-g16-rotated`, `kernel-sanitizers`, `kernel-ab-sized`) and the `codec-diag-llama` and `codec-diag-g16-rotated` diagnostics record the crate at `d78bdd79` as well. `kernel-unified` and `codec-diag` record the crate's `v0.1.0` tag at commit `a1a23134`, from
before the crate was published as a single-commit repository; the published `v0.1.0` tag, which
`Cargo.lock` pins, is commit `d78bdd79`. `longctx-ruler` and its pilot carry no `ultravec_crate` field (`run_longctx_5090.py` does not write one); the source trees they ran from (`source_revision`) pin `d78bdd79` in `Cargo.lock`. The two native-vLLM bundles (`native-s8`, `native-i5-candidate`), whose int records do not use the crate, carry no `ultravec_crate` field either.
