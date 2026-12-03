# UltraVec-KV

Reference implementation and reproducibility artifact for **UltraVec-KV: A Trellis-Coded Value
Cache and Decoder-Native Keys for Long-Context LLM Serving** (V. Čeperić). MIT License.

UltraVec-KV stores the KV cache of decoder-only LLMs in complete sixteen-token pages built
from one key row and a choice of value rows. On one frozen cache-replay protocol over
Qwen2.5-7B, Mistral-7B and Llama-3-8B, its calibration-free four-bit trellis value row (T4,
200 resident bytes per token and KV head against bf16's 512) beats row-scaled int4, vLLM's FP8
cache and all four of vLLM 0.20's TurboQuant presets on perplexity, top-1 agreement and
log-probability drift on all three models and five rotation seeds, and un-rotated group-16 int4 (G16, 212 bytes) on top-1 agreement and drift. On pre-registered RULER
tasks at 4K–32K, T4 and the rescued int4 row S8 are the only compressed caches evaluated that
are non-inferior to the bf16 cache (two-point margin) in all eight model-and-length cells, and
S8 serves natively in vLLM 0.20 on Qwen2.5-7B (one RTX 5090) with 2.20× the resident KV tokens of bf16 and exceeds bf16 throughput at unique 32K contexts at concurrency 8 and 16 (not on the 16K shared-prefix traces).

This repository holds the serializers that define the page bytes, the CUDA kernels for the int
pages and the rank-zero trellis record, each checked byte for byte against the Rust
serializer, a vLLM 0.20 plugin whose page sizes equal the Rust serializers' (3,136, 3,392 and 3,232 bytes; the S8 bundle records the format it served), the
quality and long-context protocols, and the result bundles the manuscript reads.

| Record | Key row | Value row | Resident bytes per token and KV head | Source |
|---|---|---|---|---|
| bf16 cache | bf16 | bf16 | 512 | — |
| **T4** | H128 int8 | four-bit trellis direction code | 200 | `src/trellis.rs` |
| V4H | H128 int8 | row-scaled int4 | 196 | `src/k8v4h128.rs` |
| **S8** | H128 int8 | int4 with an eight-value sparse-FP8 tail rescue | 212 | `src/k8v4h128s8.rs` |
| I5 | H128 int8 | compact rescue (candidate) | 202 | `src/k8v4h128s8i5.rs` |
| G16 | H128 int8 | group-16 int4, no value rotation (control; replay) | 212 | `scripts/kv_quality_unified.py` (`k8h+v4g16`) |

The key row is a normalized Sylvester H128 rotation with a per-row int8 scale. The trellis is
the open-source `ultravec` crate ([ultravec-ann](https://github.com/vceperic/ultravec-ann),
tag `v0.1.0`), pinned in `Cargo.toml` and `Cargo.lock`; `src/trellis.rs` keeps this artifact's
wire format and its f64 row-norm arithmetic (`deterministic_v1`) and shares rotation,
standardization and Viterbi with the crate. T4 needs no calibration data (the rotated key and value rows of all three models are close to Gaussian: kurtosis within 0.05 of 3, under 1% of a row's energy in the mean component; `codec-diag`, `codec-diag-llama`), and every bundle
except `quality-hybrid` (whose de-hub key rows are fit on AG-News text) records the SHA-256 of
an empty calibration input.

## Results at a glance

Offline cache replay on one frozen protocol (WikiText-2 test; Qwen2.5-7B-Instruct and
Llama-3-8B over 8 × 8,192 tokens, 65,528 scored tokens each; Mistral-7B-v0.1 over 16 × 4,095,
65,504 scored), rotation seed 42. Each cell is the perplexity ratio to bf16 · the
teacher-forced top-1 agreement with bf16 · the p99 absolute target-logprob drift. KIVI's cells
are scored against bf16 rows read through the same position-dependent attention
(`tiered-bf16`), and TurboQuant's are vLLM's default form, which keeps the first and last two
layers in bf16. The bf16 replay reproduces the teacher-forced pass exactly on every model
(`results/generated/quality-unified/`).

| Row | Bytes | Qwen2.5-7B | Mistral-7B | Llama-3-8B |
|---|---|---|---|---|
| **T4** | 200 | 1.00139 · 97.63% · 0.348 | 1.00030 · 98.86% · 0.135 | 1.00125 · 97.97% · 0.211 |
| T4 at M=10 (same 200 bytes; replay only) | 200 | 1.00170 · 97.84% · 0.298 | 1.00036 · 98.96% · 0.118 | 1.00072 · 98.25% · 0.182 |
| T4R (T4 with a 16-byte residual rescue; replay only) | 216 | 1.00106 · 97.87% · 0.306 | 1.00032 · 98.93% · 0.121 | 1.00087 · 98.16% · 0.185 |
| T4R at M=10 (replay only) | 216 | 1.00131 · 97.97% · 0.262 | 1.00029 · 99.02% · 0.110 | 1.00045 · 98.31% · 0.163 |
| T3 (three-bit trellis value row, M=8) | 184 | 1.00549 · 96.40% · 0.549 | 1.00135 · 98.33% · 0.210 | 1.00333 · 97.16% · 0.324 |
| V4H | 196 | 1.00381 · 96.87% · 0.439 | 1.00085 · 98.44% · 0.179 | 1.00180 · 97.70% · 0.257 |
| G16 (group-16 int4 V, no V rotation) | 212 | 1.00274 · 97.46% · 0.370 | 1.00068 · 98.73% · 0.150 | 1.00201 · 97.70% · 0.232 |
| G16 with H128 rotation on V (supplementary) | 212 | 1.00228 · 97.52% · 0.354 | 1.00053 · 98.86% · 0.141 | 1.00125 · 98.04% · 0.207 |
| S8 | 212 | 1.00237 · 97.76% · 0.326 | 1.00026 · 98.84% · 0.127 | 1.00117 · 98.09% · 0.198 |
| KIVI, 4-bit (bf16 recent-token window) | 166–171 | 1.00160 · 97.81% · 0.326 | 1.00071 · 98.84% · 0.147 | 1.00101 · 98.14% · 0.222 |
| vLLM FP8 (E4M3) | 256 | 2.45691 · 69.65% · 11.345 | 1.00131 · 98.46% · 0.185 | 1.00243 · 97.36% · 0.299 |
| vLLM FP8 (E4M3), per-layer scales from the scored window | 256 | 2.05235 · 75.46% · 10.008 | 1.00085 · 98.51% · 0.181 | 1.00249 · 97.52% · 0.295 |
| vLLM TurboQuant k8v4 (default) | 236–241 | 1.01138 · 95.26% · 0.751 | 1.00168 · 98.16% · 0.237 | 1.00419 · 96.92% · 0.370 |
| vLLM TurboQuant 4bit-nc (default) | 181–188 | 1.01947 · 93.94% · 1.017 | 1.00257 · 97.58% · 0.302 | 1.00850 · 96.11% · 0.493 |
| vLLM TurboQuant k3v4-nc (default) | 167–174 | 1.05920 · 89.43% · 1.862 | 1.00717 · 96.30% · 0.500 | 1.02164 · 93.65% · 0.835 |
| vLLM TurboQuant 3bit-nc (default) | 153–161 | 1.07036 · 88.65% · 1.962 | 1.00995 · 95.64% · 0.605 | 1.02989 · 92.58% · 1.014 |

- **Values take the trellis.** At 200 resident bytes, T4 beats row-scaled int4, vLLM's FP8 cache (with unit scales and with per-layer scales taken from the scored window) and all four of vLLM's TurboQuant presets (the two three-bit ones in `quality-turboquant-3bit`) on perplexity, top-1 agreement and drift on all three
  models and at all five rotation seeds (`quality-seeds`), with its perplexity ratio to bf16
  between 1.00030 and 1.00301 on every model and seed; for four bytes more than V4H it has
  18–26% lower p99 drift at every seed, and lower than V4H's in each of the 32 scored windows at every seed (by at least 0.023); in every window at every seed it also has the higher top-1 agreement and the lower drift than vLLM's unit-scale FP8 cache and the k8v4 and 4bit-nc TurboQuant presets in either form (per-window `chunks` in `quality-seeds` and `quality-unified`); and on real value rows of all three models it halves V4H's direction error (Qwen 0.0066 against 0.0132, Mistral 0.0064 against 0.0131, Llama 0.0065 against 0.0134) and has 23–26% less than G16's and 7–9% less than the rotated group-16 row's at thirteen fewer row bytes (`codec-diag-g16-rotated`), below V4H's and G16's in every one of the 48 (layer, head) cells (`codec-diag`, `codec-diag-llama`) and the rotated group-16 row's in 46 of them (`codec-diag-g16-rotated`); on the attention-weighted value error the bundles also record, T4 is below V4H and G16 on all three models but above the rotated group-16 row (0.065 against 0.061 on Qwen, 0.060 against 0.057 on Mistral, 0.066 against 0.061 on Llama). It beats
  group-16 int4, at twelve fewer bytes, on all three metrics at the protocol's seed and on
  agreement and drift at every seed (G16 has the lower perplexity ratio at one Qwen and three
  Mistral seeds, by at most 0.0003). Group-16 int4 with the H128 rotation on values (212 bytes, `quality-g16-rotated`) is the stronger control: at the protocol's seed T4 is ahead of it on all three metrics on Qwen and Mistral (on Mistral's top-1 by two tokens) and on Llama level on perplexity and behind on top-1 agreement and drift; across the five seeds T4 keeps the lower drift on Qwen and Mistral, the rotated row has the lower drift at four seeds on Llama, the higher top-1 agreement at one Qwen, three Mistral and three Llama seeds (on Qwen and Mistral by at most 23 and 13 tokens), and the lower perplexity ratio at one Qwen, three Mistral and one Llama seed; the M=10 row at T4's 200 bytes, and its rescued form at 216, beat it on all three metrics at every seed on all three models. Against S8 the ordering depends on the model and the seed: at every seed S8 keeps the lower drift on all three models, the higher top-1 agreement on Qwen and the lower perplexity ratio on Mistral; with the same sixteen-byte rescue
  (T4R), the trellis row beats S8 on all three metrics at every seed on Qwen and Llama (on
  Qwen's top-1 by one token at one seed) and on agreement and drift on Mistral, where S8 keeps
  the lower perplexity ratio by 0.00006 to 0.00026. Four-bit KIVI reaches comparable loss with 14–17% fewer resident bytes by keeping a bf16 recent-token window (at every seed T4 has the lower drift on Mistral and Llama, KIVI the higher top-1 agreement on Qwen and Llama and the lower drift on Qwen, and the perplexity ordering changes with the seed); what T4 offers against it
  is a fixed per-row record with no recent-token window or position-dependent state, which
  paged serving and the byte-exact kernels rely on, rather than a lower loss per byte. At the
  same 200 resident bytes a larger memory, M=10, has the higher top-1 agreement and lower drift than M=6 at every one of five seeds on all three models, the two seed ranges disjoint (`quality-seeds-m10`; perplexity orders them differently from seed to seed); the plain M=10 row also beats V4H on all three metrics at every seed on all three models and, at twelve fewer bytes, G16 on all three metrics and S8 on top-1 agreement and drift at every seed on all three models, and S8 on perplexity at every seed on Qwen and Llama (the ordering T4R holds against S8 at 216 bytes), and against four-bit KIVI it has the lower drift at every seed on all three models (by 0.019 to 0.043), the higher top-1 agreement on Mistral and Llama, and on Mistral the lower perplexity ratio; the rescued M=10 row is ahead of four-bit KIVI on all three metrics at every seed; with the rescue, at 216 bytes, its worst seed has a higher top-1 agreement and a lower drift than any other compressed row at any seed, on every model. M=6 is the kernel's choice of a smaller table rather than the codec's best. At three bits and 184 resident bytes (T3) the trellis row trails V4H on all three metrics on all three models at the protocol's seed, the only seed T3 was run at, so four bits is the operating point; at that seed T3 is still ahead of every TurboQuant row in the table, in either form, k8v4 at 236–241 bytes included, on all three metrics on all three models.
- **Keys keep eight bits.** A rank-zero trellis on both tensors (88 bytes per token and KV head)
  multiplies Qwen2.5-7B perplexity 18.3×. Direction-error ladders trace this to the key row (a
  three-bit trellis key leaves an attention KL of 0.59 on Qwen, 0.016 on Mistral and 0.030 on Llama against at most 0.00173 for the rotated int8 row, and the four-bit trellis key at M=10, at 70 row bytes, still leaves 106–116 times the int8 row's attention KL on all three models; `codec-diag`, `codec-diag-llama`), which is why every record keeps the H128 int8 key row. Dropping the
  H128 rotation from both rows (the K8V4 control, same 196 bytes) degrades Qwen perplexity
  four times as much as V4H (1.01548 against 1.00381; three times on Llama, twice on Mistral),
  and the ladders show the rotation lowering, on Qwen, both the key row's attention KL (0.0075 to
  0.0017) and the value row's direction error (0.0240 to 0.0132).
- **Long context.** On the pre-registered RULER evaluation (13 tasks, 30 samples per task;
  Qwen at 4K–32K, Mistral and Llama at 4K and 8K, native lengths; context prefilled in bf16,
  questions and answers read the quantized cache), T4 and S8 are the only compressed caches
  evaluated that are non-inferior to the bf16 cache at a −2.0-point margin in all eight
  model-and-length cells (T4 −0.56 to +0.26 points, S8 −0.48 to +0.69; paired bootstrap 95%
  intervals, none of which excludes zero, with lowest bounds −1.61 for T4 and −1.29 for S8, so no difference from bf16 is claimed; no multiplicity correction across cells, which an all-eight-cells verdict does not need, since it requires every cell's test to pass, an intersection–union test). Four-bit KIVI and TurboQuant k8v4 are inconclusive in
  one cell each and TurboQuant 4bit-nc in four; three TurboQuant intervals lie wholly below zero though inside the margin (k8v4 at Qwen 4K and Llama 4K, 4bit-nc at Llama 4K), and no interval of T4 or S8 does. No difference between T4 or S8 and four-bit KIVI is claimed. vLLM's FP8 cache is inferior on Qwen at every length and two-bit
  KIVI in every cell; T4 and S8 score 4.19–17.45 and 4.36–17.31 points above two-bit KIVI, with every interval excluding zero (lowest bounds +2.17 and +2.41), at about twice its bytes.
- **Native vLLM serving (S8).** Under the replay, S8 is ahead of vLLM's FP8 cache (unit and per-layer scales) at 212 resident bytes against 256 and of all four TurboQuant presets in both forms, on all three metrics on all three models. On one RTX 5090, serving Qwen2.5-7B, the S8 record holds 517,456 resident KV tokens
  against 234,992 for bf16 (2.202×, below its 2.415× page ratio because the S8 run's engine left about 9% less memory for the KV cache than the bf16 run's; the bundle records the two capacities, not a memory breakdown), passes every frozen quality
  gate on Qwen2.5-7B and Mistral-7B (perplexity ratio 1.00156 and 1.00040, p99 drift 0.294 and
  0.144, all eleven Qwen answer probes; scored through vLLM's chunked prefill, whose first chunk per window, a quarter of the positions, attends in bf16), and exceeds bf16 throughput at unique 32K contexts at
  concurrency 8 and 16 (1.008× and 1.018× over three seeds, with 2.2–2.5% less board energy per token); no request failed in the saturation runs. At the other five measured points, including both shared-prefix traces at 16K,
  it runs at 0.882–0.986× of bf16, so the campaign's frozen systems targets (2.3× capacity, 0.97× and 0.98× shared-prefix throughput at concurrency 8 and 16) are not all met. Besides the cache dtype, the one engine flag that differs between the bf16 and compressed runs is cascade attention, which the compressed runs enable so that vLLM reports the common prefix the plugin's shared-prefix decode path reads; the plugin declines vLLM's cascade kernel, so that kernel runs in neither arm. The compact I5 candidate (202 resident bytes) holds 566,608 resident KV tokens against 236,752 for bf16 in its own campaign (2.393×), passes the same quality gates (perplexity ratio 1.00161 and 1.00046, p99 drift 0.294 and 0.168, all eleven Qwen answer probes), exceeds bf16 throughput at unique 32K and concurrency 16 (1.002×) and draws less board energy per token than bf16 at every point its bundle records (0.883–0.985×); its writer is byte-exact and its CUDA-graph replays are bit-stable, and it has passed six of its seventeen sanitizer cases; the next, a shared-prefix synccheck case, did not finish within 15 minutes, so the suite is incomplete and the record remains a candidate that carries no claim.
- **Kernels.** The window-indexed CUDA trellis writer (a warp-local exact Viterbi) and its
  decoders are byte-exact to the crate on six profiles (36,000 seeded random rows, zero byte
  mismatches, exact decode, no paged-slot mismatch, and attention within one bf16 ulp of an
  fp32 attention reference over the decoded record, `attention_max_bf16_ulp`; the protected profiles' dense-page and dense-tail attention checks reach 4 and 15 ulp; at the two rank-zero profiles they also pass memcheck, racecheck, synccheck and initcheck, eight of eight cases, `kernel-sanitizers`). In a warm-cache, batch-one A/B at 2K–32K, the window-indexed table
  costs 1.1–4.8% of the all-trellis record's attention-kernel time over the state-indexed
  table, rising from 1.1% at 2K to 4.8% at 16K and no further at 32K; on real value rows of all three models at the four-bit rate and equal trellis memory, it halves the value direction error (0.0051 against 0.0101, 0.0050 against 0.0099 and 0.0051 against 0.0100, a ratio between 0.48 and 0.52 in every one of the 48 cells), and at T4's own M=6 it has 35% less than the state-indexed table at M=8 on the same 67-byte row; at the timed record's own two-bit value rate and M=6, again at equal memory, it has 32% less on average, in every one of the 48 cells (0.0890 against 0.1326 on Qwen, 0.0893 against 0.1307 on Mistral, 0.0891 against 0.1317 on Llama; `codec-diag`, `codec-diag-llama`). A rerun with one process per context (`kernel-ab-sized`), which sizes the bf16 reference kernel to each context, on the measurement host's toolchain and driver 615.71.10, prices the window table at 0.4–3.4%; against that reference the window-indexed attention kernel of this all-trellis record takes 1.05–3.6× the bf16 kernel's time from 32K down to 2K (1.3–5.0× with its query transform), for a record that also decodes trellis keys inside attention, which T4, with its int8 key row, does not. Those ratios are the rerun's own: its window-indexed kernel takes 12.1–12.8 µs longer than in the main A/B at every context and its query transform about twice as long (29–32 against 15 µs in the window-arm files, the recorded `transform_query_median_microseconds`), while the context-sized bf16 kernel at 32K takes 128.5 µs against the main A/B's 129.3 µs; at 32K, where the main A/B's bf16 reference is also sized to the context, the main A/B's ratios are 0.95× and 1.05× with the query transform.

Scope, as the manuscript states it: the records target dense decoder attention (the int-record kernels and the vLLM plugin accept GQA groups of 4, 5 and 7 and no sliding window, so the native Mistral-7B runs disable it, their 4,095-token windows staying inside it; the rank-zero trellis kernels are specialized for group four) at
head dimension 128, and all GPU measurements are on one RTX 5090. T4 is evaluated under the
offline replay and RULER protocols, and the kernel parity tests cover the trellis codec at the
rank-zero and protected records rather than at the T4 page. Its 3,200-byte page is priced by the ledger equation but not yet serialized, and its
native vLLM integration (the page layout, a registered cache dtype, the four-bit writer and
the decode-path window gather, whose four-bit (1,024-entry) table has not been timed (the A/B above times the rank-zero record's tables), the fold of the trellis
rotation rounds and the current-token write) is the manuscript's next step (Sec. 4, 8), so the
native serving figures above are for S8. `results/claims.toml` registers each claim and its
bundles, and `results/PAPER-MAP.md` maps them to the manuscript's sections.

## Quick check (CPU)

```bash
python3 scripts/reproduce.py doctor   # READY or NOT READY per tier: missing tools, files, variables, pinned packages
python3 scripts/reproduce.py check    # rustfmt, clippy, Rust tests, validators, protocol tests
python3 scripts/reproduce.py smoke    # check, plus page-layout and reference-attention smoke cases
python3 scripts/validate_claims.py --strict   # every enabled claim's required bundles are clean evidence
```

`check` needs Rust (`rust-toolchain.toml`), Python 3.12 with numpy and CPU torch (which `doctor` does not probe, since the CPU and GPU torch builds carry different version tags); the tests
that also need transformers, datasets, aiohttp or the upstream KIVI and vLLM trees are skipped
without them. The first build fetches the pinned `ultravec` crate. The same tiers run in the
CPU image:

```bash
docker build -t ultravec-kv . && docker run --rm ultravec-kv
```

Continuous integration (`.github/workflows/ci.yml`, on every push and pull request) first
scans every shipped file, the result bundles included, for machine paths and credentials. It
then runs rustfmt, clippy with warnings as errors and the Rust tests with `--locked`, the
protocol, claim and release validators and the Python tests, repeats the claim and release
validators and the Python tests on a copy of the tree without Git history or build output, and runs `smoke` in the Docker
image.

## Reproducing the result bundles

| Tier or command | Bundle under `results/generated/` | Hardware and time | Manuscript |
|---|---|---|---|
| `quality-unified` | `quality-unified`: the main value-codec quality table under the offline replay (the rotated group-16 control, the three-bit TurboQuant presets and the hybrid key rows are in their own bundles) | RTX 5090, about 4 h | Sec. 6.1–6.3 |
| `quality-seeds` | `quality-seeds`: the head-to-head cells under five rotation seeds | RTX 5090, about 2.5 h | Sec. 6.1, 8 |
| `quality-seeds-m10` | `quality-seeds-m10`: the M=10 trellis rows, plain and rescued, under the same five seeds | RTX 5090, about 8 h (CPU-bound encoding) | Sec. 6.1, 6.3, 8, 9 |
| `quality-hybrid` | `quality-hybrid`: the supplementary hybrid key-row test against KIVI | RTX 5090 | Sec. 6.4 |
| `codec-diag` | `codec-diag`: direction-error ladders and Gaussianity statistics on real K/V rows of Qwen2.5-7B and Mistral-7B | RTX 5090 for the row dump, CPU for the codecs | Sec. 3.3, 6.2 |
| `kernel-sanitizers` | `kernel-sanitizers`: the rank-zero trellis kernels under the four CUDA sanitizers | RTX 5090 | Sec. 5.5, 6.7 |
| `codec-diag-llama` | `codec-diag-llama`: the same ladders and statistics on Llama-3-8B | RTX 5090 for the row dump, CPU for the codecs | Sec. 6.2 |
| `quality-turboquant-3bit` | `quality-turboquant-3bit`: vLLM's two three-bit TurboQuant presets under the replay | RTX 5090, about 25 min | Sec. 6.3 |
| `quality-g16-rotated` | `quality-g16-rotated`: the group-16 control with the H128 rotation on values, beside G16 and T4 | RTX 5090, about 30 min | Sec. 6.1 |
| `codec-diag-g16-rotated` | `codec-diag-g16-rotated`: the direction-error ladders with the rotated group-16 row added, all three models | RTX 5090 for the row dump, CPU for the codecs | Sec. 6.2 |
| `kernel-unified` | `kernel-unified`: trellis kernel byte parity (the `kernel-unified` tier in this release regenerates only the two rank-zero profiles) | RTX 5090, CUDA 12.8, LLVM 20 | Sec. 6.7 |
| `scripts/run_longctx_5090.py` | `longctx-ruler`: the pre-registered RULER evaluation | RTX 5090, about 32 h at 30 samples per task | Sec. 6.5 |
| `scripts/run_production_validation_5090.py` | `native-s8`: S8 native quality, sanitizers and serving matrix; the `cuda` and `qwen_arithmetic_8k_64_token` blocks of its `summary.json` come from separate runs whose outputs are hashed under `source_run_sha256` (`byte_probe`, `isolated_8k_probe`, `qwen_arithmetic_quality`) and whose commands are not recorded, and the pair-versus-uniform check is not part of this release | RTX 5090, vLLM 0.20.0 | Sec. 6.6 |
| the three `run_production_validation_5090.py` commands in its manifest (`--ultravec-layout h128s8i5`); its codec-selection step is not part of this release (its output is hashed under `source_run_sha256.codec_selection`), and its `probe_k8v4_d128.py` and `bench_decode.py` lines name the focused CUDA checks (`cuda_focused` in `summary.json`), not complete invocations | `native-i5-candidate`: the compact I5 candidate | RTX 5090, vLLM 0.20.0 | Sec. 6.6 |
| `scripts/run_longctx_5090.py --pilot --num 1` on the pilot samples its manifest records | `longctx-ruler-pilot`: the timing pilot and correctness checks that sized the RULER run | RTX 5090 | Sec. 5.4 |

GPU tiers run with `python3 scripts/reproduce.py <tier> --allow-gpu`; the quality drivers
refuse a busy GPU and record an idle co-resident process in the manifest. A tier writes its
bundle to a fresh directory under `results/runs/`, which is ignored and can never satisfy a
claim. Reproducing a retained bundle in place is explicit: the driver refuses to overwrite an existing bundle, so move the retained one aside first, and it labels the result `validated-clean-evidence` only from a clean checkout (the check covers `src/`, `scripts/`, `configs/`, `integrations/`, `kernels/` and the Cargo files, not `results/`):

```bash
mv results/generated/quality-unified ../quality-unified.retained
python3 scripts/run_quality_unified_5090.py --seed 42 --output results/generated/quality-unified
```

Three Python environments are used, besides RULER's own for sample generation (`ULTRAVEC_RULER_PYTHON`). The replay, RULER and codec-diagnostic drivers run under
PyTorch 2.9.1+cu128, transformers 4.57.3, datasets 4.8.5 and numpy 2.5.1 (`requirements.txt`;
install torch from the cu128 index, `pip install torch==2.9.1 --index-url
https://download.pytorch.org/whl/cu128`, since the tiers' preflight requires the `2.9.1+cu128`
build). The native vLLM runs, the kernel probes and the window-table A/B run in a vLLM 0.20.0
environment built from source against PyTorch 2.11.0+cu128 and CUDA 12.8 (`integrations/vllm/PATCH-CONTRACT.md`), named by `ULTRAVEC_VLLM_VENV`; the `kernel-sanitizers` probes and the `kernel-ab-sized` rerun ran in a third, with PyTorch 2.11.0+cu130. `configs/environment-5090.toml` holds the compiler-tool hashes that kernel builds check (`kernels/build.py`) and a reference set of GPU, driver and package versions; every manifest records the driver and environment it actually ran under.

### Models and data

The drivers read models and the corpus from the local Hugging Face caches and never download
(`HF_HUB_OFFLINE`). Populate them once at the revisions in `configs/models.toml` and
`scripts/quality_protocol.py`: `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-v0.1` (whose
licence terms must be accepted on the Hub first), `NousResearch/Meta-Llama-3-8B` (an ungated
mirror of the Llama-3-8B base checkpoint) and `Salesforce/wikitext`, `wikitext-2-raw-v1`,
split `test`:

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --revision <configs/models.toml>
huggingface-cli download mistralai/Mistral-7B-v0.1 --revision <configs/models.toml>
huggingface-cli download NousResearch/Meta-Llama-3-8B --revision <configs/models.toml>
python3 -c "import datasets; datasets.load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='test',revision='b08601e04326c79dfdd32d625aee71d232d685c3')"
```

### Quality tiers and the baseline ports

`quality-unified` also needs the two upstream trees its baseline ports are checked against
before every run, neither of which is installed or copied: KIVI at the revision in
`baselines/manifest.toml` and the vLLM 0.20.0 sdist (sha256 there too).

```bash
git clone https://github.com/jy-yuan/KIVI ../KIVI && git -C ../KIVI checkout 876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6
curl -L -o ../vllm-0.20.0.tar.gz https://files.pythonhosted.org/packages/e7/80/9798ce5e16af5754183ef33a63dc27017e2b51c87f51cc741832ce47a2d5/vllm-0.20.0.tar.gz
sha256sum ../vllm-0.20.0.tar.gz && tar -xzf ../vllm-0.20.0.tar.gz -C ..
export ULTRAVEC_KIVI_SOURCE=$(cd ../KIVI && pwd) ULTRAVEC_VLLM_SOURCE=$(cd ../vllm-0.20.0 && pwd)
python3 scripts/reproduce.py quality-unified --allow-gpu
```

Keep both trees outside this checkout: `scripts/validate_release.py` also scans untracked files, and the vLLM sdist contains example paths and addresses its patterns reject.

`quality-hybrid` additionally needs `ULTRAVEC_CALIB_TEXT`, the AG-News calibration rows, which
`mkdir -p data && python3 scripts/fetch_calibration_text.py data/ag-news-rows.jsonl` writes from the pinned dataset
revision; the driver refuses a file whose sha256 differs from the pin in `scripts/dehub_key.py`. The supplementary quality bundles run the same way: `python3 scripts/reproduce.py quality-turboquant-3bit --allow-gpu` (vLLM's two three-bit TurboQuant presets, with the port checked against the vLLM 0.20.0 sdist as above), `quality-seeds-m10`, `quality-g16-rotated`, `codec-diag-llama` and `codec-diag-g16-rotated`; `quality-turboquant-3bit`, `quality-seeds-m10` and `quality-g16-rotated` must reproduce the rows they share with `quality-unified` (for `quality-g16-rotated` the run checks bf16 and T4, and its retained G16 rows are equal as well; on a machine other than the measurement host, first regenerate `quality-unified` in place as above, because `quality-turboquant-3bit`, `quality-g16-rotated` and `quality-hybrid` compare bit for bit against the bundle in `results/generated/quality-unified`, while `quality-seeds` and `quality-seeds-m10` allow 1e-4 off the measurement machine and record the deltas; `quality-seeds-m10` records its seed-42 trellis-row check under the `scalar_row*` keys), `codec-diag-llama` runs `codec-diag`'s protocol on Llama-3-8B, and `codec-diag-g16-rotated` runs it on all three models with the rotated group-16 row added.

### Kernel parity

```bash
export ULTRAVEC_CLANG=/path/to/llvm-20/bin/clang++ ULTRAVEC_LLC=/path/to/llvm-20/bin/llc
export ULTRAVEC_PTXAS=/path/to/cuda-12.8/bin/ptxas ULTRAVEC_CUDA_PATH=/path/to/cuda-12.8 ULTRAVEC_VLLM_VENV=/path/to/vllm-env
python3 scripts/reproduce.py kernel-unified --allow-gpu
export ULTRAVEC_COMPUTE_SANITIZER=/path/to/cuda/bin/compute-sanitizer
python3 scripts/reproduce.py kernel-sanitizers --allow-gpu   # the same profiles under the four sanitizers
```

`ULTRAVEC_CUDA_PATH` is the toolkit whose headers clang compiles against (default `/usr/local/cuda-12.8`). The tool hashes are in `configs/environment-5090.toml`. `scripts/run_kernel_unified_5090.py`
builds with `--allow-tool-drift` and lists every tool whose hash differs under the manifest's
`tool_drift`; for the retained bundle that is `llc` on every profile (the measurement host's),
while clang and ptxas are the pinned ones. This tier reruns the rank-zero parity. The retained `kernel-sanitizers` bundle rebuilds the same kernel source and layout configs (`source_sha256`, `config_sha256`) with the measurement host's clang, llc and ptxas (all under `tool_drift`) on driver 615.71.10; its embedded tables have the same `tables_sha256` as `kernel-unified`'s, and byte parity, exact decode and the paged-slot check hold in all eight of its runs. The retained
`kernel-unified` bundle also records parity on four protected profiles and the window-table
attention A/B; the A/B's state-indexed kernel source is kept verbatim in
`kernels/ablation/state_table/`, and the manifest records the source and build hashes of every
profile. The A/B result files also carry the harness's pre-set `crossover_gate` (a speedup over the bf16 kernel of at least 1.0 at 16K and 1.1 at 32K); the all-trellis kernel does not meet it, and it is not a validation criterion of either bundle. The A/B harness itself is not part of this repository, nor is the driver of the retained `kernel-ab-sized` rerun, which repeats the A/B with one process per context so that the bf16 reference is sized to it; nor are the layout configs and build profiles of the four protected profiles the manifest names (`configs/layout-serving-r{16,32}-d128-h{4,8}-k3-v2-m4.json`, each `config_sha256` recorded); their parity is reported from the retained bundle.

### Long-context evaluation

`results/PREREG-longctx.md` fixes the tasks, lengths, arms, cache protocol, metrics and
decision rules. Samples are generated once by RULER's own scripts, at the commit in that file
and in RULER's own Python environment, with the one patch in
`integrations/ruler/qa-retry-floor.patch` applied. The generated samples are not
redistributed, because their haystack is third-party text (model answers in the bundle may
quote short passages of it); the `samples-manifest.json` that `scripts/ruler_samples.py`
writes beside the samples and the bundle's manifest record every data and sample hash, so a
regeneration can be compared file by file with the evaluated samples. RULER's
`scripts/data/synthetic/json` must hold the four data files the bundle's
`samples.data_sources` names (`PaulGrahamEssays.json`, `squad.json`, `hotpotqa.json`,
`english_words.json`); `ruler_samples.py` records their hashes.

```bash
export ULTRAVEC_RULER_SOURCE=/path/to/RULER ULTRAVEC_RULER_PYTHON=/path/to/ruler-env/bin/python
export NLTK_DATA=/path/to/nltk_data
export HF_HOME=/path/to/hf-home   # the cache root whose hub/ holds the pinned snapshots
python3 scripts/ruler_samples.py --out "$(cd .. && pwd)/ruler-samples" --seed 42 --num-samples 30
export ULTRAVEC_RULER_SAMPLES=$(cd ../ruler-samples && pwd) ULTRAVEC_CPUS=0,1,2,3
python3 scripts/run_longctx_5090.py --output results/runs/longctx-ruler \
    --num 30 --num-8k 30 --num-long 30 --num-32k 30
```

The `longctx-ruler` tier builds the release binary and runs the preflight checks; the command
above runs the evaluation.

### Native vLLM serving of S8

Build vLLM 0.20.0 from source with the source seam applied, as described in
`integrations/vllm/PATCH-CONTRACT.md`, and install the plugin into that environment in editable mode from this checkout (`"$ULTRAVEC_VLLM_VENV/bin/pip" install -e integrations/vllm`), since the plugin loads the PTX profiles the driver builds under this checkout's `kernels/build/`. The bundle records these commands; its `manifest.json` and `summary.json` are not the driver's own output but summarize the campaign directories the commands write (hashed under `source_run_sha256`) and the separate probe runs, so the native bundles are not reproduced in place:

```bash
export ULTRAVEC_VLLM_VENV=/path/to/vllm-env ULTRAVEC_VLLM_SOURCE=/path/to/vllm-0.20.0-built
python3 scripts/run_production_validation_5090.py --phase quality --ultravec-layout h128s8
python3 scripts/run_production_validation_5090.py --phase sanitizers --ultravec-layout h128s8
python3 scripts/run_production_validation_5090.py --campaign configs/campaign-native-matrix-5090.json \
    --phase matrix --ultravec-layout h128s8
```

`ULTRAVEC_VLLM_SOURCE` is the patched tree built in place, inside a Git work tree: the driver puts it on `PYTHONPATH`, requires `vllm/_C.abi3.so` in it, and records its `git rev-parse HEAD` and the hash of `git diff --binary HEAD`. The driver uses CUDA 12.8 at `/usr/local/cuda-12.8`
(`CUDA_HOME`, the `ptxas` of its kernel builds, `compute-sanitizer`) and reads the cuDNN,
cuSPARSELt, NCCL and NVSHMEM libraries from `ULTRAVEC_NVIDIA_PACKAGES` (default
`/usr/local/lib/python3.12/dist-packages/nvidia`); the kernel builds also need the clang and
llc of the kernel-parity step.

## How correctness is checked

- **Trellis kernels against the Rust serializer.** The kernel probes compare every byte the
  CUDA writer emits with the output of `ultravec-kv encode-bf16-r0` (10,000 seeded random rows
  per rank-zero profile). Output buffers are fenced with sentinels, the paged write runs
  through a permuted block table and must leave unmapped slots untouched, and a run aborts on any mismatch. The `kernel-sanitizers` tier reruns the same probe on 256 rows at both rank-zero profiles under memcheck, racecheck, synccheck and initcheck; every run reports no error or hazard, with zero byte mismatches, exact decode, intact sentinels and attention within one bf16 ulp.
- **No hand-copied tables.** The codebook and rotation signs the kernels embed are generated
  from the pinned crate by `ultravec-kv trellis-tables` at build time, and a CPU unit test
  checks that the kernels' decode recipe (window-table gather, then inverse rotation)
  reproduces the crate's decoder bit for bit.
- **One arithmetic order.** Wire format 1 fixes `deterministic_v1`: norms summed left to right
  in f64 with one f32 rounding, IEEE square roots, no FMA contraction (`-ffp-contract=off`),
  and Viterbi ties to the lowest predecessor. The kernels reproduce this order explicitly, and
  a layout with an unknown format version or arithmetic order is rejected at load.
- **Int-record kernels.** The K8V4, H128, S8 and I5 kernels are compared byte for byte with
  the reference page serializer in `kernels/k8v4_reference.py` over random rows (one of them
  all-zero), a serializer that `scripts/test_int_page_reference.py` checks against the Rust
  serializers (`ultravec-kv encode-int-pages`) byte for byte on every page, over random rows plus
  zero, one-hot, tied, large-magnitude and alternating-sign rows, and their attention with the
  decoded-record oracle. For S8 the retained bundle records zero byte mismatches, exact
  materialization and attention within 7.63 × 10⁻⁶ of the oracle; the S8 kernels pass all
  seventeen memcheck, racecheck, synccheck and initcheck cases, and repeated CUDA-graph
  replays are bit-identical.
- **Exact controls before any number is kept.** A quality run aborts unless the bf16 replay
  reproduces the teacher-forced pass exactly (top-1 agreement 1.0, zero drift), every model
  scores its full token count at its pinned revision, and KIVI's tiered-attention control
  stays within its stated bound.
- **Baselines checked against upstream code.** Before every replay run that includes them (the RULER evaluation reuses the same ports without repeating the check), the KIVI port's codes and scales
  (and, for keys, minima) must equal the pinned KIVI quantizer's, and the TurboQuant port's cache bytes
  must equal vLLM 0.20's store kernel's outside value codes, with reconstructions of identical
  bytes exact for values and within one fp16 ulp for keys. Value codes may differ by one step
  at rounding midpoints, where vLLM's approximate GPU division can pick the neighbouring code;
  on 65,536 random rows per preset the retained comparisons (`turboquant-port.json` in `quality-unified` for k8v4 and 4bit-nc, and in `quality-turboquant-3bit` for all four presets) find at most 3,407 such codes of 8,388,608 (0.04%; 1,568 for 3bit-nc), each one step from vLLM's, no byte mismatch outside value codes and exact value dequantization; the two files agree on k8v4 and 4bit-nc.
- **Bundles that share rows agree.** Every replay row another bundle shares with `quality-unified` equals it bit for bit on all three models, per-window values included: the `quality-seeds` scalar rows and seed-42 trellis rows, the `quality-seeds-m10` seed-42 rows, the `quality-turboquant-3bit` bf16 and T4 rows, the `quality-g16-rotated` bf16, T4 and G16 rows and the five rows `quality-hybrid` shares. The bf16 control is exact in all 42 retained replay runs.
- **Parameters fixed in advance.** The replay protocol was frozen before the trellis value row
  was measured on it, M=6 was fixed on Qwen and Mistral before Llama-3-8B was measured, and
  seed 42 before the seed sweep (manuscript Sec. 1, 5 and 6.1).
- **Pre-registration.** `PREREG-longctx.md` was written before any RULER evaluation sample was
  generated or scored; its sizing addendum, written from the pilot's timings alone, changed
  only the sizing rule, and a separate dated note, also written before any evaluation sample was
  scored, records one QA-generator patch, which leaves every sample that fits without it
  byte-identical (`results/longctx-samples-regeneration.json`: 90 of 90). The RULER bundle records the sha256 of the pre-registration and of the patch, and both equal the shipped files; the released pre-registration replaces machine paths and two host-scheduling remarks with neutral wording, and the recorded hash is that of the released copy. The pilot ran under the pre-registration's first version, before the sizing addendum, and records that version's hash; the first version is not shipped. The driver refuses to score pilot samples as evaluation data, and the pilot's bf16
  arm equals Hugging Face `generate` on the same prefilled cache on 104 of 104 samples.
- **Provenance.** Each manifest records the command, source and computation hashes, model
  revisions (which pin the tokenizers) and dataset revisions, seed, hardware, environment, validation status and a sha256
  for every result file (the two native-vLLM bundles instead list `summary.json` and record
  the sha256 of each source run, `source_run_sha256`). `kernels/build.py` records the hash of
  each compiler and of the IR, PTX and cubin it produced. Long campaigns checkpoint each point atomically and reuse a checkpoint only if its campaign, source and environment identity match. The drivers also write `logs/` and a concatenated `stdout.txt` beside the result files; the released bundles do not include them, and each manifest's `result_files` lists only the files shipped.

## Result bundles

| Bundle under `results/generated/` | What it holds | Manuscript |
|---|---|---|
| `quality-unified` | the value-codec quality table under the offline replay protocol on three models | Sec. 6.1–6.3 |
| `quality-seeds` | the head-to-head cells under five rotation seeds | Sec. 6.1, 8 |
| `quality-seeds-m10` | the M=10 rows under five seeds; seed-42 rows equal `quality-unified`'s | Sec. 6.1, 6.3, 8, 9 |
| `quality-hybrid` | the supplementary hybrid key-row test against KIVI | Sec. 6.4 |
| `longctx-ruler` | the RULER evaluation: per-sample scores and answers, averages, intervals, verdicts | Sec. 6.5 |
| `longctx-ruler-pilot` | its timing pilot and correctness check; no accuracy computed | Sec. 5.4 |
| `native-s8` | S8 native-vLLM quality, sanitizers and serving matrix | Sec. 6.6 |
| `native-i5-candidate` | the compact I5 candidate | Sec. 6.6 |
| `kernel-unified` | byte parity of the trellis kernels and the window-table attention A/B | Sec. 6.7 |
| `kernel-sanitizers` | the rank-zero trellis kernels under memcheck, racecheck, synccheck and initcheck | Sec. 5.5, 6.7 |
| `codec-diag` | direction-error ladders and Gaussianity statistics | Sec. 3.3, 6.2 |
| `codec-diag-llama` | the same on Llama-3-8B | Sec. 6.2 |
| `quality-turboquant-3bit` | vLLM's three-bit TurboQuant presets under the replay; bf16 and T4 rows equal `quality-unified`'s | Sec. 6.3 |
| `quality-g16-rotated` | the rotated group-16 control; bf16, T4 and G16 rows equal `quality-unified`'s | Sec. 6.1 |
| `codec-diag-g16-rotated` | the ladders with the rotated group-16 row; every other direction error equals `codec-diag`'s and `codec-diag-llama`'s | Sec. 6.2 |
| `kernel-ab-sized` | the window-table A/B rerun with one process per context and a context-sized bf16 reference | Sec. 6.7 |

The design-path records of the manuscript's Sec. 3.4 and design-history table (Sec. 6.8) are
not part of this release.

Commit identifiers in manifests and in the pre-registration refer to the source repository in
which the bundles were produced; the computation hash identifies the source tree each bundle was
computed from, so it differs from the hash of the released files. Where a manifest records the hash of a file this release
ships, the file matches it: `kernels/src/ultravec_r0_d128.cu` and the two rank-zero layout configs (`kernel-unified`, `kernel-sanitizers`; the source and the M=6 config also `kernel-ab-sized`), the state-table source (`kernel-unified`, `kernel-ab-sized`), `PREREG-longctx.md` (`longctx-ruler`) and the RULER patch (`longctx-ruler`). Paper tables and figures read only validated bundles.

## Source map

Records and serializers
- `src/layout.rs`: the public record and resident-memory model.
- `src/k8v4h128.rs`, `src/k8v4h128s8.rs`, `src/k8v4h128s8i5.rs`: the H128 key row with the
  V4H, S8 and I5 value rows; `src/k8v4.rs`, `src/k8v4g16.rs`: the un-rotated K8V4 page and its
  group-16 variant, both with an un-rotated int8 key row; `src/k8v4h128k.rs`, `src/k8v4sh128k.rs`:
  key-only H128 and signed-H128 rotations of the K8V4 page (formats v6 and v7), which no retained
  result uses.
- `src/trellis.rs`: the trellis value and key record over the pinned `ultravec` crate;
  `src/protected.rs`: the key and value record codecs the trellis records are encoded with.

Quality and long-context protocols
- `scripts/kv_quality_unified.py`: the offline cache-replay protocol over independent key and
  value codecs (`bf16`, `fp8`, `fp8s`, `r0m{M}`, `<K>+<V>` with `k8`/`k8h` (or the hybrid key rows `kivik{b}`/`dhk{b}r{r}`) and `v4`/`v4h`/`v4g16`/`v4hg16`/`v4hs8`/`tv{b}m{M}[r{n}]`) and the published baselines (`kivi2`, `kivi4`
  with their `tiered-bf16` control; `tqk8v4`, `tq4nc`, `tqk3v4nc`, `tq3nc` and their `b2` forms with vLLM's bf16
  boundary layers).
- `scripts/quality_protocol.py`: the protocol's models, revisions and windows, read from
  `configs/models.toml` by every quality driver.
- `scripts/kivi_port.py`, `scripts/turboquant_port.py`: the two baseline ports, checked by
  `scripts/test_kivi_port.py` and `scripts/check_turboquant_port.py`.
- `scripts/run_quality_unified_5090.py`, `scripts/run_quality_seeds_5090.py`,
  `scripts/run_kernel_unified_5090.py`, `scripts/run_kernel_sanitizers_5090.py`, `scripts/run_codec_diag_5090.py`: the producers of the
  corresponding bundles.
- `scripts/ruler_samples.py`, `scripts/kv_longctx_eval.py`, `scripts/run_longctx_5090.py`,
  `scripts/longctx_sizing.py`: the RULER samples, the long-context cache protocol, its driver
  and the pilot's cost projection.
- `scripts/kv_codec_diag.py`: direction-error ladders and Gaussianity statistics on real
  post-RoPE rows.

Kernels and serving
- `kernels/`: the cache-write and compressed-attention kernels (`kernels/ABI.md`), their build
  (`kernels/build.py`) and byte-parity probes.
- `integrations/vllm/`: the vLLM 0.20.0 plugin (installed through vLLM's `general_plugins`
  entry point), the versioned source seam with its `--check` mode, the compatibility checker and the patch contract. Each wire format has its own cache-dtype name, and the backend rejects configurations it does not implement.
- `kernels/report_resources.py`, `integrations/vllm/probe_runtime.py`: standalone diagnostics, the pinned-ptxas register, spill, barrier and shared-memory report and a check of the plugin runtime's Qwen GQA7 batching without starting a vLLM engine; no retained bundle uses them.
- `scripts/run_production_validation_5090.py`: the checkpointed native-vLLM quality, sanitizer
  and serving-matrix campaign that produced the S8 bundle's quality, sanitizer and
  serving-matrix results.

## Third-party code, data and licences

The project is MIT-licensed (`LICENSE`). `scripts/turboquant_port.py` contains portions
derived from vLLM 0.20.0 and is distributed under the Apache License 2.0;
`scripts/kivi_port.py` re-expresses KIVI's quantizer under KIVI's MIT notice;
`integrations/ruler/qa-retry-floor.patch` modifies NVIDIA RULER (Apache License 2.0). The
licence texts are in `LICENSES/`, and `NOTICE`, `baselines/LICENSES.md` and
`datasets/LICENSES.md` state what was ported or fetched. This repository does not include
model weights, datasets or vLLM; their revisions are pinned in `configs/`,
`baselines/manifest.toml`, `datasets/manifest.toml` and each bundle's manifest.

## Citation

`CITATION.cff` describes this artifact. The trellis codec is the `ultravec` crate, described
in a companion manuscript on approximate nearest-neighbour search.
