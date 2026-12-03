# Pre-registration: long-context task evaluation (RULER) of the KV-cache rows

Written 2026-11-08, before any evaluation sample was generated or scored. The commit
that adds this file precedes every commit that adds a result of this evaluation; the
only later change allowed is the sizing addendum of Sec. 8, which fixes N by the rule
stated there from pilot *timings* alone, before the evaluation samples are scored.
Every outcome is reported, whatever it is.

## 1. Question

Does quantizing the KV cache with each row of the paper change what a model retrieves
and answers from a long context, relative to the bf16 cache of the same model? The
comparison is codec against bf16 on one model, paired sample by sample, not an absolute
benchmark score.

## 2. Benchmark

- **RULER** (github.com/NVIDIA/RULER) at commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`,
  its 13 standard tasks with the stock `scripts/synthetic.yaml` arguments: `niah_single_1`,
  `niah_single_2`, `niah_single_3`, `niah_multikey_1`, `niah_multikey_2`, `niah_multikey_3`,
  `niah_multivalue`, `niah_multiquery`, `vt`, `cwe`, `fwe`, `qa_1` (SQuAD), `qa_2` (HotpotQA).
- Samples are produced by RULER's own `scripts/data/prepare.py` with `--tokenizer_type hf`
  (each model's own pinned tokenizer), `--model_template_type base` (completion style; RULER
  appends each task's answer prefix), `--random_seed 42`, generated once per model and
  length and shared by every arm (paired).
- Data sources, hashed (sha256) in the bundle:
  - Paul Graham essays: RULER's `download_paulgraham_essay.py` over the URL list at the
    pinned commit (fetched once; the resulting `PaulGrahamEssays.json` is hashed);
  - SQuAD 2.0 dev (`dev-v2.0.json`, RULER's source URL);
  - HotpotQA dev distractor: RULER's source URLs are not reachable from the evaluation host,
    so the same split is taken from the Hugging Face datasets server
    (`hotpotqa/hotpot_qa`, config `distractor`, split `validation`, at its hub revision,
    recorded) and written in the original file's layout (list of objects with `question`,
    `answer`, `context` as `[title, sentences]` pairs, in the dataset's row order);
  - `english_words.json` from the RULER tree; wonderwords and nltk (punkt) versions recorded.
  Data generation runs in its own environment, whose package
  versions the bundle records.
- **Lengths** (RULER's `max_seq_length`, input plus generated tokens), within each model's
  native context and with no RoPE scaling: 4,096 and 8,192 for Qwen2.5-7B-Instruct,
  Mistral-7B-v0.1 (sliding-window attention of 4,096, as the model is defined) and
  Llama-3-8B (native context 8,192); 16,384 and 32,768 additionally for Qwen2.5-7B-Instruct
  (native context 32,768).
- **LongBench** (secondary) is run only if budget remains after the primary evaluation; it
  is not expected to be.

## 3. Arms

Identical row codecs and arm rules to the offline replay (`scripts/kv_quality_unified.py`,
quality-unified bundle): `bf16`; `fp8` (E4M3, unit scale, vLLM's `fp8_e4m3`); `kivi2`,
`kivi4` (KIVI at G=32, R=128 with its bf16 key block and value window); `tqk8v4b2`,
`tq4ncb2` (vLLM 0.20 TurboQuant k8v4 and 4bit-nc at vLLM's default, first and last two
layers in bf16); `k8h+tv4m6` (T4: H128 int8 keys, four-bit M=6 trellis values; the paper's
main row); `k8h+v4hs8` (S8: the rescued int4 row). The compact I5 candidate is not a row
of the main quality table and is not run. Resident bytes per token are the paper's: T4 200,
S8 212, KIVI-2/-4 their quantized rows plus the bf16 windows at the context's end,
TurboQuant its rows plus vLLM's bf16 boundary layers, FP8 256, bf16 512.

## 4. Cache protocol

1. The context part of the prompt (everything before the task's question: instructions,
   haystack/documents) is prefilled once in bf16 with full-precision attention; that cache
   is shared by every arm. The split is at the start of the task template's post-context
   text (the question), located in the formatted prompt; the prompt is tokenized once and
   split at the corresponding token, so the token sequence is the one plain generation sees.
2. Per arm, the stored context cache is quantized with the arm's row codec and rules (KIVI's
   windows; TurboQuant's bf16 boundary layers).
3. The query suffix (question plus the task's answer prefix) is processed in one forward call
   against the quantized cache, then greedy decoding runs up to the task's
   `tokens_to_generate` (RULER's constants), stopping at the model's EOS token.
4. Tokens of the current forward call (the suffix chunk, or one decoded token) attend to
   their own keys and values unquantized within that call, as a serving engine's chunked
   prefill does for its current chunk; their keys and values are written to the cache under
   the arm's rule when the call ends. Every suffix and answer token therefore reads the
   whole context, and every earlier suffix and answer token, quantized. For the KIVI arms,
   KIVI's own windows decide, at every position, which earlier rows are read in bf16.
5. Attention follows each model's definition, including Mistral's 4,096-token sliding window.
6. Correctness gate before scoring: on the pilot samples, the bf16 arm's generated tokens
   must equal Hugging Face `generate` (greedy, same prefilled context cache) token for
   token. Agreement with `generate` on the unsplit prompt is reported, not gated (the
   split changes the attention kernel of the suffix tokens).

## 5. Metrics

- RULER's metrics and post-processing (`scripts/eval`): `string_match_all` for the NIAH
  tasks, `vt`, `cwe`, `fwe`; `string_match_part` for `qa_1`, `qa_2`; predictions stripped and
  non-printable characters replaced, as `evaluate.py` does. Per-sample scores in [0, 100].
- Per task: mean score. Per (model, length, arm): the unweighted mean over the 13 tasks
  (RULER's average).

## 6. Statistics and decision rules

- Paired, task-stratified bootstrap: resample samples with replacement within each task
  (the same indices for every arm), recompute the 13-task average; 10,000 resamples, seed 0.
  95% CI = 2.5th and 97.5th percentiles.
- Differences reported with CIs for every arm minus bf16, and for T4 and S8 minus KIVI-2 and
  minus KIVI-4, per model and length, beside their resident bytes.
- **Non-inferiority to bf16** (each arm, each model and length), margin **delta = -2.0
  points** on the 13-task average:
  - non-inferior if the CI lower bound of (arm - bf16) is above -2.0;
  - inferior if the CI upper bound is below -2.0;
  - inconclusive otherwise.
  Margin justification, fixed before any result: (i) changes of one to two RULER/LongBench
  points are what KV-quantization work reports as near-lossless; (ii) with the N the budget
  allows (Sec. 8), a codec that disagrees with bf16 on a few percent of samples has a CI
  half-width of roughly 1.5 to 2.5 points on the average, so -2.0 is the tightest margin
  the design can resolve; (iii) 2 points is one failed sample in fifty.
- **No superiority or difference claim** (arm vs bf16, T4/S8 vs KIVI) unless the 95% CI of
  the difference excludes 0. Per-task differences are descriptive only. No multiplicity
  correction; the paper states this.

## 7. What is reported

Per model and length: each arm's average with its CI vs bf16 and the non-inferiority
verdict; T4 and S8 vs KIVI-2/-4 with CIs and bytes; per-task means in the bundle. A
negative or inconclusive outcome is reported as such in the paper's text and table.

## 8. Sizing rule (pilot timings only)

- A pilot on samples generated with `--random_seed 777` (QA from question index 5,000 on),
  disjoint from the evaluation samples, measures wall time per sample per (model, length)
  with all eight arms and runs the correctness gate of Sec. 4.6. Its accuracies are not
  computed.
- N (samples per task per length) is the largest value in {100, 75, 50, 40, 30, 25, 20}
  such that the projected total wall time holding the GPU is at most 24 hours, with the
  16K and 32K Qwen lengths at N/2 (rounded up) if the full N does not fit. The chosen N is
  recorded in an addendum commit to this file before the evaluation samples are scored.
- The job is pinned to 4 CPU cores (shared host).

## Addendum (sizing)

Written 2026-11-08 ~10:40 UTC from the pilot's timings, before any seed-42 evaluation
sample was generated. Nothing in Secs. 1-7 changes: same tasks, lengths, arms, cache
protocol, metrics, margin (-2.0), bootstrap and decision rules.

**Pilot.** `results/generated/longctx-ruler-pilot` (commit 584fc7a819; run at 5fcf700d24
on cores 24-27): seed-777 samples, one per task in each of the eight cells, all eight
arms, timings only, no accuracy computed. A first pilot run at 2e4b570718 stopped in the
Qwen 32K cell when the S8 arm's f32 intermediates exhausted GPU memory; the two row-wise
arms (FP8, S8) are now quantized a block of whole layers at a time, which yields the same
rows (unit test), and the whole pilot was rerun.

**Correctness gate (Sec. 4.6): passed.** The bf16 arm's tokens equal Hugging Face
`generate` on the same prefilled cache on 104 of 104 pilot samples; on the unsplit
prompt on 70 of 104 (reported, not gated).

**Changes to the Sec. 8 sizing rule, made here before any evaluation sample exists**
(made after the pilot; sizing and scheduling only):

1. Wall-time cap 36 h instead of 24 h (the GPU has no other user), aiming for at least 20
   samples per task in every cell, Qwen 16K and 32K included, rather than halving the
   long cells. Spare budget goes to the 8K cells first (the length all three models share).
   If 20 did not fit at 32K, 32K would run at the largest count that fits (it fits).
2. CPU cores. The trellis arm's context encode on the CPU is the bottleneck above 8K. The
   job keeps cores 24-27 while another job's timing test runs on the host (until about 22:15
   UTC 2026-11-08) and then uses 12 of the 16 allowed CPUs, one per physical core
   (0, 2, 4, 17, 19, 22, 24-28, 30). The driver reads the core list before each cell and
   widens only when that test's processes have exited. Only the trellis CLI's process count
   follows the cores; its rows are byte-identical at any count, and torch's CPU thread
   count stays at 4. Cells run 4K on every model, then 8K, then Qwen 16K and 32K.
3. GPU encode: not used. The artifact's CUDA trellis writer is validated byte-exact
   against the pinned crate only for two-bit value rows (the rank-zero M6 and M4 profiles
   and the protected M4 profiles, `results/generated/kernel-unified`); T4's four-bit M=6
   value row has no validated GPU encode, so the trellis arm stays on the pinned CPU crate
   and no new path is built for this evaluation.

**Projection** (`scripts/longctx_sizing.py`, which models the pilot's encode overlap and
removes its generate check). Per sample per task (13 samples, all arms), minutes on 4 cores /
on 12 cores: Qwen 4K 5.4 / 4.8, Mistral 4K 8.4 / 6.5, Llama 4K 8.9 / 6.1, Qwen 8K 7.1 / 5.5,
Mistral 8K 18.3 / 10.5, Llama 8K 16.6 / 8.4, Qwen 16K 15.1 / 7.7, Qwen 32K 30.1 / 15.1.
These assume the 12 cores encode at 2.0x the pilot's 4-core rate, not the 3x core ratio.
On cores 24-27, 2 and 4 single-threaded CLI processes ran at 1.98x and 2.7-3.6x one
process; other processes are scheduled onto these cores as well, the driver's main process among them. With a
planned start of 11:30 UTC and widening at 22:15, every cell at N in {100, 75, 50, 40,
30, 25, 20} projects to 112.0, 84.1, 56.1, 46.7, 35.1, 29.9 and 26.5 h. N = 30 is the
largest value within 36 h. The remaining 0.9 h does not buy the 8K cells the next value
(40, about 4 h more).

**Fixed: N = 30 samples per task in every cell** (390 samples per cell, 3,120 in all), on
seed-42 samples generated after this commit:

    python3 scripts/run_longctx_5090.py --output results/generated/longctx-ruler --num 30 --num-8k 30 --num-long 30 --num-32k 30

**Sample-generation fix** (2026-11-08 ~12:05 UTC, before any evaluation sample was
scored; no result of this evaluation existed). The first seed-42 generation stopped in
Mistral 4K `qa_2`. When a sample did not fit, RULER's QA generator (`qa.py`, the retry loop
of `generate_samples`) removed 10 documents at a time while more than 10 remained. HotpotQA
sample 7 did not fit at 15 documents under Mistral's tokenizer, so the loop stepped it to 5.
That is below the question's own 10 context paragraphs, which `generate_input_output`
cannot build, and the bare `except` then retried forever. The patch
`integrations/ruler/qa-retry-floor.patch` stops the loop at the question's own documents
and fails loudly if even those do not fit; nothing changes for a sample that already fit.
`ruler_samples.py` refuses an unpatched RULER tree and records both sha256s of `qa.py` in
the samples manifest. All 104 files were regenerated from seed 42 with the patch. The 90
files the stopped run had written (Qwen and Llama at every length, Mistral 4K except
`qa_2`) are byte-identical, and 14 are new (Mistral 4K `qa_2`, where sample 7 now uses its
10 paragraphs and 3,435 tokens, and Mistral 8K). The sha256 of every file from both runs
is in `results/longctx-samples-regeneration.json`.
