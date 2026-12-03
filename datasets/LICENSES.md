# Dataset licenses

Datasets are fetch-only and are never redistributed by this artifact. Users must accept
each upstream dataset's terms; downloads and tokenized derivatives remain ignored local data.

- WikiText-2 (`Salesforce/wikitext`) is pinned in `scripts/quality_protocol.py`.
- The RULER evaluation's source data (the Paul Graham essays fetched by RULER's script,
  SQuAD 2.0 dev, HotpotQA dev distractor and RULER's word list) are identified by the pinned
  RULER commit and the sha256 of each data file in the `longctx-ruler` manifest
  (`samples.data_sha256`, sources in `samples.data_sources`); the HotpotQA file was built from
  Hugging Face `hotpotqa/hotpot_qa` (distractor, validation), whose hub revision was not recorded.
- The AG-News calibration rows of the hybrid test are pinned in `scripts/dehub_key.py`.

LongBench, the conditional secondary benchmark of `results/PREREG-longctx.md`, was not run; no dataset beyond those above is used.
