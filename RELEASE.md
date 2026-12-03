# Release procedure

1. Start from a clean tree at a tagged commit. Do not add build output, scratch runs,
   model weights, datasets or credentials.
2. Run `python3 scripts/reproduce.py check` and `smoke` in a clean CPU environment (or the
   Docker image), then the applicable GPU tiers on their declared hardware. A tier writes to
   `results/runs/`; reproducing a bundle in place means moving the retained bundle aside and
   running its driver (not the tier) with `--output results/generated/<experiment>` from a clean
   checkout (README, "Reproducing the result bundles"). The two native-vLLM bundles summarize
   their campaign directories, `kernel-ab-sized` has no driver in this release, and the
   `kernel-unified` driver regenerates only the two rank-zero parity entries, so none of these is
   reproduced in place.
3. Enable only claims whose required bundles are `validated-clean-evidence`, and run
   `python3 scripts/validate_claims.py --strict`.
4. Run `python3 scripts/validate_release.py` (absolute machine paths, private addresses
   and credential shapes; add patterns as a comma-separated
   `ULTRAVEC_RELEASE_DENY`). Check oversized files and third-party material by hand.
5. `CITATION.cff` carries the repository URL and the release date (v0.1.0: 2026-12-03);
   update the date, and add a DOI once one is minted, for each later release.
