# Artifact derivation

This repository was written for the UltraVec-KV manuscript. Its trellis codec is the
author's `ultravec` crate (the vector-search artifact, a pinned git dependency wrapped by
`src/trellis.rs`), and it follows that artifact's evidence discipline: hash-pinned result
bundles, a claim registry and fail-closed drivers.

Model weights, datasets and vLLM are not included. Their revisions are pinned in
`configs/`, `baselines/manifest.toml`, `datasets/manifest.toml` and each bundle's
`manifest.json`; third-party licences are described in `NOTICE`, `LICENSES/`,
`baselines/LICENSES.md` and `datasets/LICENSES.md`.
