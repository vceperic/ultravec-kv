# Third-party baseline licenses

The artifact's MIT license does not relicense baselines. Two baselines are present as
torch ports of their arithmetic, used only by the offline replay and RULER long-context protocols; neither
upstream tree is distributed, and each port is checked against the pinned upstream code
it reproduces (`baselines/manifest.toml` records the revision and hash):

| port | upstream | license | what was ported |
|---|---|---|---|
| `scripts/turboquant_port.py` | vLLM 0.20.0 (`vllm-0.20.0.tar.gz`, sha256 `a6d50152936ee292455af3ffbe359f7a284ac43bf3b68caccf29f368e196cc72`), https://github.com/vllm-project/vllm | Apache-2.0, Copyright contributors to the vLLM project | the Lloyd-Max centroid solver (`turboquant/centroids.py`) and Hadamard construction (`turboquant_attn.py`) verbatim in function; the store and dequant arithmetic of `triton_turboquant_store.py` / `triton_turboquant_decode.py` re-expressed in torch |
| `scripts/kivi_port.py` | KIVI at `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`, https://github.com/jy-yuan/KIVI | MIT, Copyright (c) 2024 jiayi yuan | the group quantizer of `quant/new_pack.py` and the cache-window rule of `models/llama_kivi.py`, re-expressed in torch |

`scripts/turboquant_port.py` is distributed under the Apache License 2.0 as a whole; its
header records the derivation and the modification. `scripts/kivi_port.py` stays under
the MIT License and carries KIVI's copyright notice. The license texts are in
`LICENSES/Apache-2.0.txt` (as shipped in the vLLM 0.20.0 sdist) and `LICENSES/KIVI-MIT.txt`
(KIVI's `LICENSE` at the pinned revision).
`scripts/check_turboquant_port.py` loads vLLM's kernel files from a local sdist at run
time and does not copy them.

`integrations/ruler/qa-retry-floor.patch` modifies `scripts/data/synthetic/qa.py` of NVIDIA
RULER (https://github.com/NVIDIA/RULER, commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`,
Apache-2.0). It contains a few lines of upstream context and is distributed under the
Apache License 2.0 (`LICENSES/Apache-2.0.txt`).
