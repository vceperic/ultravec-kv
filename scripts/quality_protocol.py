"""The offline cache-replay protocol's models, read from `configs/models.toml`.

The quality drivers (`kv_quality_unified.py`, `run_quality_unified_5090.py`,
`run_quality_seeds_5090.py`, `kv_codec_diag.py`, `run_codec_diag_5090.py`) take their
model list and pinned revisions from here, and the replay drivers
(`run_quality_unified_5090.py`, `run_quality_seeds_5090.py`) also take the window
protocol, so adding a model to the protocol is one
`quality_protocol = { tokens = ..., windows = ... }` entry in the registry.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/models.toml"
DATASET = "Salesforce/wikitext:wikitext-2-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


@dataclass(frozen=True)
class ProtocolModel:
    id: str
    revision: str
    tokens: int
    windows: int

    @property
    def tag(self) -> str:
        """The file stem a bundle stores this model's report under."""
        return self.id.split("/")[-1]

    @property
    def scored_tokens(self) -> int:
        return self.windows * (self.tokens - 1)


def quality_models(registry: Path = REGISTRY) -> dict[str, ProtocolModel]:
    """Protocol models in registry order (the manuscript's table order)."""
    with registry.open("rb") as handle:
        records = tomllib.load(handle).get("model", [])
    models: dict[str, ProtocolModel] = {}
    for record in records:
        protocol = record.get("quality_protocol")
        if protocol is None:
            continue
        revision = record["revision"]
        if "PIN_" in revision or record.get("tokenizer_revision") != revision:
            raise ValueError(f"{record['id']}: a protocol model needs one pinned checkpoint and tokenizer revision")
        tokens, windows = int(protocol["tokens"]), int(protocol["windows"])
        if tokens < 2 or windows < 1:
            raise ValueError(f"{record['id']}: invalid quality protocol {protocol}")
        models[record["id"]] = ProtocolModel(record["id"], revision, tokens, windows)
    if not models:
        raise ValueError(f"{registry} declares no quality-protocol model")
    return models


def select(spec: str | None, models: dict[str, ProtocolModel] | None = None) -> list[ProtocolModel]:
    """A comma-separated `--models` value, or every protocol model when it is empty."""
    models = quality_models() if models is None else models
    if not spec:
        return list(models.values())
    chosen = []
    for name in (s.strip() for s in spec.split(",")):
        if not name:
            continue
        if name not in models:
            raise SystemExit(f"{name} is not a quality-protocol model in configs/models.toml")
        chosen.append(models[name])
    return chosen
