#!/usr/bin/env python3
"""Write the AG-News calibration rows the hybrid key-row test (`quality-hybrid`) reads.

Rows 0-999 of the `fancyzhx/ag_news` train split at the revision `scripts/dehub_key.py`
pins, one JSON object per line (`label`, `row_idx`, `text`, sorted keys). The file is
checked against the pinned sha256 before it is written; point `ULTRAVEC_CALIB_TEXT` at it.

usage: python3 scripts/fetch_calibration_text.py OUTPUT.jsonl   (needs `datasets` and network)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dehub_key import CALIBRATION_SHA256  # noqa: E402

REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
ROWS = 1000


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rows = load_dataset("fancyzhx/ag_news", split="train", revision=REVISION)
    text = "".join(json.dumps({"label": rows[i]["label"], "row_idx": i, "text": rows[i]["text"]}, sort_keys=True) + "\n"
                   for i in range(ROWS))
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if digest != CALIBRATION_SHA256:
        raise SystemExit(f"sha256 {digest} is not the pinned {CALIBRATION_SHA256}")
    Path(sys.argv[1]).write_bytes(data)
    print(f"wrote {sys.argv[1]} ({len(data)} bytes, sha256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
