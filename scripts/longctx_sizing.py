#!/usr/bin/env python3
"""Project the long-context run's wall time from its pilot and pick the sample counts
(results/PREREG-longctx.md, Sec. 8 and its sizing addendum).

Per pilot sample (one per task and cell) the evaluation time is the arms' quantize and
decode seconds plus the next context's prefill; the pilot's generate check is not part of
the evaluation. The trellis arm waits for its CPU context encode. Pilot timeline of sample
i: the other seven arms, the prefill of sample i+1 (its encode queued behind sample i's),
the trellis arm (wait_i, decode D_i), then the pilot-only generate check C_i. The encode of
sample i therefore overlaps D_{i-1} + C_{i-1} + others_i + prefill_{i+1}, its length is
E_i = wait_i + that overlap, and in the evaluation (no check) the wait is
max(0, E_i / speedup - (D_{i-1} + others_i + prefill_{i+1})), where `speedup` is the encode
rate of the cell's core set over the pilot's. A sample that did not wait keeps no wait.
Each cell also pays its measured fixed cost (wall time minus its samples' own seconds:
model load, the cold first context). A cell runs on the wide core set only if it starts
after `widen_at`; cells run in the driver's order (run_longctx_5090.cell_order).

Counts: the largest value in VALUES with every cell at it within the cap; then the 8K cells
at the largest value that still fits; if 20 does not fit everywhere, 20 elsewhere and Qwen
32K at the largest count that fits.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

ORDER = ["Qwen2.5-7B-Instruct/4096", "Mistral-7B-v0.1/4096", "Meta-Llama-3-8B/4096",
         "Qwen2.5-7B-Instruct/8192", "Mistral-7B-v0.1/8192", "Meta-Llama-3-8B/8192",
         "Qwen2.5-7B-Instruct/16384", "Qwen2.5-7B-Instruct/32768"]
TRELLIS = "k8h+tv4m6"
VALUES = (100, 75, 50, 40, 30, 25, 20)
LONGEST = "Qwen2.5-7B-Instruct/32768"


def cell_costs(pilot: Path, speedup: float) -> dict[str, dict[str, float]]:
    cells = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))["validation"]["cells"]
    out = {}
    for name in ORDER:
        recs = [json.loads(line) for line in (pilot / f"{name.replace('/', '-')}.jsonl").read_text().splitlines()]
        base = wide = 0.0
        prev_d = prev_c = 0.0
        for i, r in enumerate(recs):
            arms = r["arms"]
            others = sum(a["quantize_s"] + a["decode_s"] for k, a in arms.items() if k != TRELLIS)
            wait, decode = arms[TRELLIS]["quantize_s"], arms[TRELLIS]["decode_s"]
            nxt = recs[i + 1]["prefill_s"] if i + 1 < len(recs) else 0.0
            check = max(0.0, r["sample_s"] - others - wait - decode - nxt)
            window = prev_d + others + nxt
            encode = wait + window + prev_c
            waited = wait > 0.05
            base += others + decode + nxt + (max(0.0, encode - window) if waited else 0.0)
            wide += others + decode + nxt + (max(0.0, encode / speedup - window) if waited else 0.0)
            prev_d, prev_c = decode, check
        fixed = max(0.0, cells[name]["wall_seconds"] - sum(r["sample_s"] for r in recs))
        out[name] = {"base": base, "wide": wide, "fixed": fixed}
    return out


def simulate(cost: dict, counts: dict[str, int], start: dt.datetime, widen_at: dt.datetime):
    t, rows = start, []
    for name in ORDER:
        wide = t >= widen_at
        seconds = counts[name] * cost[name]["wide" if wide else "base"] + cost[name]["fixed"]
        rows.append({"cell": name, "n": counts[name], "cores": "wide" if wide else "base",
                     "start_utc": t.isoformat(timespec="minutes"), "hours": round(seconds / 3600, 2)})
        t += dt.timedelta(seconds=seconds)
    return (t - start).total_seconds() / 3600, rows


def counts(n: int, n8: int | None = None, n32: int | None = None) -> dict[str, int]:
    c = {name: (n8 or n) if name.endswith("/8192") else n for name in ORDER}
    if n32 is not None:
        c[LONGEST] = n32
    return c


def choose(cost: dict, start: dt.datetime, widen_at: dt.datetime, cap: float) -> dict[str, int]:
    fits = lambda c: simulate(cost, c, start, widen_at)[0] <= cap   # noqa: E731
    uniform = [n for n in VALUES if fits(counts(n))]
    if not uniform:
        n32 = max((k for k in range(1, 21) if fits(counts(20, n32=k))), default=0)
        return counts(20, n32=n32)
    n = uniform[0]
    return counts(n, n8=max(k for k in VALUES if k >= n and fits(counts(n, n8=k))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pilot", type=Path, help="the pilot bundle directory")
    ap.add_argument("--start", type=dt.datetime.fromisoformat, required=True, help="planned evaluation start (UTC)")
    ap.add_argument("--widen-at", type=dt.datetime.fromisoformat, required=True)
    ap.add_argument("--speedup", type=float, required=True, help="wide/base trellis encode rate")
    ap.add_argument("--cap-hours", type=float, default=36.0)
    a = ap.parse_args()
    cost = cell_costs(a.pilot, a.speedup)
    for name in ORDER:
        c = cost[name]
        print(f"{name:28s} per sample per task: base {c['base'] / 60:5.1f} min, wide {c['wide'] / 60:5.1f} min;"
              f" fixed {c['fixed']:4.0f} s")
    for n in VALUES:
        print(f"N={n:3d} in every cell: {simulate(cost, counts(n), a.start, a.widen_at)[0]:5.1f} h")
    chosen = choose(cost, a.start, a.widen_at, a.cap_hours)
    hours, rows = simulate(cost, chosen, a.start, a.widen_at)
    print(json.dumps({"counts": chosen, "projected_hours": round(hours, 2), "cells": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
