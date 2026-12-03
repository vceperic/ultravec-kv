#!/usr/bin/env python3
"""Dependency-free attention oracle, exercised by the smoke tier and its unit test."""
from __future__ import annotations

import argparse
import math
import random


def dot(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("dot-product dimensions differ")
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def attention(
    query: list[float],
    decoded_keys: list[list[float]],
    decoded_values: list[list[float]],
    scale: float | None = None,
) -> list[float]:
    """Stable scaled-dot-product attention over already-decoded K/V records."""
    if not decoded_keys or len(decoded_keys) != len(decoded_values):
        raise ValueError("K and V caches must be non-empty and equally long")
    if any(len(key) != len(query) for key in decoded_keys):
        raise ValueError("key dimensions differ from query")
    value_dim = len(decoded_values[0])
    if any(len(value) != value_dim for value in decoded_values):
        raise ValueError("value dimensions differ")
    scale = scale if scale is not None else 1.0 / math.sqrt(len(query))
    logits = [dot(query, key) * scale for key in decoded_keys]
    maximum = max(logits)
    weights = [math.exp(logit - maximum) for logit in logits]
    denominator = math.fsum(weights)
    return [
        math.fsum(weight * value[column] for weight, value in zip(weights, decoded_values, strict=True))
        / denominator
        for column in range(value_dim)
    ]


def online_attention(
    query: list[float],
    decoded_keys: list[list[float]],
    decoded_values: list[list[float]],
    scale: float | None = None,
) -> list[float]:
    """One-pass online-softmax oracle matching the fused compressed kernel."""
    if not decoded_keys or len(decoded_keys) != len(decoded_values):
        raise ValueError("K and V caches must be non-empty and equally long")
    scale = scale if scale is not None else 1.0 / math.sqrt(len(query))
    value_dim = len(decoded_values[0])
    maximum = -math.inf
    denominator = 0.0
    output = [0.0] * value_dim
    for key, value in zip(decoded_keys, decoded_values, strict=True):
        logit = dot(query, key) * scale
        next_maximum = max(maximum, logit)
        old_scale = 0.0 if maximum == -math.inf else math.exp(maximum - next_maximum)
        new_scale = math.exp(logit - next_maximum)
        denominator = denominator * old_scale + new_scale
        for column in range(value_dim):
            output[column] = output[column] * old_scale + value[column] * new_scale
        maximum = next_maximum
    return [value / denominator for value in output]


def smoke(seed: int) -> None:
    randomizer = random.Random(seed)
    query = [randomizer.uniform(-1, 1) for _ in range(16)]
    keys = [[randomizer.uniform(-1, 1) for _ in range(16)] for _ in range(37)]
    values = [[randomizer.uniform(-1, 1) for _ in range(12)] for _ in range(37)]
    expected = attention(query, keys, values)
    actual = online_attention(query, keys, values)
    maximum_error = max(abs(left - right) for left, right in zip(expected, actual, strict=True))
    if maximum_error > 2e-15:
        raise RuntimeError(f"online attention diverged: max_abs={maximum_error}")
    print(f"reference attention: PASS (seed={seed}, max_abs={maximum_error:.3g})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if not args.smoke:
        parser.error("only --smoke is available")
    smoke(args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
