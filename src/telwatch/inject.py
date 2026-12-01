"""Synthetic anomaly injection for validation.

The nominal training data has no labels, so a model cannot be scored on it directly. Injecting a
known set of faults into the held-out tail gives a validation score that does not touch the test
labels. The fault types follow common telemetry failure modes.
"""

from __future__ import annotations

import numpy as np

KINDS = ("spike", "level_shift", "flatline", "noise_burst", "drift")


def inject(values: np.ndarray, seed: int, n_events: int = 4, min_gap: int = 120):
    """Return (corrupted copy, list of inclusive (start, end, kind)). Leaves the first 100 points clean."""
    rng = np.random.default_rng(seed)
    x = values.astype(float).copy()
    amp = max(float(np.std(values)), 0.05)
    n = len(x)
    events: list[tuple[int, int, str]] = []
    tries = 0
    while len(events) < n_events and tries < 200:
        tries += 1
        kind = KINDS[rng.integers(len(KINDS))]
        length = {"spike": int(rng.integers(3, 6)), "level_shift": int(rng.integers(30, 70)),
                  "flatline": int(rng.integers(30, 60)), "noise_burst": int(rng.integers(25, 50)),
                  "drift": int(rng.integers(40, 80))}[kind]
        if n - length - 10 <= 100:
            continue
        start = int(rng.integers(100, n - length - 10))
        end = start + length - 1
        if any(start < e + min_gap and end > s - min_gap for s, e, _ in events):
            continue
        sign = rng.choice([-1.0, 1.0])
        seg = slice(start, end + 1)
        if kind == "spike":
            x[seg] += sign * amp * rng.uniform(4, 7)
        elif kind == "level_shift":
            x[seg] += sign * amp * rng.uniform(2.5, 4)
        elif kind == "flatline":
            x[seg] = x[start]
        elif kind == "noise_burst":
            x[seg] += rng.normal(0, amp * rng.uniform(1.0, 2.0), length)
        else:
            x[seg] += sign * np.linspace(0, amp * rng.uniform(3, 5), length)
        events.append((start, end, kind))
    return x, sorted(events)
