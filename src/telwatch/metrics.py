"""Event-level and point-level scoring of detected anomaly runs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, o: Counts) -> Counts:
        return Counts(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def f_beta(self, beta: float) -> float:
        p, r = self.precision, self.recall
        b2 = beta * beta
        return (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0

    def as_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def _overlap(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def event_counts(pred: list[tuple[int, int]], true: list[tuple[int, int]]) -> Counts:
    """Event-level scoring as in Hundman et al.

    A true anomaly sequence is found (TP) if any predicted run overlaps it, missed (FN) otherwise.
    A predicted run that overlaps no true sequence is a false positive.
    """
    tp = sum(any(_overlap(t, p) for p in pred) for t in true)
    fn = len(true) - tp
    fp = sum(not any(_overlap(p, t) for t in true) for p in pred)
    return Counts(tp, fp, fn)


def point_counts(pred: list[tuple[int, int]], labels: np.ndarray) -> Counts:
    """Plain point-wise scoring. Strict, and usually much lower than point-adjusted scoring."""
    y = np.zeros(len(labels), dtype=bool)
    for s, t in pred:
        y[s : t + 1] = True
    return Counts(int((y & labels).sum()), int((y & ~labels).sum()), int((~y & labels).sum()))


def point_adjusted_counts(pred: list[tuple[int, int]], labels: np.ndarray) -> Counts:
    """Point-adjusted scoring: one hit inside a true sequence credits the whole sequence.

    Widely used in the literature and known to inflate scores; reported only for comparison.
    """
    y = np.zeros(len(labels), dtype=bool)
    for s, t in pred:
        y[s : t + 1] = True
    adj = y.copy()
    d = np.diff(np.concatenate([[0], labels.astype(np.int8), [0]]))
    for s, t in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
        if y[s : t + 1].any():
            adj[s : t + 1] = True
    return Counts(int((adj & labels).sum()), int((adj & ~labels).sum()), int((~adj & labels).sum()))
