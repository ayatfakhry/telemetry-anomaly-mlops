"""Input drift between the training distribution of a channel and an incoming window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

PSI_WARN = 0.10
PSI_ALARM = 0.25  # common rule of thumb: <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift


@dataclass
class DriftReference:
    edges: np.ndarray  # interior quantile edges
    proportions: np.ndarray  # expected share per bin
    sample: np.ndarray  # small subsample for the KS test

    @classmethod
    def fit(cls, values: np.ndarray, bins: int = 10, sample_size: int = 500) -> DriftReference:
        qs = np.linspace(0, 1, bins + 1)[1:-1]
        edges = np.unique(np.quantile(values, qs))
        counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        props = counts / counts.sum()
        rng = np.random.default_rng(0)
        take = min(sample_size, len(values))
        return cls(edges, props, rng.choice(values, take, replace=False))


def psi(ref: DriftReference, values: np.ndarray, eps: float = 5e-3) -> float:
    counts = np.bincount(np.searchsorted(ref.edges, values, side="right"), minlength=len(ref.proportions))
    actual = np.maximum(counts / max(counts.sum(), 1), eps)
    expected = np.maximum(ref.proportions, eps)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(ref: DriftReference, values: np.ndarray) -> dict:
    p = psi(ref, values)
    ks = stats.ks_2samp(ref.sample, values)
    status = "alarm" if p >= PSI_ALARM else "warn" if p >= PSI_WARN else "ok"
    return {
        "psi": round(p, 4),
        "ks_statistic": round(float(ks.statistic), 4),
        "ks_pvalue": float(ks.pvalue),
        "status": status,
    }
