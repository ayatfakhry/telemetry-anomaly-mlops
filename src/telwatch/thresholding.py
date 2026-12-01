"""Nonparametric dynamic thresholding of error streams (after Hundman et al., 2018).

For each block of the stream the threshold is chosen from the recent error history: among
candidate thresholds ``mean + z * std`` it picks the one whose removal of the flagged points
shrinks the mean and standard deviation the most per flagged point. Flagged runs are then pruned
so that only runs well above the rest are kept. The threshold for a block uses only errors up to
the end of that block, so the procedure can run on a live stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detectors import ewma


@dataclass(frozen=True)
class ThresholdConfig:
    smooth_span: int = 35
    history: int = 2100
    block: int = 250
    z_min: float = 2.5
    z_max: float = 12.0
    z_step: float = 0.5
    min_drop: float = 0.13  # relative drop between run maxima that separates anomalies from noise
    min_run: int = 3
    merge_gap: int = 10


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) runs of True."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def find_epsilon(e: np.ndarray, cfg: ThresholdConfig) -> float:
    mu, sd = float(e.mean()), float(e.std())
    if sd <= 1e-12 or mu <= 1e-12:
        return float("inf")
    best, best_score = float("inf"), 0.0
    z = cfg.z_min
    while z <= cfg.z_max + 1e-9:
        eps = mu + z * sd
        above = e > eps
        n_above = int(above.sum())
        if n_above:
            below = e[~above]
            d_mu = (mu - below.mean()) / mu
            d_sd = (sd - below.std()) / sd
            n_runs = len(_runs(above))
            score = (d_mu + d_sd) / (n_above + n_runs**2)
            if score > best_score:
                best, best_score = eps, score
        z += cfg.z_step
    return best


def detect(errors: np.ndarray, cfg: ThresholdConfig | None = None):
    """Return (smoothed_errors, threshold_per_point, anomaly_runs).

    Runs are inclusive (start, end) index pairs into ``errors``.
    """
    cfg = cfg or ThresholdConfig()
    e = ewma(np.asarray(errors, dtype=float), cfg.smooth_span)
    n = len(e)
    thr = np.full(n, np.inf)
    for b in range(0, n, cfg.block):
        hi = min(n, b + cfg.block)
        lo = max(0, hi - cfg.history)
        thr[b:hi] = find_epsilon(e[lo:hi], cfg)
    flagged = e > thr
    runs = _runs(flagged)
    # merge runs that are close together
    merged: list[list[int]] = []
    for s, t in runs:
        if merged and s - merged[-1][1] <= cfg.merge_gap:
            merged[-1][1] = t
        else:
            merged.append([s, t])
    runs = [(s, t) for s, t in merged if t - s + 1 >= cfg.min_run]
    runs = _prune(e, thr, runs, cfg)
    return e, thr, runs


def _prune(e, thr, runs, cfg):
    """Keep the runs that sit above the last clear drop in the ranked run peaks.

    Peaks are ranked from high to low with the largest non-anomalous error appended. If the peak
    falls by at least ``min_drop`` (relative) between two neighbours, the runs above that gap are
    treated as anomalies and the ones below it as noise. With no clear gap, all runs are kept.
    """
    if len(runs) < 2:
        return runs
    peaks = np.array([e[s : t + 1].max() for s, t in runs])
    nominal = np.ones(len(e), dtype=bool)
    for s, t in runs:
        nominal[s : t + 1] = False
    floor = float(e[nominal].max()) if nominal.any() else 0.0
    order = np.argsort(-peaks)
    ranked = np.concatenate([peaks[order], [floor]])
    drops = (ranked[:-1] - ranked[1:]) / np.maximum(ranked[:-1], 1e-12)
    big = np.flatnonzero(drops >= cfg.min_drop)
    keep_n = int(big.max()) + 1 if len(big) else len(runs)
    return [runs[i] for i in sorted(order[:keep_n].tolist())]
