"""Replay a channel window by window and track input drift and alarms, as a live deployment would."""

from __future__ import annotations

import numpy as np

from .drift import drift_report
from .pipeline import Bundle
from .thresholding import detect


def replay(bundle: Bundle, channel: str, values: np.ndarray, cmds: np.ndarray, window: int = 500) -> list[dict]:
    model = bundle.models[channel]
    scores = model.score(values, cmds)
    _, _, runs = detect(scores, bundle.threshold)
    rows = []
    for start in range(0, len(values) - window + 1, window):
        sl = slice(start, start + window)
        rep = drift_report(bundle.drift_ref[channel], values[sl])
        alarms = [r for r in runs if r[0] <= sl.stop - 1 and r[1] >= sl.start]
        rows.append({"start": start, "end": start + window - 1, "alarm_runs": len(alarms), **rep})
    return rows


def annotate_runs(bundle: Bundle, channel: str, values: np.ndarray, runs, window: int = 500) -> list[dict]:
    """Attach the input drift status of the surrounding window to each detected run.

    The window is the ``window`` samples that end just before the run starts, so the anomaly itself
    does not contaminate the drift estimate and only past data is used. Alarms raised while the
    input was already far from the training distribution are lower confidence; the caller decides
    whether to suppress or only flag them.
    """
    from .drift import drift_report

    ref = bundle.drift_ref[channel]
    out = []
    for s, t in runs:
        lo = max(0, s - window)
        rep = drift_report(ref, values[lo:s]) if s - lo >= 50 else {"psi": 0.0, "status": "ok"}
        out.append({"start": s, "end": t, "psi": rep["psi"], "drift_status": rep["status"]})
    return out
