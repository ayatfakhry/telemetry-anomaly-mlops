"""Feature construction for the forecasting and window-based detectors."""

from __future__ import annotations

import numpy as np


def _rolling_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Causal rolling sum over the last ``w`` rows (including the current one)."""
    c = np.cumsum(a, axis=0)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out


def lag_matrix(x: np.ndarray, lags: int, delay: int = 1) -> np.ndarray:
    """Row t holds ``lags`` values ending at x[t-delay]. Early rows are padded with the first value."""
    pad = np.concatenate([np.full(lags + delay - 1, x[0]), x])
    idx = np.arange(len(x))[:, None] + np.arange(lags)[None, :]
    return pad[idx]


def forecast_features(
    values: np.ndarray, cmds: np.ndarray | None, lags: int = 24, cmd_window: int = 10, horizon: int = 1
) -> np.ndarray:
    """Features that predict values[t] from history that ends ``horizon`` steps earlier.

    A longer horizon keeps the forecast from adapting to a fault that has just started, so
    level shifts stay visible for their whole duration rather than only at onset.

    Past values, a few summaries of them, the command issued at t and the commands issued
    in the last ``cmd_window`` steps. Commands are known to the operator in advance, so using
    the current command is legitimate.
    """
    lagged = lag_matrix(values, lags, horizon)
    diffs = np.diff(lagged, axis=1)
    parts = [
        lagged,
        lagged.mean(1, keepdims=True),
        lagged.std(1, keepdims=True),
        diffs[:, -3:],
    ]
    if cmds is not None and cmds.shape[1] > 0:
        parts += [cmds, _rolling_sum(cmds, cmd_window)]
    return np.hstack(parts)


def window_features(values: np.ndarray, window: int = 32) -> np.ndarray:
    """Shape descriptors of the trailing window ending at t (inclusive), for isolation forest."""
    pad = np.concatenate([np.full(window - 1, values[0]), values])
    idx = np.arange(len(values))[:, None] + np.arange(window)[None, :]
    w = pad[idx]
    d = np.diff(w, axis=1)
    return np.column_stack(
        [
            w[:, -1],
            w.mean(1),
            w.std(1),
            w.min(1),
            w.max(1),
            w[:, -1] - w[:, 0],
            np.abs(d).mean(1),
            np.abs(d).max(1),
        ]
    )
