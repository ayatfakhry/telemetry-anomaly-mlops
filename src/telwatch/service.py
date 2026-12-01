"""Scoring logic behind the API, kept free of web framework code so it is easy to test."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .drift import drift_report
from .monitor import annotate_runs
from .pipeline import Bundle
from .thresholding import detect

MIN_POINTS = 100
MAX_POINTS = 20_000


class RequestError(ValueError):
    """The request is well-formed JSON but cannot be scored."""


class Service:
    def __init__(self, bundle: Bundle, meta: dict | None = None):
        self.bundle = bundle
        self.meta = meta or dict(bundle.meta)

    @classmethod
    def from_dir(cls, path: str | Path) -> Service:
        path = Path(path)
        bundle = Bundle.load(path / "bundle.joblib")
        meta_file = path / "meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else None
        return cls(bundle, meta)

    @property
    def channels(self) -> list[str]:
        return sorted(self.bundle.models)

    def info(self) -> dict:
        return {
            "detector": self.bundle.detector,
            "registry_version": self.meta.get("registry_version"),
            "run_id": self.meta.get("run_id"),
            "channels": len(self.bundle.models),
            "validation": {k: v for k, v in self.meta.items() if k.startswith("val_")},
            "threshold": self.bundle.threshold.__dict__,
        }

    def detect(self, channel: str, values, commands=None) -> dict:
        if channel not in self.bundle.models:
            raise RequestError(f"unknown channel {channel!r}")
        x = np.asarray(values, dtype=float)
        if x.ndim != 1 or not (MIN_POINTS <= len(x) <= MAX_POINTS):
            raise RequestError(f"values must be a flat list of {MIN_POINTS} to {MAX_POINTS} numbers")
        if not np.isfinite(x).all():
            raise RequestError("values contain NaN or infinity")
        n_cmds = self.bundle.n_cmds[channel]
        assumed = commands is None
        if assumed:
            cmds = np.zeros((len(x), n_cmds))
        else:
            cmds = np.asarray(commands, dtype=float)
            if cmds.shape != (len(x), n_cmds):
                raise RequestError(f"commands must have shape [{len(x)}, {n_cmds}] for {channel}")
        model = self.bundle.models[channel]
        scores = model.score(x, cmds)
        smooth, thr, runs = detect(scores, self.bundle.threshold)
        notes = annotate_runs(self.bundle, channel, x, runs)
        return {
            "channel": channel,
            "detector": self.bundle.detector,
            "model_version": self.meta.get("registry_version"),
            "n": len(x),
            "commands_assumed_zero": assumed,
            "scores": np.round(scores, 6).tolist(),
            "smoothed_scores": np.round(smooth, 6).tolist(),
            "thresholds": [None if not math.isfinite(t) else round(float(t), 6) for t in thr],
            "anomalies": [
                {
                    "start": int(s),
                    "end": int(t),
                    "peak": round(float(smooth[s : t + 1].max()), 6),
                    "preceding_psi": note["psi"],
                    "low_confidence": note["drift_status"] == "alarm",
                }
                for (s, t), note in zip(runs, notes)
            ],
            "drift": drift_report(self.bundle.drift_ref[channel], x),
        }
