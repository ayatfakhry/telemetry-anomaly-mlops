"""Training and evaluation of a detector across all channels."""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from . import __version__
from .data import Channel, list_channels, load_channel
from .detectors import make_detector
from .drift import DriftReference
from .inject import inject
from .metrics import Counts, event_counts, point_adjusted_counts, point_counts
from .thresholding import ThresholdConfig, detect

SCHEMA_VERSION = 1


@dataclass
class Bundle:
    """Everything the serving layer needs, in one artifact."""

    detector: str
    models: dict = field(default_factory=dict)
    drift_ref: dict = field(default_factory=dict)
    n_cmds: dict = field(default_factory=dict)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"schema": SCHEMA_VERSION, "bundle": self}, path, compress=3)
        return path

    @staticmethod
    def load(path: str | Path) -> Bundle:
        blob = joblib.load(path)
        if blob.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"unsupported bundle schema {blob.get('schema')}")
        return blob["bundle"]


FOLD_CUTS = (0.55, 0.775)  # expanding window: fit on [0, cut), validate on [cut, next cut or end)


def validate_channel(make, ch: Channel, cfg: ThresholdConfig, seed: int = 0) -> dict:
    """Expanding-window validation on the nominal training data.

    Two folds: fit on the first 55% and validate on the next 22.5%, then fit on the first 77.5% and
    validate on the rest. Each validation block is scored twice, clean (to count false alarms) and
    with synthetic faults injected (to count detections). Later folds see behaviour that earlier
    folds did not, which is closer to deployment than one tail split. No test labels are used.
    """
    n = len(ch.train_values)
    cuts = [int(n * c) for c in FOLD_CUTS] + [n]
    out = {"alarm_points": 0, "n": 0, "alarm_runs": 0, "inj_tp": 0, "inj_fp": 0, "inj_fn": 0}
    for k in range(len(FOLD_CUTS)):
        lo, hi = cuts[k], cuts[k + 1]
        ctx = min(200, lo)
        if hi - lo < 40:
            continue
        det = make().fit(ch.train_values[:lo], ch.train_cmds[:lo])
        v, c = ch.train_values[lo - ctx : hi], ch.train_cmds[lo - ctx : hi]
        clean = det.score(v, c)[ctx:]
        _, _, runs = detect(clean, cfg)
        out["alarm_points"] += sum(t - s + 1 for s, t in runs)
        out["n"] += len(clean)
        out["alarm_runs"] += len(runs)
        corrupted, events = inject(v[ctx:], seed=seed + k + zlib.crc32(ch.chan_id.encode()) % 10_000)
        full = np.concatenate([v[:ctx], corrupted])
        _, _, inj_runs = detect(det.score(full, c)[ctx:], cfg)
        ec = event_counts(inj_runs, [(s, e) for s, e, _ in events])
        out["inj_tp"] += ec.tp
        out["inj_fp"] += ec.fp
        out["inj_fn"] += ec.fn
    return out


class TrainingPaused(RuntimeError):
    """Raised when the time budget runs out. Finished channels are cached; rerun to resume."""


def train(detector: str, data_dir: Path, channels: list[str] | None = None,
          cfg: ThresholdConfig | None = None, seed: int = 0, log=print,
          cache_dir: str | Path | None = None, budget: float | None = None):
    """Validate, then refit on all nominal training data. Returns (bundle, validation_metrics)."""
    cfg = cfg or ThresholdConfig()
    channels = channels or list_channels(data_dir)
    bundle = Bundle(detector=detector, threshold=cfg)
    per_channel = {}
    t0 = time.time()
    for i, cid in enumerate(channels, 1):
        cache_file = None
        if cache_dir is not None:
            key = zlib.crc32(repr((detector, seed, sorted(cfg.__dict__.items()), FOLD_CUTS)).encode())
            cache_file = Path(cache_dir) / f"{detector}-{key:08x}-{cid}.joblib"
        if cache_file is not None and cache_file.exists():
            per_channel[cid], det, ref, n_cmds = joblib.load(cache_file)
        else:
            if budget is not None and time.time() - t0 > budget:
                raise TrainingPaused(f"{detector}: paused after {i - 1}/{len(channels)} channels")
            ch = load_channel(cid, data_dir)
            per_channel[cid] = validate_channel(lambda: make_detector(detector, seed), ch, cfg, seed)
            det = make_detector(detector, seed).fit(ch.train_values, ch.train_cmds)
            ref, n_cmds = DriftReference.fit(ch.train_values), ch.n_cmds
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump((per_channel[cid], det, ref, n_cmds), cache_file)
        bundle.models[cid] = det
        bundle.drift_ref[cid] = ref
        bundle.n_cmds[cid] = n_cmds
        if i % 20 == 0:
            log(f"  trained {i}/{len(channels)} channels ({time.time() - t0:.0f}s)")
    alarm = sum(v["alarm_points"] for v in per_channel.values())
    total = sum(v["n"] for v in per_channel.values())
    inj = Counts(sum(v["inj_tp"] for v in per_channel.values()),
                 sum(v["inj_fp"] for v in per_channel.values()),
                 sum(v["inj_fn"] for v in per_channel.values()))
    val = {
        "val_injected_f1": inj.f1,
        "val_injected_f05": inj.f_beta(0.5),
        "val_injected_precision": inj.precision,
        "val_injected_recall": inj.recall,
        "val_alarm_rate": alarm / total,
        "val_alarm_runs_per_channel": float(np.mean([v["alarm_runs"] for v in per_channel.values()])),
        "train_seconds": time.time() - t0,
    }
    bundle.meta = {
        "telwatch_version": __version__,
        "detector": detector,
        "channels": len(channels),
        "seed": seed,
        "threshold_config": cfg.__dict__,
        **{k: round(v, 6) for k, v in val.items()},
    }
    return bundle, val, per_channel


def evaluate(bundle: Bundle, data_dir: Path, channels: list[str] | None = None) -> dict:
    """Score the labelled test split. Used for reporting, never for model selection."""
    channels = channels or list(bundle.models)
    ev, pt, pa = Counts(), Counts(), Counts()
    by_sc: dict[str, Counts] = {}
    rows = {}
    for cid in channels:
        ch = load_channel(cid, data_dir)
        det = bundle.models[cid]
        scores = det.score(ch.test_values, ch.test_cmds)
        _, _, runs = detect(scores, bundle.threshold)
        labels = ch.test_labels()
        c = event_counts(runs, ch.anomalies)
        ev, pt, pa = ev + c, pt + point_counts(runs, labels), pa + point_adjusted_counts(runs, labels)
        by_sc[ch.spacecraft] = by_sc.get(ch.spacecraft, Counts()) + c
        rows[cid] = {"spacecraft": ch.spacecraft, "true": len(ch.anomalies), "pred": len(runs),
                     **{k: getattr(c, k) for k in ("tp", "fp", "fn")}}
    return {
        "event": ev.as_dict(),
        "point": pt.as_dict(),
        "point_adjusted": pa.as_dict(),
        "by_spacecraft": {k: v.as_dict() for k, v in by_sc.items()},
        "channels": rows,
    }
