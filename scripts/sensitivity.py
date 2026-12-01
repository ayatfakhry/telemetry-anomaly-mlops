"""Sensitivity of test results to the two main design knobs: forecast horizon and error smoothing.

Reported as a table, not used to pick a model. Selection goes through the registry gate, which
only sees validation data.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telwatch.pipeline import evaluate, train
from telwatch.thresholding import ThresholdConfig

DATA = Path("data")
rows = []
for det in ["ewma", "forecast-ridge-h1", "forecast-ridge-h10", "forecast-ridge-h25"]:
    for span in (35, 12):
        bundle, val, _ = train(det, DATA, cfg=ThresholdConfig(smooth_span=span), log=lambda *a: None)
        ev = evaluate(bundle, DATA)
        e = ev["event"]
        rows.append({"detector": det, "smooth_span": span,
                     "val_injected_f1": round(val["val_injected_f1"], 3),
                     "val_alarm_rate": round(val["val_alarm_rate"], 4),
                     "test_precision": e["precision"], "test_recall": e["recall"],
                     "test_f1": e["f1"], "test_false_positives": e["fp"]})
        print(rows[-1], flush=True)
out = Path("reports/sensitivity.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
