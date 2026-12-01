"""Does suppressing alarms raised under input drift improve precision enough to be worth it?

For each detected run, measure PSI on the 500 samples before the run starts. Runs with PSI at or
above 0.25 are dropped, and event-level scores are compared. Uses only inputs, never labels, to
decide what to drop. Writes reports/drift_suppression.json.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow

from telwatch import registry
from telwatch.data import load_channel
from telwatch.metrics import Counts, event_counts
from telwatch.monitor import annotate_runs
from telwatch.pipeline import Bundle
from telwatch.thresholding import detect

client = registry.client()
out = {}
for row in registry.list_versions():
    if row["detector"] not in {"ewma", "forecast-ridge", "ensemble", "forecast-hgb"}:
        continue
    mv = client.get_model_version(registry.MODEL_NAME, str(row["version"]))
    b = Bundle.load(Path(mlflow.artifacts.download_artifacts(artifact_uri=mv.source)) / "bundle.joblib")
    base, kept = Counts(), Counts()
    for cid in b.models:
        ch = load_channel(cid, Path("data"))
        runs = detect(b.models[cid].score(ch.test_values, ch.test_cmds), b.threshold)[2]
        notes = annotate_runs(b, cid, ch.test_values, runs)
        base = base + event_counts(runs, ch.anomalies)
        keep = [(n["start"], n["end"]) for n in notes if n["drift_status"] != "alarm"]
        kept = kept + event_counts(keep, ch.anomalies)
    out[row["detector"]] = {"all_alarms": base.as_dict(), "drifted_alarms_suppressed": kept.as_dict()}
    print(row["detector"], out[row["detector"]], flush=True)
Path("reports/drift_suppression.json").write_text(json.dumps(out, indent=1))
