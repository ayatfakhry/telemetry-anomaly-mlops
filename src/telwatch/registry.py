"""Experiment tracking and model registry on MLflow (local SQLite backend by default).

Flow: every training run is logged as an MLflow run and registered as a new model version. A
version only becomes the serving ``champion`` through :func:`promote`, which applies an explicit
gate on validation metrics. Test metrics are logged afterwards for reporting and are not part of
the gate.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from .pipeline import Bundle

MODEL_NAME = "telwatch-detector"
CHAMPION = "champion"
EXPERIMENT = "telemetry-anomaly-detection"

# Promotion gate. F0.5 weights precision twice as much as recall because a false alarm costs
# an operator's attention; the weighting is fixed here in advance, not tuned on test labels.
# A challenger replaces the champion only if it clears all three checks.
MIN_GAIN = 0.01  # validation F0.5 on injected faults must improve by at least this much
MAX_ALARM_RATE = 0.02  # share of clean validation points inside a raised alarm
MIN_RECALL = 0.10  # absolute floor so a detector that never fires cannot win on precision


def tracking_uri(root: str | Path = "mlruns") -> str:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{root / 'mlflow.db'}"


def client(root: str | Path = "mlruns") -> MlflowClient:
    uri = tracking_uri(root)
    mlflow.set_tracking_uri(uri)
    c = MlflowClient(uri)
    if c.get_experiment_by_name(EXPERIMENT) is None:
        c.create_experiment(EXPERIMENT, artifact_location=(Path(root).resolve() / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return c


def log_and_register(bundle: Bundle, val: dict, per_channel: dict, root="mlruns",
                     tags: dict | None = None) -> tuple[str, int]:
    """Log a trained bundle and register it as a new model version. Returns (run_id, version)."""
    c = client(root)
    with mlflow.start_run(run_name=bundle.detector) as run:
        mlflow.log_params({
            "detector": bundle.detector,
            "channels": bundle.meta["channels"],
            "seed": bundle.meta["seed"],
            **{f"thr_{k}": v for k, v in bundle.threshold.__dict__.items()},
        })
        mlflow.log_metrics({k: float(v) for k, v in val.items()})
        mlflow.set_tags({"stage": "validation", **(tags or {})})
        with tempfile.TemporaryDirectory() as d:
            bundle.save(Path(d) / "bundle.joblib")
            (Path(d) / "validation_by_channel.json").write_text(json.dumps(per_channel, indent=1))
            (Path(d) / "meta.json").write_text(json.dumps(bundle.meta, indent=1))
            mlflow.log_artifacts(d, artifact_path="bundle")
        run_id = run.info.run_id
        source = f"{run.info.artifact_uri}/bundle"
    try:
        c.create_registered_model(MODEL_NAME)
    except mlflow.exceptions.MlflowException:
        pass
    mv = c.create_model_version(MODEL_NAME, source=source, run_id=run_id,
                                tags={"detector": bundle.detector})
    return run_id, int(mv.version)


@dataclass
class GateDecision:
    promoted: bool
    version: int
    champion_before: int | None
    reasons: list[str]


def _val_metrics(c: MlflowClient, version) -> dict:
    return c.get_run(version.run_id).data.metrics


def promote(version: int, root="mlruns") -> GateDecision:
    """Apply the gate to ``version`` and, if it passes, move the champion alias to it."""
    c = client(root)
    cand = c.get_model_version(MODEL_NAME, str(version))
    m = _val_metrics(c, cand)
    reasons: list[str] = []
    ok = True
    if m["val_alarm_rate"] > MAX_ALARM_RATE:
        ok = False
        reasons.append(f"alarm rate {m['val_alarm_rate']:.4f} above {MAX_ALARM_RATE}")
    if m["val_injected_recall"] < MIN_RECALL:
        ok = False
        reasons.append(f"injected-fault recall {m['val_injected_recall']:.3f} below {MIN_RECALL}")
    prev = None
    try:
        champ = c.get_model_version_by_alias(MODEL_NAME, CHAMPION)
        prev = int(champ.version)
    except mlflow.exceptions.MlflowException:
        champ = None
    if champ is not None and champ.version != cand.version:
        cm = _val_metrics(c, champ)
        gain = m["val_injected_f05"] - cm["val_injected_f05"]
        if gain < MIN_GAIN:
            ok = False
            reasons.append(
                f"validation F0.5 {m['val_injected_f05']:.3f} does not beat champion "
                f"v{champ.version} ({cm['val_injected_f05']:.3f}) by {MIN_GAIN}"
            )
        else:
            reasons.append(f"validation F0.5 +{gain:.3f} over champion v{champ.version}")
    elif champ is None and ok:
        reasons.append("no champion yet; first version that clears the floor checks")
    if ok:
        c.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
        c.set_model_version_tag(MODEL_NAME, str(version), "gate", "passed")
    else:
        c.set_model_version_tag(MODEL_NAME, str(version), "gate", "rejected")
    return GateDecision(ok, version, prev, reasons)


def log_test_metrics(version: int, report: dict, root="mlruns") -> None:
    """Attach labelled-test results to the training run (reporting only)."""
    c = client(root)
    mv = c.get_model_version(MODEL_NAME, str(version))
    with mlflow.start_run(run_id=mv.run_id):
        mlflow.log_metrics({
            "test_event_f1": report["event"]["f1"],
            "test_event_precision": report["event"]["precision"],
            "test_event_recall": report["event"]["recall"],
            "test_point_adjusted_f1": report["point_adjusted"]["f1"],
            "test_point_f1": report["point"]["f1"],
        })


def export_champion(dest: str | Path = "models/champion", root="mlruns") -> Path:
    """Copy the champion bundle out of the registry so the API image needs no MLflow server."""
    c = client(root)
    mv = c.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    local = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("bundle.joblib", "meta.json"):
        shutil.copy(Path(local) / name, dest / name)
    meta = json.loads((dest / "meta.json").read_text())
    meta["registry_version"] = int(mv.version)
    meta["run_id"] = mv.run_id
    (dest / "meta.json").write_text(json.dumps(meta, indent=1))
    return dest


def list_versions(root="mlruns") -> list[dict]:
    c = client(root)
    out = []
    try:
        champ = int(c.get_model_version_by_alias(MODEL_NAME, CHAMPION).version)
    except mlflow.exceptions.MlflowException:
        champ = None
    for mv in sorted(c.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
        m = c.get_run(mv.run_id).data.metrics
        out.append({"version": int(mv.version), "detector": mv.tags.get("detector"),
                    "gate": mv.tags.get("gate", "-"), "champion": int(mv.version) == champ,
                    **{k: round(v, 4) for k, v in m.items()}})
    return out
