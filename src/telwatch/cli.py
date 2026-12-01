"""Command line entry point: ``telwatch <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .detectors import DETECTORS, available_detectors


def _train_register(args) -> None:
    from . import registry
    from .pipeline import TrainingPaused, train

    try:
        bundle, val, per_channel = train(
            args.detector, Path(args.data), seed=args.seed,
            cache_dir=getattr(args, "cache", None), budget=getattr(args, "budget", None),
        )
    except TrainingPaused as e:
        print(f"{e}; rerun the same command to resume from the cache")
        sys.exit(75)
    run_id, version = registry.log_and_register(bundle, val, per_channel, root=args.mlruns)
    print(json.dumps({"detector": args.detector, "run_id": run_id, "version": version,
                      **{k: round(v, 4) for k, v in val.items()}}, indent=1))


def _promote(args) -> None:
    from . import registry

    d = registry.promote(args.version, root=args.mlruns)
    print(json.dumps(d.__dict__, indent=1))
    sys.exit(0 if d.promoted else 3)


def _evaluate(args) -> None:
    from . import registry
    from .pipeline import Bundle, evaluate
    from .service import Service  # noqa: F401  (import check)

    c = registry.client(args.mlruns)
    mv = c.get_model_version(registry.MODEL_NAME, str(args.version))
    import mlflow

    local = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
    bundle = Bundle.load(Path(local) / "bundle.joblib")
    report = evaluate(bundle, Path(args.data))
    registry.log_test_metrics(args.version, report, root=args.mlruns)
    out = Path(args.out) / f"test_v{args.version}_{bundle.detector}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("event", "point", "point_adjusted", "by_spacecraft")}, indent=1))


def _versions(args) -> None:
    from . import registry

    for row in registry.list_versions(args.mlruns):
        print(json.dumps(row))


def _export(args) -> None:
    from . import registry

    print(registry.export_champion(args.dest, root=args.mlruns))


def _serve(args) -> None:
    import os

    import uvicorn

    os.environ["TELWATCH_MODEL_DIR"] = args.model_dir
    uvicorn.run("telwatch.api:app", host=args.host, port=args.port)


def _monitor(args) -> None:
    from .data import load_channel
    from .monitor import replay
    from .pipeline import Bundle

    bundle = Bundle.load(Path(args.model_dir) / "bundle.joblib")
    ch = load_channel(args.channel, Path(args.data))
    for row in replay(bundle, args.channel, ch.test_values, ch.test_cmds, args.window):
        print(json.dumps(row))


def _fetch(args) -> None:
    root = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(root))
    import fetch_data

    fetch_data.main(args.data)


def _pipeline(args) -> None:
    """Retraining workflow: train each candidate, apply the gate, evaluate, export the champion."""
    import mlflow

    from . import registry
    from .pipeline import Bundle, evaluate

    versions = []
    detectors = args.detectors or available_detectors()
    skipped = [d for d in detectors if d not in available_detectors()]
    if skipped:
        print(f"skipping {skipped}: PyTorch is not installed (pip install 'telwatch[torch]')")
    detectors = [d for d in detectors if d not in skipped]
    if not detectors:
        sys.exit("nothing to train")
    for det in detectors:
        sub = argparse.Namespace(detector=det, data=args.data, seed=args.seed, mlruns=args.mlruns,
                                 cache=args.cache, budget=args.budget)
        print(f"== {det}")
        _train_register(sub)
        v = registry.list_versions(args.mlruns)[-1]["version"]
        d = registry.promote(v, root=args.mlruns)
        print(f"   gate: {'PASSED' if d.promoted else 'REJECTED'}  {'; '.join(d.reasons)}")
        versions.append(v)
    c = registry.client(args.mlruns)
    for v in versions:
        mv = c.get_model_version(registry.MODEL_NAME, str(v))
        local = mlflow.artifacts.download_artifacts(artifact_uri=mv.source)
        b = Bundle.load(Path(local) / "bundle.joblib")
        rep = evaluate(b, Path(args.data))
        registry.log_test_metrics(v, rep, root=args.mlruns)
        out = Path(args.out) / f"test_v{v}_{b.detector}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1))
    print("champion exported to", registry.export_champion(args.model_dir, root=args.mlruns))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="telwatch", description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--mlruns", default="mlruns")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch-data", help="download the SMAP/MSL benchmark")
    s.set_defaults(fn=_fetch)

    s = sub.add_parser("train", help="train a detector, log it to MLflow and register a version")
    s.add_argument("--detector", default="forecast-ridge", help=f"one of {DETECTORS} (forecast-*-hN sets the horizon)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cache", default=None, help="directory for per-channel checkpoints (enables resuming)")
    s.add_argument("--budget", type=float, default=None, help="pause after this many seconds of training")
    s.set_defaults(fn=_train_register)

    s = sub.add_parser("promote", help="apply the promotion gate to a registered version")
    s.add_argument("--version", type=int, required=True)
    s.set_defaults(fn=_promote)

    s = sub.add_parser("evaluate", help="score a registered version on the labelled test split")
    s.add_argument("--version", type=int, required=True)
    s.add_argument("--out", default="reports")
    s.set_defaults(fn=_evaluate)

    s = sub.add_parser("versions", help="list registered versions with their metrics")
    s.set_defaults(fn=_versions)

    s = sub.add_parser("export", help="copy the champion bundle out of the registry")
    s.add_argument("--dest", default="models/champion")
    s.set_defaults(fn=_export)

    s = sub.add_parser("pipeline", help="train all candidates, gate, evaluate, export champion")
    s.add_argument("--detectors", nargs="+", default=None, help="default: every detector that can run here")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="reports")
    s.add_argument("--model-dir", default="models/champion")
    s.add_argument("--cache", default=None)
    s.add_argument("--budget", type=float, default=None)
    s.set_defaults(fn=_pipeline)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--model-dir", default="models/champion")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=_serve)

    s = sub.add_parser("monitor", help="replay a test channel in windows and print drift per window")
    s.add_argument("--channel", required=True)
    s.add_argument("--window", type=int, default=500)
    s.add_argument("--model-dir", default="models/champion")
    s.set_defaults(fn=_monitor)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
