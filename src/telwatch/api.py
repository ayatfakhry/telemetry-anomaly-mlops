"""HTTP API. Run with ``uvicorn telwatch.api:app`` or ``telwatch serve``."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from . import __version__
from .service import MAX_POINTS, MIN_POINTS, RequestError, Service

MODEL_DIR = os.environ.get("TELWATCH_MODEL_DIR", "models/champion")


class DetectRequest(BaseModel):
    channel: str = Field(examples=["P-1"])
    values: list[float] = Field(min_length=MIN_POINTS, max_length=MAX_POINTS,
                                description="Telemetry samples in time order, scaled as in the training data.")
    commands: list[list[float]] | None = Field(
        default=None, description="Optional one-hot command matrix, one row per sample.")


class Anomaly(BaseModel):
    start: int
    end: int
    peak: float
    preceding_psi: float
    low_confidence: bool


class Drift(BaseModel):
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: str


class DetectResponse(BaseModel):
    channel: str
    detector: str
    model_version: int | None
    n: int
    commands_assumed_zero: bool
    scores: list[float]
    smoothed_scores: list[float]
    thresholds: list[float | None]
    anomalies: list[Anomaly]
    drift: Drift


def create_app(service: Service | None = None) -> FastAPI:
    registry = CollectorRegistry()
    requests_total = Counter("telwatch_requests_total", "Requests", ["route", "status"], registry=registry)
    latency = Histogram("telwatch_request_seconds", "Request latency", ["route"], registry=registry,
                        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
    anomalies_total = Counter("telwatch_anomalies_total", "Anomaly runs returned", ["channel"], registry=registry)
    drift_psi = Gauge("telwatch_input_psi", "PSI of the latest window per channel", ["channel"], registry=registry)
    model_info = Gauge("telwatch_model_info", "Loaded model", ["detector", "version"], registry=registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service
        if app.state.service is None:
            try:
                app.state.service = Service.from_dir(MODEL_DIR)
            except FileNotFoundError:
                app.state.service = None
        svc = app.state.service
        if svc is not None:
            model_info.labels(svc.bundle.detector, str(svc.meta.get("registry_version"))).set(1)
        yield

    app = FastAPI(title="telwatch", version=__version__,
                  description="Anomaly detection on spacecraft telemetry channels.", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        latency.labels(path).observe(time.perf_counter() - start)
        requests_total.labels(path, str(response.status_code)).inc()
        return response

    def svc_or_503() -> Service:
        if app.state.service is None:
            raise HTTPException(503, "no model loaded; export a champion with `telwatch export`")
        return app.state.service

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz():
        svc_or_503()
        return {"status": "ready"}

    @app.get("/v1/model")
    def model():
        return svc_or_503().info()

    @app.get("/v1/channels")
    def channels():
        return {"channels": svc_or_503().channels}

    @app.post("/v1/detect", response_model=DetectResponse)
    def detect(req: DetectRequest):
        svc = svc_or_503()
        try:
            out = svc.detect(req.channel, req.values, req.commands)
        except RequestError as e:
            raise HTTPException(422, str(e)) from e
        anomalies_total.labels(req.channel).inc(len(out["anomalies"]))
        drift_psi.labels(req.channel).set(out["drift"]["psi"])
        return out

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
