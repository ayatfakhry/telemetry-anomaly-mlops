import pytest
from fastapi.testclient import TestClient

from telwatch.api import create_app
from telwatch.data import load_channel
from telwatch.pipeline import train
from telwatch.service import Service


@pytest.fixture(scope="module")
def client(synth_dir):
    bundle, _val, _ = train("forecast-ridge", synth_dir, log=lambda *a: None)
    bundle.meta["registry_version"] = 1
    with TestClient(create_app(Service(bundle))) as c:
        yield c


def test_health_and_model(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200
    assert client.get("/v1/model").json()["detector"] == "forecast-ridge"
    assert client.get("/v1/channels").json()["channels"] == ["X-1", "X-2", "X-3"]


def test_detect_finds_the_level_shift(client, synth_dir):
    ch = load_channel("X-1", synth_dir)
    r = client.post("/v1/detect", json={"channel": "X-1", "values": ch.test_values.tolist(),
                                        "commands": ch.test_cmds.tolist()})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 3000 and body["model_version"] == 1
    assert any(a["start"] <= 1350 and a["end"] >= 1200 for a in body["anomalies"])
    assert body["drift"]["status"] in {"ok", "warn", "alarm"}


@pytest.mark.parametrize("payload", [
    {"channel": "nope", "values": [0.0] * 200},
    {"channel": "X-1", "values": [0.0] * 10},
    {"channel": "X-1", "values": [0.0] * 200, "commands": [[0.0, 0.0]] * 200},
])
def test_bad_requests_are_422(client, payload):
    assert client.post("/v1/detect", json=payload).status_code == 422


def test_metrics_endpoint_counts_requests(client):
    client.get("/healthz")
    text = client.get("/metrics").text
    assert 'telwatch_requests_total{route="/healthz",status="200"}' in text
    assert "telwatch_model_info" in text


def test_no_model_gives_503(tmp_path, monkeypatch):
    monkeypatch.setattr("telwatch.api.MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(create_app()) as c:
        assert c.get("/readyz").status_code == 503
        assert c.get("/healthz").status_code == 200
