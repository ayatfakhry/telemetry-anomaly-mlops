# telwatch

Anomaly detection on spacecraft telemetry, with the workflow around the model: tracked experiments, a registry with an explicit promotion gate, a serving API, drift monitoring and CI.

It is built on the public NASA SMAP and MSL telemetry benchmark (81 labelled channels, 104 labelled anomaly sequences). The goal of the project is the engineering around the model as much as the model: every number below can be reproduced with one command, and the results section says plainly where the models do and do not work.

## What it does

```
fetch data -> train candidate -> validate (injected faults + clean alarm rate)
           -> register version -> promotion gate -> champion alias
           -> export bundle -> API (/v1/detect, /metrics) -> drift monitor
```

- **Detectors.** Eight candidates behind one interface (seven trained in the reported registry run): an EWMA residual baseline, an isolation forest on window features, forecasting detectors (ridge, gradient boosting, a small feed-forward network, or an LSTM as in the original paper) that predict each sample from recent history and the commands sent to the spacecraft and score the forecast error, and two agreement ensembles that take the geometric mean of normalised member scores so a sample only scores high when every member finds it unusual. Scores are causal: score[t] only uses data up to t (tested).
- **Dynamic thresholding.** A nonparametric threshold in the style of Hundman et al. (KDD 2018): smoothed errors, a threshold chosen per block from recent history, pruning of weak runs. The threshold for a block uses only data up to the end of that block, so it can run on a live stream (tested).
- **Validation without test labels.** The training split is nominal and unlabelled. Validation is an expanding window with two folds (fit on the first 55%, validate on the next 22.5%; then fit on the first 77.5% and validate on the rest). Each validation block is scored once clean, to count false alarms, and once with synthetic faults injected (spikes, level shifts, flatlines, noise bursts, drifts). Test labels are never used to pick a model.
- **Registry and gate.** Every run is logged to MLflow and registered as a model version. A version becomes the serving `champion` only if it passes the gate in `registry.py`: clean alarm rate at most 2%, injected-fault recall at least 0.10, and validation F0.5 at least 0.01 above the current champion. F0.5 weights precision twice as much as recall because a false alarm costs an operator's attention; that weighting was fixed before the final runs and is not tuned on test labels. Rejected versions stay in the registry with a `gate=rejected` tag.
- **Serving.** FastAPI with pydantic v2 validation, `/healthz`, `/readyz`, `/v1/model`, `/v1/channels`, `/v1/detect` and Prometheus metrics at `/metrics` (request counts and latency per route, anomaly runs per channel, input PSI per channel, loaded model info).
- **Drift monitoring.** Population stability index and a two-sample KS test against the training distribution of each channel, returned with every `/v1/detect` response and available as a replay (`telwatch monitor`).

## Quick start

```bash
pip install -e ".[dev]"          # add torch for the LSTM: pip install -e ".[dev,torch]"
telwatch fetch-data                 # SMAP/MSL parquet files into ./data (about 9 MB)
telwatch pipeline                   # train the candidates, gate, evaluate, export the champion (about 7 min on 1 CPU without PyTorch; add `pip install -e ".[torch]"` to also train the LSTM, about 6 more minutes)
telwatch serve                      # http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

A trained champion is committed under `models/champion/` so the API runs without retraining:

```bash
telwatch serve
curl -s localhost:8000/v1/model
```

```bash
python - <<'PY'
import httpx
from telwatch.data import load_channel
ch = load_channel("P-1", "data")
r = httpx.post("http://127.0.0.1:8000/v1/detect", json={
    "channel": "P-1",
    "values": ch.test_values[:3000].tolist(),
    "commands": ch.test_cmds[:3000].tolist(),
}).json()
print(r["anomalies"], r["drift"])
PY
```

Docker: `docker compose up` starts the API (port 8000) and the MLflow UI (port 5000). The image bakes in `models/champion`.

Stream a test channel through the running API in 250-sample steps with `python scripts/replay_demo.py --channel P-1`; it prints each new alarm and marks the low-confidence ones.

Other commands: `telwatch train --detector forecast-hgb`, `telwatch promote --version N`, `telwatch evaluate --version N`, `telwatch versions`, `telwatch export`, `telwatch monitor --channel P-1`. `make help` lists the make targets.

## Results

Event-level scoring on the labelled test split, as in the original benchmark paper: a labelled sequence is found if any detected run overlaps it, and a detected run that overlaps no labelled sequence is a false positive. Full table, per-channel counts and figures are in [`reports/results.md`](reports/results.md).

| detector | gate | val F0.5 (injected faults) | test precision | test recall | test F1 |
|---|---|---|---|---|---|
| ewma | passed (first champion) | 0.329 | 0.65 | 0.61 | **0.627** |
| forecast-ridge | passed | 0.479 | 0.50 | 0.69 | 0.583 |
| iforest | rejected | 0.166 | 0.34 | 0.49 | 0.398 |
| ensemble (ewma + ridge) | passed | 0.495 | 0.51 | 0.63 | 0.567 |
| forecast-hgb | passed, current champion | 0.675 | 0.41 | 0.70 | 0.520 |
| forecast-mlp (64-32 network) | rejected | 0.371 | 0.38 | 0.66 | 0.479 |
| forecast-lstm (PyTorch, 32 units) | rejected | 0.564 | 0.33 | 0.59 | 0.421 |

![comparison](reports/detector_comparison.png)

What the numbers say, without rounding in my favour:

1. **The gate picked a model that is not the best on the test labels, and three attempts to fix the validation did not change that.** Validation on injected faults is optimistic: the champion reaches 0.87 precision there and 0.41 on the real test split. I tried a precision-weighted metric (F0.5 instead of F1), agreement ensembles, and expanding-window validation with two folds instead of one tail split. The simple EWMA baseline still has the best event F1 (0.627 against 0.520). Validation and test even rank the first four detectors in opposite order. The test period differs from the training period (result 4), and injected faults on a held-out tail do not reproduce that. A caveat I cannot rule out: some of the test false positives may be real but unlabelled events, which is one of the criticisms in result 5. The two neural forecasters (mlp, LSTM) are rejected by the gate and are also worse on test (0.479 and 0.421), so there validation and test agree. The LSTM is the original paper's model; on this benchmark and these short per-channel training sets it did not beat a linear forecaster or the EWMA baseline.
2. **Smoothing and horizon move the test result a lot, and validation did not predict the direction.** `reports/sensitivity.csv` varies the error smoothing span (35 vs 12) and the forecast horizon (1, 10, 25 steps). A shorter span raises validation F1 in every row and lowers test F1 in every row. The defaults (span 35, horizon 10) were fixed in advance from the original method and not tuned on test labels.
3. **Point-adjusted F1 is flattering.** The champion scores 0.953 point-adjusted, but 0.127 point-wise (recall 0.07, because labelled sequences are long and detected runs are short). Event-level and point-adjusted scores should never be compared with each other. I report point-adjusted only because published benchmarks use it.
4. **The test split drifts from the training split.** 621 of 984 test windows of 500 samples exceed the PSI alarm level of 0.25 against the channel's training distribution (largest on M-7). Telemetry is not stationary and the nominal training window is short. This is consistent with the false alarm rate but I did not test that it is the cause.
5. **Suppressing alarms under input drift does not help.** `scripts/drift_suppression.py` drops every alarm whose preceding 500 samples have PSI of at least 0.25. Precision rises (champion 0.41 to 0.52) but recall roughly halves (0.70 to 0.33) and F1 falls from 0.52 to 0.40; the same happens for every detector, because real anomalies often come with shifted inputs. So the API flags these alarms (`low_confidence: true`, with `preceding_psi`) instead of hiding them. Results in `reports/drift_suppression.json`.
6. **Static thresholds calibrated on validation errors fail badly.** `scripts/static_threshold.py` sets each channel's threshold from clean out-of-fold errors (99th percentile, 99.9th percentile or maximum). On test this gives 100 to 200 false positives for the EWMA baseline and about 1,000 for the ridge forecaster, against 34 and 71 for the dynamic threshold. Forecast errors on the test period are far above anything seen in the training folds, which is direct evidence of the shift in result 4 and the reason the threshold adapts to recent errors. Results in `reports/static_threshold.json`.
7. **The benchmark has known problems.** Wu and Keogh (2021, IEEE TKDE, "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress") criticise SMAP and MSL for label quality and triviality. Treat absolute scores here as a comparison between detectors on the same data, not a claim about flight operations.

Example detections, one easy channel and the channel with the most false positives (G-1):

![easy](reports/example_T-3.png)
![hard](reports/example_G-1.png)

Drift monitoring on the channel with the largest shift:

![drift](reports/drift_example.png)

### Data notes

The label file has 82 rows but 81 distinct channels: `P-2` appears twice with slightly different anomaly ranges, and the loader uses the first row. The mirror also holds a `T-10` file that has no label row, so it is not used. That gives 54 SMAP and 27 MSL channels and 104 labelled sequences. Published descriptions of the benchmark usually say 82 channels and 105 anomalies; the difference is this duplicate row.

## Design decisions

- **Forecast horizon.** The default forecaster predicts each sample from history that ends 10 steps earlier. With a one-step horizon the forecast follows a fault as soon as it starts, so a level shift is visible only at onset. A longer horizon keeps it visible.
- **Commands as inputs.** Spacecraft commands explain many large, legitimate changes in a channel. The forecasters get the command at time t and a rolling count of recent commands.
- **Neural forecasters are optional.** Ridge and gradient boosting train the whole benchmark in a few minutes on one CPU, which keeps the tracking, gate and CI loop fast. The feed-forward network and the PyTorch LSTM (about 4 s per channel) sit behind the same `fit` and `score` interface. `telwatch train --cache .cache --budget 85` checkpoints each channel and resumes after a pause, which is how the LSTM was trained within short job limits.
- **Model aliases, not stages.** The registry uses a `champion` alias, which is how current MLflow versions manage promotion.
- **One bundle per model version.** Per-channel models, drift references and threshold settings are exported together, so the API image needs no MLflow server.

## Limitations

- Per-channel models trained on a few thousand nominal samples. Nothing is learned across channels.
- Detected runs are short compared with the labelled sequences, so point-wise recall is low even when events are found.
- Validation uses synthetic faults. See result 1 for how far that can be from real ones.
- The model bundle is a joblib pickle. Load bundles only from sources you trust.
- The Docker setup was written and reviewed but not built on the machine where this was developed (no Docker daemon there). CI builds the image.
- SMAP and MSL are public NASA data. The labelled anomaly file comes from the original authors' repository. The parquet mirror used by `fetch-data` is a third-party copy, so `data/SHA256SUMS` is written after download.

## Layout

```
src/telwatch/
  data.py          loading SMAP/MSL channels and labels
  features.py      causal lag and command features
  detectors.py     EWMA, isolation forest, forecast detectors
  thresholding.py  dynamic, causal threshold and run pruning
  metrics.py       event, point and point-adjusted scoring
  inject.py        synthetic faults for validation
  pipeline.py      train, validate, evaluate, bundle
  registry.py      MLflow tracking, registry, promotion gate
  drift.py         PSI and KS drift
  service.py       scoring logic behind the API
  api.py           FastAPI app and Prometheus metrics
  monitor.py       windowed replay for drift
  cli.py           command line
scripts/           fetch_data.py, sensitivity.py, make_report.py
tests/             32 tests on synthetic data (no download needed)
models/champion/   exported champion bundle and metadata
reports/           results, per-channel test reports, figures, sensitivity table
```

## Tests and CI

`pytest` runs on a small synthetic benchmark with known faults, so it needs no download. It checks that features and scores are causal, that thresholds are causal, that the gate promotes and rejects as specified, that training is deterministic for a seed, and that the API validates input and exposes metrics. GitHub Actions runs ruff and pytest on Python 3.10 to 3.12 and builds the Docker image.

## References

- K. Hundman, V. Constantinou, C. Laporte, I. Colwell, T. Soderstrom. Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. KDD 2018.
- R. Wu, E. Keogh. Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress. IEEE TKDE 2021.

## License

MIT. Dataset terms: see the original telemanom repository.
