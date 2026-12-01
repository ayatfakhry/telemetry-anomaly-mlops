# Model card: telwatch champion detector

| | |
|---|---|
| Model | per-channel `forecast-hgb` (gradient boosting forecaster, horizon 10, 24 lags) with dynamic thresholding |
| Version | registry version 5 (see `models/champion/meta.json`) |
| Task | flag anomalous stretches in a single spacecraft telemetry channel |
| Data | NASA SMAP (54 channels) and MSL (27 channels), nominal training split, 81 separate models |
| Intended use | research and portfolio demonstration, comparing detectors on a public benchmark |
| Not intended for | operating a real spacecraft, safety decisions, or any channel outside the 81 it was trained on |

## Training and validation

Validated with an expanding window (two folds), clean and with injected faults. Then refitted on all nominal training data for the exported bundle. Seed 0.

## Performance (labelled test split, event level)

Precision 0.41, recall 0.70, F1 0.52 over 104 labelled sequences. SMAP F1 0.51, MSL F1 0.53. On the same split the EWMA baseline reaches F1 0.63 and an ewma+ridge agreement ensemble 0.57. The LSTM variant reaches 0.42 and the feed-forward network 0.48; both are rejected by the registry gate. Alarms raised after the input has drifted (PSI >= 0.25 on the preceding 500 samples) are returned with `low_confidence: true` rather than dropped, since dropping them halves recall. See README results for the discussion.

## Known failure modes

- False alarms when a channel's behaviour in the test period differs from the training period. Drift monitoring flags most of these windows.
- Short detected runs against long labelled sequences: weak point-wise recall.
- Flatline faults are hard for any forecast-error detector, since a constant signal is easy to predict.
- Binary or near-constant channels: the forecast error is dominated by switching events.

## Monitoring in production

`/metrics` exposes request counts, latency, anomaly runs per channel and the latest input PSI per channel. A PSI above 0.25 on a channel means its input distribution has moved far from training; retrain or review before trusting its alarms.
