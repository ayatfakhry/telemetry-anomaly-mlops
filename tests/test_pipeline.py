import numpy as np
import pytest

from telwatch.data import list_channels, load_channel
from telwatch.detectors import DETECTORS, make_detector
from telwatch.pipeline import Bundle, evaluate, train


def test_loader(synth_dir):
    assert list_channels(synth_dir) == ["X-1", "X-2", "X-3"]
    ch = load_channel("X-1", synth_dir)
    assert ch.n_cmds == 3 and ch.test_labels().sum() == 151 + 61
    with pytest.raises(KeyError):
        load_channel("nope", synth_dir)


@pytest.mark.parametrize("name", DETECTORS)
def test_detectors_score_shape_and_finite(synth_dir, name):
    if name == "forecast-lstm":
        pytest.importorskip("torch")
    ch = load_channel("X-1", synth_dir)
    det = make_detector(name).fit(ch.train_values, ch.train_cmds)
    s = det.score(ch.test_values, ch.test_cmds)
    assert s.shape == ch.test_values.shape and np.isfinite(s).all() and (s >= 0).all()


def test_scores_are_causal(synth_dir):
    ch = load_channel("X-2", synth_dir)
    det = make_detector("forecast-ridge").fit(ch.train_values, ch.train_cmds)
    full = det.score(ch.test_values, ch.test_cmds)
    cut = det.score(ch.test_values[:1500], ch.test_cmds[:1500])
    assert np.allclose(full[:1500], cut)


def test_train_evaluate_roundtrip(synth_dir, tmp_path):
    bundle, val, per_channel = train("forecast-ridge", synth_dir, log=lambda *a: None)
    assert set(per_channel) == {"X-1", "X-2", "X-3"}
    assert val["val_alarm_rate"] < 0.05
    path = bundle.save(tmp_path / "b.joblib")
    again = Bundle.load(path)
    rep = evaluate(again, synth_dir)
    assert rep["event"]["recall"] >= 0.5  # the level shift is easy
    assert rep["event"]["tp"] + rep["event"]["fn"] == 6


def test_training_is_deterministic(synth_dir):
    _a, va, _ = train("forecast-ridge", synth_dir, seed=3, log=lambda *a: None)
    _b, vb, _ = train("forecast-ridge", synth_dir, seed=3, log=lambda *a: None)
    assert va["val_injected_f1"] == vb["val_injected_f1"]
    assert va["val_alarm_rate"] == vb["val_alarm_rate"]


def test_lstm_detector_roundtrip(synth_dir, tmp_path):
    pytest.importorskip("torch")
    import joblib

    ch = load_channel("X-1", synth_dir)
    det = make_detector("forecast-lstm")
    det.epochs = 3
    det.fit(ch.train_values, ch.train_cmds)
    s = det.score(ch.test_values, ch.test_cmds)
    assert s.shape == ch.test_values.shape and np.isfinite(s).all()
    joblib.dump(det, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    assert np.allclose(again.score(ch.test_values, ch.test_cmds), s, atol=1e-5)
