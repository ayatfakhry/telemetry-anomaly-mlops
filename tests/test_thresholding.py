import numpy as np

from telwatch.thresholding import ThresholdConfig, detect, find_epsilon


def test_quiet_noise_raises_little():
    rng = np.random.default_rng(1)
    e = np.abs(rng.normal(size=4000))
    _, _, runs = detect(e)
    assert len(runs) <= 2


def test_finds_a_burst():
    rng = np.random.default_rng(2)
    e = np.abs(rng.normal(0, 0.1, 3000))
    e[1500:1540] += 3.0
    _, _, runs = detect(e)
    assert any(s <= 1540 and t >= 1500 for s, t in runs)


def test_threshold_is_causal():
    """Changing the future must not change thresholds already issued for earlier blocks."""
    rng = np.random.default_rng(3)
    e = np.abs(rng.normal(0, 0.1, 2000))
    cfg = ThresholdConfig(block=250)
    _, thr_a, _ = detect(e, cfg)
    e2 = e.copy()
    e2[1500:] += 5
    _, thr_b, _ = detect(e2, cfg)
    assert np.allclose(thr_a[:1250], thr_b[:1250], equal_nan=True)


def test_constant_errors_never_flag():
    assert find_epsilon(np.zeros(100), ThresholdConfig()) == float("inf")
    assert detect(np.zeros(500))[2] == []
