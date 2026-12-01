import numpy as np

from telwatch.features import forecast_features, lag_matrix, window_features


def test_lag_matrix_alignment():
    x = np.arange(10.0)
    m = lag_matrix(x, lags=3, delay=1)
    assert m[5].tolist() == [2, 3, 4]
    m = lag_matrix(x, lags=3, delay=4)
    assert m[8].tolist() == [2, 3, 4]  # ends at x[t-4]


def test_forecast_features_do_not_see_the_present_or_future():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    cmds = np.zeros((200, 2))
    base = forecast_features(x, cmds, lags=8, horizon=5)
    y = x.copy()
    y[100:] += 50.0  # change values from t=100 onward
    changed = forecast_features(y, cmds, lags=8, horizon=5)
    # rows up to t=100+4 depend only on values before 100
    assert np.allclose(base[:105], changed[:105])
    assert not np.allclose(base[110], changed[110])


def test_window_features_shape():
    f = window_features(np.linspace(0, 1, 50), window=10)
    assert f.shape == (50, 8) and np.isfinite(f).all()
