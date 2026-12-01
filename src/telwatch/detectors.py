"""Per-channel detectors. Each one turns a telemetry stream into a non-negative error score.

All detectors share one interface: ``fit(values, cmds)`` on nominal data and
``score(values, cmds)`` returning an array the same length as ``values``. A larger score means
the sample is less like nominal behaviour. Scores are causal: score[t] only uses data up to t.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .features import forecast_features, window_features


def ewma(x: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty(len(x), dtype=float)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


class EwmaBaseline:
    """Residual against an exponentially weighted moving average. The floor every model must beat."""

    name = "ewma"

    def __init__(self, span: int = 20):
        self.span = span

    def _resid(self, values: np.ndarray) -> np.ndarray:
        level = ewma(values, self.span)
        prev = np.concatenate([[values[0]], level[:-1]])
        return np.abs(values - prev)

    def fit(self, values, cmds=None):
        return self

    def score(self, values, cmds=None):
        return self._resid(values)


class IsolationForestDetector:
    """Isolation forest over trailing-window shape descriptors (no commands, no forecasting)."""

    name = "iforest"

    def __init__(self, window: int = 32, n_estimators: int = 200, seed: int = 0):
        self.window = window
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed)

    def fit(self, values, cmds=None):
        self.model.fit(window_features(values, self.window))
        return self

    def score(self, values, cmds=None):
        s = -self.model.score_samples(window_features(values, self.window))
        return s


class ForecastDetector:
    """Predict the next value from recent history and commands; the absolute error is the score.

    This is the approach of Hundman et al. (2018), with a gradient-boosted or linear forecaster in
    place of their LSTM so that a whole benchmark trains in minutes on a laptop CPU.
    """

    def __init__(
        self, kind: str = "ridge", lags: int = 24, cmd_window: int = 10, horizon: int = 10, seed: int = 0
    ):
        if kind not in {"ridge", "hgb", "mlp"}:
            raise ValueError(kind)
        self.kind = kind
        self.name = f"forecast-{kind}"
        self.lags = lags
        self.cmd_window = cmd_window
        self.horizon = horizon
        self.seed = seed
        self.scaler = StandardScaler()
        if kind == "ridge":
            self.model = Ridge(alpha=1.0)
        elif kind == "mlp":
            self.model = MLPRegressor(
                hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, n_iter_no_change=8,
                max_iter=60, random_state=seed,
            )
        else:
            self.model = HistGradientBoostingRegressor(
                max_iter=120, learning_rate=0.08, max_leaf_nodes=24, random_state=seed
            )

    def _x(self, values, cmds):
        return forecast_features(values, cmds, self.lags, self.cmd_window, self.horizon)

    def fit(self, values, cmds=None):
        x = self._x(values, cmds)
        y = values
        self.scaler.fit(x)
        self.model.fit(self.scaler.transform(x), y)
        return self

    def predict(self, values, cmds=None):
        return self.model.predict(self.scaler.transform(self._x(values, cmds)))

    def score(self, values, cmds=None):
        err = np.abs(values - self.predict(values, cmds))
        err[: self.lags + self.horizon] = 0.0  # warm-up rows carry padded history
        return err


class LstmForecastDetector:
    """LSTM forecaster, as in Hundman et al. (2018): the last ``lags`` values go through an LSTM,
    its final state is joined with the command features and window statistics, and a small
    feed-forward head predicts the value ``horizon`` steps past the end of the window.

    Needs PyTorch (``pip install "telwatch[torch]"``). Trained on CPU with fixed seeds.
    """

    name = "forecast-lstm"

    def __init__(self, lags: int = 24, cmd_window: int = 10, horizon: int = 10, hidden: int = 32,
                 epochs: int = 25, seed: int = 0):
        self.lags, self.cmd_window, self.horizon = lags, cmd_window, horizon
        self.hidden, self.epochs, self.seed = hidden, epochs, seed
        self.net = None

    def _prep(self, values, cmds):
        x = forecast_features(values, cmds, self.lags, self.cmd_window, self.horizon)
        return x[:, : self.lags], x[:, self.lags :]

    def __getstate__(self):
        state = dict(self.__dict__)
        net = state.pop("net")
        state["net_state"] = None if net is None else {k: v.numpy() for k, v in net.state_dict().items()}
        state["n_extra"] = None if net is None else self.ex_mu.shape[0]
        return state

    def __setstate__(self, state):
        import torch

        net_state, n_extra = state.pop("net_state"), state.pop("n_extra")
        self.__dict__.update(state)
        self.net = None
        if net_state is not None:
            self.net = self._build(n_extra)
            self.net.load_state_dict({k: torch.tensor(v) for k, v in net_state.items()})
            self.net.eval()

    def _build(self, n_extra):
        import torch
        from torch import nn

        hidden = self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(1, hidden, batch_first=True)
                self.head = nn.Sequential(nn.Linear(hidden + n_extra, 64), nn.ReLU(), nn.Linear(64, 1))

            def forward(self, seq, extra):
                _, (h, _) = self.lstm(seq.unsqueeze(-1))
                return self.head(torch.cat([h[-1], extra], dim=1)).squeeze(-1)

        return Net()

    def fit(self, values, cmds=None):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        seq, extra = self._prep(values, cmds)
        self.seq_mu, self.seq_sd = float(seq.mean()), float(seq.std() + 1e-6)
        self.ex_mu, self.ex_sd = extra.mean(0), extra.std(0) + 1e-6
        y = (values - self.seq_mu) / self.seq_sd
        s = torch.tensor((seq - self.seq_mu) / self.seq_sd, dtype=torch.float32)
        e = torch.tensor((extra - self.ex_mu) / self.ex_sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.float32)
        self.net = self._build(extra.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(self.seed)
        n = len(t)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, 128):
                idx = perm[i : i + 128]
                opt.zero_grad()
                loss = torch.nn.functional.smooth_l1_loss(self.net(s[idx], e[idx]), t[idx])
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, values, cmds=None):
        import torch

        torch.set_num_threads(1)
        seq, extra = self._prep(values, cmds)
        s = torch.tensor((seq - self.seq_mu) / self.seq_sd, dtype=torch.float32)
        e = torch.tensor((extra - self.ex_mu) / self.ex_sd, dtype=torch.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(s), 4096):
                out.append(self.net(s[i : i + 4096], e[i : i + 4096]).numpy())
        return np.concatenate(out) * self.seq_sd + self.seq_mu

    def score(self, values, cmds=None):
        err = np.abs(values - self.predict(values, cmds))
        err[: self.lags + self.horizon] = 0.0
        return err


class AgreementEnsemble:
    """Geometric mean of scale-normalised scores from several detectors.

    A sample scores high only when every member finds it unusual, which suppresses the false
    alarms that any single member raises on its own. Each member's score is divided by its 99th
    percentile on the nominal fitting data so the scales are comparable.
    """

    def __init__(self, members, name="ensemble"):
        self.members = members
        self.name = name
        self.scales_: list[float] = []

    def fit(self, values, cmds=None):
        self.scales_ = []
        for m in self.members:
            m.fit(values, cmds)
            self.scales_.append(float(np.percentile(m.score(values, cmds), 99)) + 1e-9)
        return self

    def score(self, values, cmds=None):
        logs = [np.log(m.score(values, cmds) / sc + 1e-3) for m, sc in zip(self.members, self.scales_)]
        return np.exp(np.mean(logs, axis=0))


def make_detector(name: str, seed: int = 0):
    if name == "ewma":
        return EwmaBaseline()
    if name == "iforest":
        return IsolationForestDetector(seed=seed)
    if name == "forecast-lstm":
        return LstmForecastDetector(seed=seed)
    if name == "ensemble":
        return AgreementEnsemble([EwmaBaseline(), ForecastDetector("ridge", seed=seed)])
    if name == "ensemble-hgb":
        return AgreementEnsemble(
            [EwmaBaseline(), ForecastDetector("ridge", seed=seed), ForecastDetector("hgb", seed=seed)],
            name="ensemble-hgb",
        )
    if name.startswith("forecast-"):
        # "forecast-ridge" or "forecast-ridge-h20" (horizon in steps)
        parts = name.split("-")
        horizon = int(parts[2][1:]) if len(parts) > 2 else 10
        return ForecastDetector(parts[1], horizon=horizon, seed=seed)
    raise ValueError(f"unknown detector {name!r}")


DETECTORS = ["ewma", "iforest", "forecast-ridge", "forecast-hgb", "forecast-mlp", "forecast-lstm", "ensemble", "ensemble-hgb"]


def available_detectors() -> list[str]:
    """Detectors that can run here. The LSTM needs PyTorch, which is an optional install."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return [d for d in DETECTORS if d != "forecast-lstm"]
    return list(DETECTORS)
