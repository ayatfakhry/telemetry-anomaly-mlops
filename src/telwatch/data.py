"""Loading the NASA SMAP / MSL telemetry benchmark (Hundman et al., KDD 2018).

Each channel has a ``value`` column (one telemetry stream, scaled to [-1, 1]) and a set of
one-hot spacecraft command columns. The training split is nominal; the test split holds the
labelled anomaly sequences listed in ``labeled_anomalies.csv``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path("data")


@dataclass
class Channel:
    chan_id: str
    spacecraft: str
    train_values: np.ndarray
    train_cmds: np.ndarray
    test_values: np.ndarray
    test_cmds: np.ndarray
    anomalies: list[tuple[int, int]]  # inclusive start, inclusive end, test-split indices
    classes: list[str]

    @property
    def n_cmds(self) -> int:
        return self.train_cmds.shape[1]

    def test_labels(self) -> np.ndarray:
        y = np.zeros(len(self.test_values), dtype=bool)
        for a, b in self.anomalies:
            y[a : b + 1] = True
        return y


def _split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cmd_cols = [c for c in df.columns if c.startswith("cmd_")]
    return df["value"].to_numpy(dtype=float), df[cmd_cols].to_numpy(dtype=float)


def load_labels(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    labels = pd.read_csv(Path(data_dir) / "labeled_anomalies.csv")
    labels["anomaly_sequences"] = labels["anomaly_sequences"].map(ast.literal_eval)
    labels["class"] = labels["class"].map(lambda v: [x.strip() for x in v.strip("[]").split(",")])
    return labels


def list_channels(data_dir: Path = DEFAULT_DATA_DIR) -> list[str]:
    return list(dict.fromkeys(load_labels(data_dir)["chan_id"]))


def load_channel(chan_id: str, data_dir: Path = DEFAULT_DATA_DIR) -> Channel:
    data_dir = Path(data_dir)
    labels = load_labels(data_dir)
    row = labels[labels["chan_id"] == chan_id]
    if row.empty:
        raise KeyError(f"unknown channel {chan_id!r}")
    row = row.iloc[0]
    tr_v, tr_c = _split(pd.read_parquet(data_dir / "train" / f"{chan_id}.parquet"))
    te_v, te_c = _split(pd.read_parquet(data_dir / "test" / f"{chan_id}.parquet"))
    seqs = sorted((int(a), int(b)) for a, b in row["anomaly_sequences"])
    return Channel(chan_id, row["spacecraft"], tr_v, tr_c, te_v, te_c, seqs, list(row["class"]))
