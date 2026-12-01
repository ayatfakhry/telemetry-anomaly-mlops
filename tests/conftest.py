import numpy as np
import pandas as pd
import pytest


def _frame(values, cmds):
    df = pd.DataFrame({"timestep": np.arange(len(values)), "value": values})
    for j in range(cmds.shape[1]):
        df[f"cmd_{j}"] = cmds[:, j]
    return df


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    """A tiny benchmark in the same on-disk layout as SMAP/MSL, with known injected faults."""
    root = tmp_path_factory.mktemp("synth")
    (root / "train").mkdir()
    (root / "test").mkdir()
    np.random.default_rng(7)
    rows = []
    for k, cid in enumerate(["X-1", "X-2", "X-3"]):
        def make(n, seed, k=k):
            r = np.random.default_rng(seed)
            t = np.arange(n)
            cmds = np.zeros((n, 3))
            cmds[r.integers(0, n, 12), r.integers(0, 3, 12)] = 1.0
            v = 0.5 * np.sin(2 * np.pi * t / (90 + 10 * k)) + 0.02 * r.normal(size=n)
            return v, cmds

        tr_v, tr_c = make(2000, 100 + k)
        te_v, te_c = make(3000, 200 + k)
        seqs = [[1200, 1350], [2200, 2260]]
        te_v[1200:1351] += 1.2
        te_v[2200:2261] = te_v[2200]
        _frame(np.clip(tr_v, -1, 1), tr_c).to_parquet(root / "train" / f"{cid}.parquet")
        _frame(np.clip(te_v, -1, 1), te_c).to_parquet(root / "test" / f"{cid}.parquet")
        rows.append(f'{cid},SMAP,"{seqs}","[contextual, point]",3000')
    (root / "labeled_anomalies.csv").write_text(
        "chan_id,spacecraft,anomaly_sequences,class,num_values\n" + "\n".join(rows) + "\n"
    )
    return root
