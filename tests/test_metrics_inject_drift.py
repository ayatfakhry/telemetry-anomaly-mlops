import numpy as np

from telwatch.drift import DriftReference, drift_report, psi
from telwatch.inject import inject
from telwatch.metrics import event_counts, point_adjusted_counts, point_counts


def test_event_counts():
    c = event_counts([(10, 20), (100, 105)], [(15, 30), (200, 210)])
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)
    assert round(c.f1, 3) == 0.5


def test_point_adjusted_is_never_below_point():
    labels = np.zeros(100, dtype=bool)
    labels[40:80] = True
    pred = [(45, 47)]
    assert point_adjusted_counts(pred, labels).recall == 1.0
    assert point_counts(pred, labels).recall < 0.1


def test_inject_is_seeded_and_changes_only_events():
    x = np.sin(np.linspace(0, 20, 800))
    a, ev_a = inject(x, seed=5)
    b, ev_b = inject(x, seed=5)
    assert np.array_equal(a, b) and ev_a == ev_b and ev_a
    mask = np.zeros(len(x), dtype=bool)
    for s, e, _ in ev_a:
        mask[s : e + 1] = True
    assert np.array_equal(a[~mask], x[~mask])


def test_psi_flags_a_shift_and_not_a_resample():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, 5000)
    ref = DriftReference.fit(train)
    assert psi(ref, rng.normal(0, 1, 1000)) < 0.1
    rep = drift_report(ref, rng.normal(1.5, 1, 1000))
    assert rep["status"] == "alarm" and rep["ks_pvalue"] < 0.01
