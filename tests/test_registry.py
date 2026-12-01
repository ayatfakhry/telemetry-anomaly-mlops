from telwatch import registry
from telwatch.pipeline import train


def test_gate_promotes_rejects_and_exports(synth_dir, tmp_path):
    root = tmp_path / "mlruns"
    quiet = lambda *a: None
    b1, v1, p1 = train("ewma", synth_dir, log=quiet)
    _, ver1 = registry.log_and_register(b1, v1, p1, root=root)
    d1 = registry.promote(ver1, root=root)
    assert d1.promoted and d1.champion_before is None

    # the same model again cannot beat itself by the required margin
    b2, v2, p2 = train("ewma", synth_dir, log=quiet)
    _, ver2 = registry.log_and_register(b2, v2, p2, root=root)
    d2 = registry.promote(ver2, root=root)
    assert not d2.promoted and d2.champion_before == ver1

    rows = registry.list_versions(root)
    assert [r["champion"] for r in rows] == [True, False]
    assert rows[1]["gate"] == "rejected"

    out = registry.export_champion(tmp_path / "champ", root=root)
    assert (out / "bundle.joblib").exists()
    assert registry.client(root).get_model_version(registry.MODEL_NAME, str(ver1)).run_id
