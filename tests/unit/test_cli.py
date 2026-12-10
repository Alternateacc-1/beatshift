import hashlib
import json
from functools import partial

import mlflow
import pytest
from toy import COLUMNS, CONFIG, toy_features

import ecg.__main__ as cli
import ecg.tracking as tracking
from ecg.features import feature_settings_hash


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    """A data folder with its own manifest, a config that expects it, and a tmp MLflow store."""
    monkeypatch.setenv("ECG_DATA_DIR", str(tmp_path))
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b'{"mitdb/100.dat": "abc"}\n')
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    config = CONFIG.model_copy(
        update={"data": CONFIG.data.model_copy(update={"manifest_hash": digest})}
    )
    monkeypatch.setattr(cli, "start_run", partial(tracking.start_run, store_dir=tmp_path))
    monkeypatch.setattr(cli, "feature_columns", lambda *args: COLUMNS)
    return tmp_path, config


def test_gbm_cv_run_logs_scores_and_writes_oof(tmp_data):
    tmp_path, config = tmp_data
    pooled = cli.gbm_cv_run(
        config, toy_features(), "offline", "offline", "smoke", {"evaluation": "x"}, "gbm_smoke"
    )

    run_id = pooled["mlflow_run_id"].iloc[0]
    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["feature_settings_hash"] == feature_settings_hash(config)
    assert run.data.metrics["macro_f1_mean"] == pytest.approx(pooled.loc["mean", "macro_f1"])
    assert "evaluation_mean" not in run.data.metrics  # label columns are never logged
    assert (tmp_path / "processed" / "oof" / "gbm_smoke.parquet").exists()
    assert list(pooled.columns[:3]) == ["evaluation", "n_features", "mlflow_run_id"]


def test_load_features_refuses_stale_features(tmp_data):
    tmp_path, config = tmp_data
    path, provenance_path = cli.features_paths(config)
    path.parent.mkdir(parents=True)
    features = toy_features().assign(split="DS1")
    features.to_parquet(path, index=False)
    good = {**cli.feature_provenance(config), "n_beats": len(features)}

    provenance_path.write_text(json.dumps(good), encoding="utf-8")
    assert len(cli.load_features(config)) == len(features)

    stale = {**good, "feature_settings_hash": "000000000000"}
    provenance_path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="rerun"):
        cli.load_features(config)
