import hashlib
import re

import mlflow
import pytest

import ecg.tracking as tracking
from ecg.config import config_hash, load_config
from ecg.tracking import EXPERIMENT, check_manifest, git_commit, manifest_hash, start_run


def config_with_data_dir(tmp_path, expected_hash):
    """Default config, pointed at tmp_path, expecting the given manifest hash."""
    config = load_config()
    data = config.data.model_copy(update={"dir": tmp_path, "manifest_hash": expected_hash})
    return config.model_copy(update={"data": data})


def write_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_bytes(b'{\n "mitdb/100.dat": "abc"\n}\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def test_manifest_hash_is_sha256_of_file_bytes(tmp_path):
    expected = write_manifest(tmp_path)
    assert manifest_hash(tmp_path / "manifest.json") == expected


def test_check_manifest_raises_on_mismatch(tmp_path, monkeypatch):
    monkeypatch.delenv("ECG_DATA_DIR", raising=False)
    write_manifest(tmp_path)
    with pytest.raises(ValueError, match="manifest hash"):
        check_manifest(config_with_data_dir(tmp_path, "000000000000"))


def test_check_manifest_passes_when_hash_matches(tmp_path, monkeypatch):
    monkeypatch.delenv("ECG_DATA_DIR", raising=False)
    expected = write_manifest(tmp_path)
    assert check_manifest(config_with_data_dir(tmp_path, expected)) == expected


def test_git_commit_looks_like_a_hash():
    assert re.match(r"^[0-9a-f]{40}(-dirty)?$", git_commit())


def test_start_run_logs_hashes_to_a_local_store(tmp_path, monkeypatch):
    monkeypatch.delenv("ECG_DATA_DIR", raising=False)
    expected = write_manifest(tmp_path)
    config = config_with_data_dir(tmp_path, expected)
    store = tmp_path / "store"
    store.mkdir()

    with start_run(config, "unit-test", store_dir=store) as run:
        mlflow.log_metric("macro_f1", 0.5)
    params = mlflow.get_run(run.info.run_id).data.params

    assert params["manifest_hash"] == expected
    assert params["config_hash"] == config_hash(config)
    assert (store / "mlflow.db").exists()
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    assert experiment.artifact_location == (store / "mlartifacts").as_uri()


def test_start_run_refuses_wrong_data(tmp_path, monkeypatch):
    monkeypatch.delenv("ECG_DATA_DIR", raising=False)
    write_manifest(tmp_path)
    with pytest.raises(ValueError):
        start_run(config_with_data_dir(tmp_path, "000000000000"), "x", store_dir=tmp_path)
    assert mlflow.active_run() is None


def test_failed_git_call_leaves_no_run_open(tmp_path, monkeypatch):
    monkeypatch.delenv("ECG_DATA_DIR", raising=False)
    config = config_with_data_dir(tmp_path, write_manifest(tmp_path))

    def broken_git():
        raise RuntimeError("git not found")

    monkeypatch.setattr(tracking, "git_commit", broken_git)
    with pytest.raises(RuntimeError):
        start_run(config, "x", store_dir=tmp_path)
    assert mlflow.active_run() is None
