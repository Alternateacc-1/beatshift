from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ecg.config import (
    DEFAULT_CONFIG_PATH,
    REPO_ROOT,
    config_hash,
    load_config,
    resolve_data_dir,
)


def write_yaml(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def default_raw() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_default_config_loads_with_planned_window():
    config = load_config()
    # 90 + 162 samples at 360 Hz is the 0.25 s / 0.45 s window from the brief.
    assert config.signal.fs == 360
    assert config.signal.window_before + config.signal.window_after == 252


def test_hash_is_stable_and_short():
    assert config_hash(load_config()) == config_hash(load_config())
    assert len(config_hash(load_config())) == 12


def test_hash_ignores_key_order(tmp_path):
    raw = default_raw()
    reordered = dict(reversed(list(raw.items())))
    assert config_hash(load_config(write_yaml(tmp_path, reordered))) == config_hash(load_config())


def test_hash_changes_when_a_value_changes(tmp_path):
    raw = default_raw()
    raw["signal"]["window_after"] = 180
    assert config_hash(load_config(write_yaml(tmp_path, raw))) != config_hash(load_config())


def test_unknown_key_is_rejected(tmp_path):
    raw = default_raw()
    raw["signal"]["windw_after"] = 162  # typo on purpose
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, raw))


def test_relative_data_dir_is_under_repo_root(monkeypatch):
    monkeypatch.delenv("ECG_DATA_DIR", raising=False)
    assert resolve_data_dir(load_config()) == REPO_ROOT / "data"


def test_env_variable_overrides_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("ECG_DATA_DIR", str(tmp_path))
    assert resolve_data_dir(load_config()) == tmp_path
