"""Load and validate the project config.

All tunable numbers live in configs/default.yaml. This module reads that file,
checks it with pydantic, and gives each config a short hash. The hash is logged
with every run, so any result can be traced back to the exact settings behind it.
"""

import hashlib
import json
import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
RESULTS_DIR = REPO_ROOT / "results"
MODELS_DIR = REPO_ROOT / "models"  # git-ignored; pinned by SHA-256 at the freeze


class _Section(BaseModel):
    # Unknown keys are an error, so a typo in the YAML fails loudly instead of
    # being silently ignored. Frozen, so nothing can change the config mid-run.
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Section):
    dir: Path
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{12}$")


class SignalConfig(_Section):
    fs: int = Field(gt=0)
    window_before: int = Field(gt=0)
    window_after: int = Field(gt=0)
    bandpass_low_hz: float = Field(gt=0)
    bandpass_high_hz: float = Field(gt=0)
    filter_order: int = Field(gt=0)
    peak_snap_ms: float = Field(ge=0)
    shift_margin: int = Field(ge=0)


class MorphologyConfig(_Section):
    qrs_half_width_ms: float = Field(gt=0)
    qrs_slope_fraction: float = Field(gt=0, lt=1)
    t_wave_start_ms: float = Field(gt=0)
    downsample_points: int = Field(gt=0)


class CausalConfig(_Section):
    rr_local_beats: int = Field(gt=0)
    scale_window_s: float = Field(gt=0)
    filter_settle_s: float = Field(ge=0)
    min_history_s: float = Field(ge=0)


class CVConfig(_Section):
    n_folds: int = Field(ge=2)
    fold_seed: int
    seeds: list[int]


class GBMConfig(_Section):
    num_leaves: int = Field(gt=1)
    min_child_samples: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    max_rounds: int = Field(gt=0)
    stopping_rounds: int = Field(gt=0)
    bagging_fraction: float = Field(gt=0, le=1)
    bagging_freq: int = Field(ge=0)
    feature_fraction: float = Field(gt=0, le=1)
    num_threads: int = Field(gt=0)


class LeakyConfig(_Section):
    test_fraction: float = Field(gt=0, lt=1)
    stop_fraction: float = Field(gt=0, lt=1)


class CNNConfig(_Section):
    device: str = Field(pattern=r"^(cuda|cpu)$")
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    augment: bool
    amplitude_range: tuple[float, float]
    snr_db_range: tuple[float, float]
    wander_hz_range: tuple[float, float]
    wander_max_fraction: float = Field(ge=0)


class EvaluationConfig(_Section):
    ece_bins: int = Field(gt=0)
    bootstrap_resamples: int = Field(gt=0)
    bootstrap_seed: int
    interval_level: float = Field(gt=0, lt=1)
    h2_max_width: float = Field(gt=0)


class ConformalConfig(_Section):
    alpha: float = Field(gt=0, lt=1)


class OODConfig(_Section):
    lower_percentile: float = Field(ge=0, le=100)
    upper_percentile: float = Field(ge=0, le=100)
    record_percentile: float = Field(ge=0, le=100)


class Config(_Section):
    data: DataConfig
    signal: SignalConfig
    morphology: MorphologyConfig
    causal: CausalConfig
    cv: CVConfig
    gbm: GBMConfig
    leaky: LeakyConfig
    cnn: CNNConfig
    evaluation: EvaluationConfig
    conformal: ConformalConfig
    ood: OODConfig


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read a YAML config file and validate it."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)


def config_hash(config: Config) -> str:
    """Return a short hash of the config contents.

    Keys are sorted before hashing, so reordering the YAML file does not change
    the hash, but changing any value does.
    """
    text = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def resolve_data_dir(config: Config) -> Path:
    """Return the data folder as an absolute path.

    The ECG_DATA_DIR environment variable wins if it is set. A relative path
    is taken relative to the repo root, not the current working directory, so
    commands behave the same wherever they are started from.
    """
    from_env = os.environ.get("ECG_DATA_DIR")
    path = Path(from_env) if from_env else config.data.dir
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path
