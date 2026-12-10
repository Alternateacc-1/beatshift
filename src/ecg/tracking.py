"""Log runs to a local MLflow store inside the repo, tagged with the data, config and code used.

The store is a SQLite file (mlflow.db) plus an artifact folder (mlartifacts/), both at the
repo root and both git-ignored. Every run records the data manifest hash, the config hash
and the git commit, and refuses to start if the data differs from the manifest in the config.
"""

import subprocess
from pathlib import Path

import mlflow

from ecg.config import REPO_ROOT, Config, config_hash, resolve_data_dir
from ecg.data.download import sha256_of

EXPERIMENT = "ecg-arrhythmia"


def manifest_hash(manifest_path: Path) -> str:
    """First 12 hex characters of the SHA-256 of the manifest file's bytes."""
    return sha256_of(manifest_path)[:12]


def check_manifest(config: Config) -> str:
    """Return the data manifest hash, raising if it differs from the one in the config."""
    actual = manifest_hash(resolve_data_dir(config) / "manifest.json")
    if actual != config.data.manifest_hash:
        raise ValueError(
            f"data manifest hash is {actual}, config expects {config.data.manifest_hash}; "
            "the downloaded data changed"
        )
    return actual


# Only changes here make a run's code differ from its commit; results/ files do not.
CODE_PATHS = ["src", "configs", "pyproject.toml", "uv.lock"]


def git_commit() -> str:
    """Current commit hash, with '-dirty' appended if tracked code or config has changes."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return commit + ("-dirty" if status.strip() else "")


def start_run(config: Config, run_name: str, store_dir: Path = REPO_ROOT) -> mlflow.ActiveRun:
    """Start an MLflow run with the manifest hash, config hash and git commit attached."""
    # Everything that can fail is worked out before the run starts, so no run is left open.
    params = {
        "manifest_hash": check_manifest(config),
        "config_hash": config_hash(config),
        "git_commit": git_commit(),
    }
    mlflow.set_tracking_uri(f"sqlite:///{(store_dir / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(store_dir / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    run = mlflow.start_run(run_name=run_name)
    mlflow.log_params(params)
    return run
