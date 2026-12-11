"""The code the API shares with the frozen evaluation has not changed since it was frozen.

Needs the full git history (CI checks out with fetch-depth: 0).
"""

import subprocess

import pytest

from ecg.config import REPO_ROOT
from ecg.final_eval import FROZEN_MODEL_COMMIT, FROZEN_MODULES

# The commit at which the final evaluation ran. eval_features.py and rpeaks.py define the
# detected-peak path the API serves; conformal.py holds the set rule the API copies.
FINAL_EVAL_COMMIT = "9d083c0"
SERVED_SINCE_FINAL_EVAL = ["src/ecg/eval_features.py", "src/ecg/rpeaks.py", "src/ecg/conformal.py"]


def unchanged_since(commit: str, paths: list[str]) -> bool:
    """True if the working tree matches `commit` for these paths (uncommitted edits count)."""
    known = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=REPO_ROOT, capture_output=True
    )
    if known.returncode:
        pytest.fail(f"commit {commit} is missing; this test needs the full git history")
    diff = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", *paths], cwd=REPO_ROOT, capture_output=True
    )
    return diff.returncode == 0


def test_served_path_unchanged_since_the_final_evaluation():
    assert unchanged_since(FINAL_EVAL_COMMIT, SERVED_SINCE_FINAL_EVAL)


def test_frozen_modules_unchanged_since_the_model_freeze():
    assert unchanged_since(FROZEN_MODEL_COMMIT, FROZEN_MODULES)
