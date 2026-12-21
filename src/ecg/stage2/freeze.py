"""Freeze the v2 ensembles before the SVDB registration: temperatures, cut-offs and file hashes.

Each temperature is fitted on the ensemble's own pooled DS1 out-of-fold logits, as in v1.
The record of every member file's SHA-256 lets the SVDB run refuse a changed model.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg.calibrate import fit_temperature
from ecg.cv import LOGIT_COLUMNS
from ecg.data.download import sha256_of
from ecg.models.gbm import encode

V2_ENSEMBLES = {
    "gbm_causal_rr2": ("gbm", "causal"),
    "gbm_offline_rr2": ("gbm", "offline"),
    "cnn_causal_rr2": ("cnn", "causal"),
    "cnn_causal_train2": ("cnn", "causal"),
    "cnn_causal_train2_rr2": ("cnn", "causal"),
}


def member_files(model_dir: Path, model: str) -> list[Path]:
    """The saved members of one ensemble (and the GBM's provenance files), sorted."""
    patterns = ["*.txt", "*.json"] if model == "gbm" else ["*.pt"]
    return sorted(p for pattern in patterns for p in model_dir.glob(pattern))


def member_provenance(path: Path, model: str) -> dict:
    if model == "gbm":
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return torch.load(path, map_location="cpu", weights_only=True)["provenance"]


def freeze_ensemble(name: str, model_dir: Path, oof: pd.DataFrame, n_members: int) -> dict:
    """Temperature, per-member cut-offs and file hashes of one v2 ensemble."""
    model, pipeline = V2_ENSEMBLES[name]
    files = member_files(model_dir, model)
    members = [p for p in files if p.suffix in (".txt", ".pt")]
    if len(members) != n_members:
        raise RuntimeError(f"{name}: expected {n_members} members, found {len(members)}")
    cutoffs = {}
    for path in members:
        about = member_provenance(path, model)
        if about.get("pipeline") != pipeline:
            raise RuntimeError(f"{path} was trained for another pipeline")
        cutoffs[path.stem] = about.get("rr_cutoff")
    logits = oof[LOGIT_COLUMNS].to_numpy()
    if not np.isfinite(logits).all():
        raise RuntimeError(f"{name}: out-of-fold logits are not all finite")
    return {
        "model": model,
        "pipeline": pipeline,
        "temperature": fit_temperature(logits, encode(oof["aami_class"])),
        "rr_cutoffs": cutoffs,
        "sha256": {p.name: sha256_of(p) for p in files},
    }
