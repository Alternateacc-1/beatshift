"""Temperature scaling, expected calibration error and the ensemble rule.

One temperature T per model type and pipeline is fitted on the pooled single-model DS1
out-of-fold logits (all 3 seeds). At prediction time each ensemble member's logits are
divided by T and passed through softmax, and the member probabilities are averaged.
T is never applied to the averaged output.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from ecg.cv import LOGIT_COLUMNS, PROB_COLUMNS
from ecg.models.gbm import CLASS_NAMES

BEAT_KEYS = ["record", "sample", "aami_class"]

# T is searched between exp(-3) ~ 0.05 and exp(3) ~ 20.
LOG_T_BOUNDS = (-3.0, 3.0)


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood of the true classes after dividing logits by T."""
    log_p = log_softmax(logits / temperature, axis=1)
    return float(-log_p[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """The T that minimises the NLL of softmax(logits / T); argmax predictions are unchanged."""
    result = minimize_scalar(
        lambda log_t: nll(logits, y, np.exp(log_t)), bounds=LOG_T_BOUNDS, method="bounded"
    )
    temperature = float(np.exp(result.x))
    if np.isclose(np.log(temperature), LOG_T_BOUNDS, atol=1e-3).any():
        raise ValueError(f"fitted temperature {temperature:.3f} is at the search limit")
    return temperature


def reliability_table(proba: np.ndarray, y: np.ndarray, n_bins: int) -> dict:
    """Per confidence bin: number of beats, mean confidence and accuracy (empty bins NaN)."""
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    # Bin edges 0, 1/n_bins, ..., 1; a confidence of exactly 1 goes in the last bin.
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    count = np.bincount(bins, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        mean_conf = np.bincount(bins, weights=confidence, minlength=n_bins) / count
        accuracy = np.bincount(bins, weights=correct, minlength=n_bins) / count
    return {"count": count, "confidence": mean_conf, "accuracy": accuracy}


def ece(proba: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    """Expected calibration error: bin-size-weighted mean |accuracy - confidence|."""
    table = reliability_table(proba, y, n_bins)
    used = table["count"] > 0
    gap = np.abs(table["accuracy"][used] - table["confidence"][used])
    return float((table["count"][used] * gap).sum() / table["count"].sum())


def ensemble_proba(member_logits: np.ndarray, temperature: float) -> np.ndarray:
    """Average of the members' softmax(logits / T); member_logits is (members, beats, 4)."""
    return softmax(member_logits / temperature, axis=2).mean(axis=0)


def seed_member_logits(oof: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The beats (in record, sample order) and each seed's logits for them: (seeds, beats, 4)."""
    parts = [part.sort_values(["record", "sample"]) for _, part in oof.groupby("seed")]
    beats = parts[0][BEAT_KEYS].reset_index(drop=True)
    for part in parts[1:]:
        if not part[BEAT_KEYS].reset_index(drop=True).equals(beats):
            raise ValueError("seeds do not cover the same beats")
    return beats, np.stack([part[LOGIT_COLUMNS].to_numpy() for part in parts])


def seed_averaged_predictions(oof: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """Per beat, the ensemble rule over the seeds' OOF models, and its argmax class."""
    beats, member_logits = seed_member_logits(oof)
    proba = ensemble_proba(member_logits, temperature)
    out = beats.copy()
    out[PROB_COLUMNS] = proba
    out["pred"] = CLASS_NAMES[proba.argmax(axis=1)]
    return out
