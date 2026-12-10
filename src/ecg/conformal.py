"""Split conformal prediction with the LAC score.

The score of a beat for class c is 1 - p(c). A class enters a beat's prediction set when
its score is at most that class's threshold. Thresholds are fitted on DS1 out-of-fold
predictions only: one per class (class-conditional, "Mondrian"), or one for all classes
(marginal).
"""

import numpy as np
import pandas as pd

from ecg.models.gbm import CLASS_NAMES


def lac_scores(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 - the probability given to each beat's true class."""
    return 1.0 - proba[np.arange(len(y)), y]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score, the finite-sample split-conformal quantile.

    With too few scores that rank does not exist; the threshold is then 1, so the class
    is in every set (a LAC score is never above 1).
    """
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if rank > n:
        return 1.0
    return float(np.sort(scores)[rank - 1])


def class_thresholds(proba: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """One threshold per class, each fitted on the beats of that class only."""
    thresholds = []
    for c in range(proba.shape[1]):
        of_class = y == c
        if not of_class.any():
            raise ValueError(f"no beats of class {CLASS_NAMES[c]} to fit its threshold")
        thresholds.append(conformal_quantile(lac_scores(proba[of_class], y[of_class]), alpha))
    return np.array(thresholds)


def marginal_threshold(proba: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """One threshold for every class, fitted on all beats; returned once per class."""
    q = conformal_quantile(lac_scores(proba, y), alpha)
    return np.full(proba.shape[1], q)


def prediction_sets(proba: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Boolean (beats, classes): class c is in the set when 1 - p(c) <= threshold c."""
    return (1.0 - proba) <= thresholds


def low_confidence(sets: np.ndarray) -> np.ndarray:
    """A beat is low-confidence unless its set holds exactly one class (empty sets included)."""
    return sets.sum(axis=1) != 1


def set_summary(sets: np.ndarray, y: np.ndarray) -> dict:
    """Coverage (an empty set is a miss), per-class coverage, set sizes, share of sets per class."""
    covered = sets[np.arange(len(y)), y]
    sizes = sets.sum(axis=1)
    summary = {
        "n_beats": len(y),
        "coverage": covered.mean(),
        "mean_set_size": sizes.mean(),
        "share_empty": (sizes == 0).mean(),
        "share_singleton": (sizes == 1).mean(),
        "share_multi": (sizes > 1).mean(),
        "share_low_confidence": low_confidence(sets).mean(),
    }
    for c, name in enumerate(CLASS_NAMES):
        of_class = y == c
        summary[f"coverage_{name}"] = covered[of_class].mean() if of_class.any() else np.nan
    for c, name in enumerate(CLASS_NAMES):
        summary[f"share_sets_with_{name}"] = sets[:, c].mean()
    return summary


def class_index(labels: pd.Series) -> np.ndarray:
    """AAMI class names to column indices (N, S, V, F -> 0..3)."""
    lookup = {name: i for i, name in enumerate(CLASS_NAMES)}
    index = labels.map(lookup)
    if index.isna().any():
        raise ValueError("labels must be N, S, V or F (Q beats are never scored)")
    return index.to_numpy(dtype=int)
