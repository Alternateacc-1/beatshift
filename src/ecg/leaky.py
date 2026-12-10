"""Deliberately wrong evaluation: a random beat-level split of DS1, shown only for contrast.

Beats of the same patient land in both the training and the test set, so the model is
scored on patients it has already seen. Only DS1 records are used, so no DS2 prediction
exists before the freeze, and the comparison with DS1 grouped CV changes only the split.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ecg.config import Config
from ecg.cv import HEADLINE, PER_CLASS, scored_beats, with_mean_and_sd
from ecg.metrics import score_predictions
from ecg.models.gbm import CLASS_NAMES, encode, predict_proba, train_gbm

LABEL = "deliberately wrong evaluation: random beat-level 80/20 split of DS1"


def leaky_split(
    y: np.ndarray, seed: int, test_fraction: float, stop_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices for training, early stopping and test, each split stratified by class."""
    rows = np.arange(len(y))
    rest, test = train_test_split(rows, test_size=test_fraction, stratify=y, random_state=seed)
    train, stop = train_test_split(
        rest, test_size=stop_fraction, stratify=y[rest], random_state=seed
    )
    return train, stop, test


def leaky_scores(features: pd.DataFrame, columns: list[str], config: Config, seed: int) -> dict:
    """Train on a random 72 % of non-Q DS1 beats, stop on 8 %, score the other 20 %."""
    data = scored_beats(features)
    y = encode(data["aami_class"])
    X = data[columns]
    train, stop, test = leaky_split(y, seed, config.leaky.test_fraction, config.leaky.stop_fraction)
    booster = train_gbm(X.iloc[train], y[train], X.iloc[stop], y[stop], config.gbm, seed)
    pred = CLASS_NAMES[predict_proba(booster, X.iloc[test]).argmax(axis=1)]
    scores = score_predictions(data["aami_class"].iloc[test], pred)
    scores["best_iteration"] = booster.best_iteration
    return scores


def run_leaky(features: pd.DataFrame, columns: list[str], config: Config) -> pd.DataFrame:
    """Leaky scores per training seed (each seed draws its own split), plus mean and SD."""
    rows = {str(seed): leaky_scores(features, columns, config, seed) for seed in config.cv.seeds}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table = table[["n_beats", "best_iteration"] + HEADLINE + PER_CLASS]
    table.index.name = "seed"
    return with_mean_and_sd(table, HEADLINE + PER_CLASS)
