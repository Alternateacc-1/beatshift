"""Record-grouped cross-validation on DS1 with a rotating early-stopping fold.

When fold k is scored, fold (k+1) mod 5 is used only for early stopping and the other
three folds train the model. Class weights come from those three folds only. Q beats
are dropped before training, early stopping and scoring.
"""

import numpy as np
import pandas as pd

from ecg.config import Config
from ecg.data.labels import SCORED_CLASSES
from ecg.metrics import score_predictions
from ecg.models.gbm import CLASS_NAMES, encode, predict_proba, train_gbm

PROB_COLUMNS = [f"prob_{c}" for c in SCORED_CLASSES]
HEADLINE = ["macro_f1", "macro_f1_nsv", "balanced_accuracy", "mcc", "accuracy"]
PER_CLASS = [f"{c}_{m}" for c in SCORED_CLASSES for m in ("se", "ppv", "f1", "fpr")]
FOLD_COLUMNS = [f"{c}_{m}" for c in ("N", "S", "V") for m in ("se", "ppv", "f1")]


def fold_roles(k: int, n_folds: int) -> tuple[int, list[int]]:
    """Early-stopping fold and training folds when fold k is scored."""
    stop = (k + 1) % n_folds
    train = [f for f in range(n_folds) if f not in (k, stop)]
    return stop, train


def scored_beats(features: pd.DataFrame) -> pd.DataFrame:
    """The beats that are trained on and scored: everything except Q."""
    return features[features["aami_class"] != "Q"].reset_index(drop=True)


def cross_validate(
    features: pd.DataFrame, columns: list[str], config: Config, seed: int
) -> pd.DataFrame:
    """Out-of-fold predictions for every non-Q DS1 beat, one model per scored fold."""
    data = scored_beats(features)
    if (data["fold"] < 0).any():
        raise ValueError("every beat needs a DS1 fold")
    y = encode(data["aami_class"])
    X = data[columns]

    parts = []
    for k in range(config.cv.n_folds):
        stop, train = fold_roles(k, config.cv.n_folds)
        is_train = data["fold"].isin(train).to_numpy()
        is_stop = (data["fold"] == stop).to_numpy()
        is_scored = (data["fold"] == k).to_numpy()
        booster = train_gbm(X[is_train], y[is_train], X[is_stop], y[is_stop], config.gbm, seed)
        proba = predict_proba(booster, X[is_scored])
        out = data.loc[is_scored, ["record", "sample", "fold", "aami_class"]].copy()
        out[PROB_COLUMNS] = proba
        out["pred"] = CLASS_NAMES[proba.argmax(axis=1)]
        out["seed"] = seed
        out["best_iteration"] = booster.best_iteration
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def with_mean_and_sd(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Append 'mean' and 'sd' (sample SD) rows over the given numeric columns."""
    summary = pd.DataFrame([rows[columns].mean(), rows[columns].std(ddof=1)], index=["mean", "sd"])
    summary.index.name = rows.index.name
    return pd.concat([rows, summary])


def pooled_scores(oof: pd.DataFrame) -> pd.DataFrame:
    """Scores on all out-of-fold beats pooled, one row per seed, plus mean and SD."""
    rows = {
        seed: score_predictions(part["aami_class"], part["pred"])
        for seed, part in oof.groupby("seed")
    }
    table = pd.DataFrame.from_dict(rows, orient="index")[["n_beats"] + HEADLINE + PER_CLASS]
    table.index = table.index.astype(str)
    table.index.name = "seed"
    return with_mean_and_sd(table, HEADLINE + PER_CLASS)


def per_fold_scores(oof: pd.DataFrame) -> pd.DataFrame:
    """N, S and V per-class scores for each (seed, fold), plus mean and SD over them.

    F is left out on purpose: most folds have few or no F beats, so F is scored only
    from the pooled predictions.
    """
    rows = []
    for (seed, fold), part in oof.groupby(["seed", "fold"]):
        scores = score_predictions(part["aami_class"], part["pred"])
        rows.append({"row": f"seed{seed}_fold{fold}", **{c: scores[c] for c in FOLD_COLUMNS}})
    table = pd.DataFrame(rows).set_index("row")
    return with_mean_and_sd(table, FOLD_COLUMNS)


def run_seeds(
    features: pd.DataFrame, columns: list[str], config: Config
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cross-validate once per training seed; return OOF predictions, pooled and per-fold scores."""
    oof = pd.concat(
        [cross_validate(features, columns, config, seed) for seed in config.cv.seeds],
        ignore_index=True,
    )
    return oof, pooled_scores(oof), per_fold_scores(oof)


def headline(scores: pd.DataFrame) -> str:
    """One-line summary: pooled OOF macro-F1 mean ± SD over seeds."""
    mean, sd = scores.loc["mean", "macro_f1"], scores.loc["sd", "macro_f1"]
    return f"pooled OOF macro-F1 (N,S,V,F) {mean:.3f} ± {sd:.3f}"


def check_oof_complete(oof: pd.DataFrame, features: pd.DataFrame, n_seeds: int) -> None:
    """Every non-Q beat must be predicted exactly once per seed."""
    expected = len(scored_beats(features)) * n_seeds
    counts = oof.groupby(["seed", "record", "sample"]).size()
    if len(oof) != expected or not np.all(counts == 1):
        raise ValueError("out-of-fold predictions do not cover each beat exactly once per seed")
