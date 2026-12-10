"""LightGBM baseline: class weights from the training beats, early stopping on fold macro-F1."""

import lightgbm as lgb
import numpy as np

from ecg.config import GBMConfig
from ecg.data.labels import SCORED_CLASSES
from ecg.metrics import CLASS_INDEX, confusion_matrix, macro_f1

CLASS_NAMES = np.array(SCORED_CLASSES)


def encode(labels) -> np.ndarray:
    """Class names (N, S, V, F) to integer codes 0-3; anything else, Q included, raises."""
    try:
        return np.array([CLASS_INDEX[c] for c in labels], dtype=np.int64)
    except KeyError as err:
        raise ValueError(f"label {err.args[0]!r} cannot be trained on") from None


def per_class_weights(y: np.ndarray) -> np.ndarray:
    """One weight per class, proportional to 1/sqrt(class count) in y (0 if absent).

    Scaled so the per-beat weights average 1. Shared by the GBM and the CNN.
    """
    counts = np.bincount(y, minlength=len(SCORED_CLASSES))
    per_class = np.zeros(len(SCORED_CLASSES))
    present = counts > 0
    per_class[present] = 1.0 / np.sqrt(counts[present])
    return per_class / per_class[y].mean()


def class_weights(y: np.ndarray) -> np.ndarray:
    """Per-beat weights proportional to 1/sqrt(class count) in y, scaled to mean 1."""
    return per_class_weights(y)[y]


def fold_macro_f1(preds: np.ndarray, eval_data: lgb.Dataset) -> tuple[str, float, bool]:
    """LightGBM eval function: macro-F1 of the argmax class, over the classes present."""
    y_true = eval_data.get_label().astype(np.int64)
    y_pred = preds.argmax(axis=1)
    cm = confusion_matrix(CLASS_NAMES[y_true], CLASS_NAMES[y_pred])
    return "fold_macro_f1", macro_f1(cm), True


def gbm_params(cfg: GBMConfig, seed: int) -> dict:
    """LightGBM parameters for one run."""
    return {
        "objective": "multiclass",
        "num_class": len(SCORED_CLASSES),
        # Turn off the built-in loss metric, so early stopping sees only fold macro-F1.
        "metric": "None",
        "num_leaves": cfg.num_leaves,
        "min_child_samples": cfg.min_child_samples,
        "learning_rate": cfg.learning_rate,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": cfg.bagging_freq,
        "feature_fraction": cfg.feature_fraction,
        "num_threads": cfg.num_threads,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,  # LightGBM's advice for stable results with deterministic=True
        "verbosity": -1,
    }


def train_gbm(X_train, y_train, X_stop, y_stop, cfg: GBMConfig, seed: int) -> lgb.Booster:
    """Fit on the training beats (weighted), stopping on the early-stopping beats (unweighted)."""
    train_set = lgb.Dataset(X_train, label=y_train, weight=class_weights(y_train))
    stop_set = lgb.Dataset(X_stop, label=y_stop, reference=train_set)
    return lgb.train(
        gbm_params(cfg, seed),
        train_set,
        num_boost_round=cfg.max_rounds,
        valid_sets=[stop_set],
        valid_names=["early_stop"],
        feval=fold_macro_f1,
        callbacks=[lgb.early_stopping(cfg.stopping_rounds, verbose=False)],
    )


def predict_proba(booster: lgb.Booster, X) -> np.ndarray:
    """Class probabilities (N, S, V, F) from the best early-stopping round."""
    return booster.predict(X, num_iteration=booster.best_iteration)


def predict_logits(booster: lgb.Booster, X) -> np.ndarray:
    """Raw class scores from the best round; their softmax is predict_proba (used for T)."""
    return booster.predict(X, num_iteration=booster.best_iteration, raw_score=True)
