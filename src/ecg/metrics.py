"""Classification metrics for the four scored AAMI classes, all from one confusion matrix.

Rules:
- The confusion matrix is always 4x4 in N, S, V, F order (rows true, columns predicted).
- A class is "present" when it has at least one true beat.
- Per-class F1 = 2TP / (2TP + FP + FN). A present class that is never predicted gets 0.
- Macro-F1 and balanced accuracy average over the present classes only, so a fold
  without F beats still gets a valid score. An absent class has F1 = NaN.
"""

import numpy as np
import pandas as pd

from ecg.data.labels import SCORED_CLASSES

CLASS_INDEX = {c: i for i, c in enumerate(SCORED_CLASSES)}


def _to_indices(labels) -> np.ndarray:
    try:
        return np.array([CLASS_INDEX[c] for c in labels], dtype=np.int64)
    except KeyError as err:
        raise ValueError(f"label {err.args[0]!r} is not one of {SCORED_CLASSES}") from None


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Return the 4x4 confusion matrix (rows true, columns predicted) in N, S, V, F order."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"{len(y_true)} true labels but {len(y_pred)} predictions")
    cm = np.zeros((len(SCORED_CLASSES), len(SCORED_CLASSES)), dtype=np.int64)
    np.add.at(cm, (_to_indices(y_true), _to_indices(y_pred)), 1)
    return cm


def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Element-wise num / den, with NaN where den is 0."""
    num = num.astype(float)
    den = den.astype(float)
    out = np.full_like(num, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def per_class_metrics(cm: np.ndarray) -> pd.DataFrame:
    """Return support, TP, FP, FN, TN, sensitivity, PPV, F1 and FPR for each class."""
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    fp = predicted - tp
    fn = support - tp
    tn = cm.sum() - tp - fp - fn

    f1 = _divide(2 * tp, 2 * tp + fp + fn)
    # An absent class can still have a finite F1 of 0 (from its false positives),
    # but it has no true beats to score, so it is marked undefined.
    f1[support == 0] = np.nan
    return pd.DataFrame(
        {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "se": _divide(tp, support),
            "ppv": _divide(tp, predicted),
            "f1": f1,
            "fpr": _divide(fp, fp + tn),
        },
        index=pd.Index(SCORED_CLASSES, name="class"),
    )


def macro_f1(cm: np.ndarray, classes=SCORED_CLASSES) -> float:
    """Mean F1 over the given classes that are present; NaN if none is present."""
    m = per_class_metrics(cm).loc[list(classes)]
    present = m[m["support"] > 0]
    return float(present["f1"].mean()) if len(present) else float("nan")


def balanced_accuracy(cm: np.ndarray) -> float:
    """Mean sensitivity over the present classes."""
    m = per_class_metrics(cm)
    return float(m.loc[m["support"] > 0, "se"].mean())


def mcc(cm: np.ndarray) -> float:
    """Multiclass Matthews correlation (Gorodkin 2004); 0 when it is undefined."""
    s = cm.sum()
    correct = np.trace(cm)
    t = cm.sum(axis=1)
    p = cm.sum(axis=0)
    num = correct * s - (p * t).sum()
    den = np.sqrt(float(s**2 - (p * p).sum()) * float(s**2 - (t * t).sum()))
    return float(num / den) if den > 0 else 0.0


def score_predictions(y_true, y_pred) -> dict[str, float]:
    """All headline and per-class scores as one flat dict, ready for logging."""
    cm = confusion_matrix(y_true, y_pred)
    scores = {
        "n_beats": int(cm.sum()),
        "macro_f1": macro_f1(cm),
        "macro_f1_nsv": macro_f1(cm, classes=("N", "S", "V")),
        "balanced_accuracy": balanced_accuracy(cm),
        "mcc": mcc(cm),
        # Footnote only; never the headline.
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan"),
    }
    per_class = per_class_metrics(cm)
    for cls in SCORED_CLASSES:
        for col in ("support", "se", "ppv", "f1", "fpr"):
            scores[f"{cls}_{col}"] = float(per_class.loc[cls, col])
    return scores
