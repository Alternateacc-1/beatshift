"""Scores for the final evaluation: the ensemble rule, point metrics, intervals and tables.

Rows with reference R peaks use ecg.metrics unchanged. Rows with detected peaks add a fifth
'missed' column to the confusion matrix: a reference beat that no kept detection matched
counts in its class's support and in no class's predictions (pre-registration, Deviations,
point 3). Intervals follow point 5 there: in a resample, a class with no true beats has no
F1, and macro-F1 is the mean over the classes present.
"""

import numpy as np
import pandas as pd

from ecg.bootstrap import (
    bootstrap_scores,
    difference_of_drops,
    group_confusions,
    paired_differences,
    percentile_interval,
)
from ecg.calibrate import ensemble_proba
from ecg.data.labels import SCORED_CLASSES
from ecg.eval_features import DROP_REASONS
from ecg.metrics import CLASS_INDEX, mcc, per_class_metrics, score_predictions
from ecg.models.gbm import CLASS_NAMES
from ecg.rpeaks import (
    DROPPED,
    EXTRA,
    IGNORED,
    MATCHED,
    NOT_DETECTED,
    match_outcomes,
    tolerance_samples,
)

VARIANTS = [("gbm", "offline"), ("gbm", "causal"), ("cnn", "offline"), ("cnn", "causal")]
MISSED = "missed"
NSV = ("N", "S", "V")
PER_CLASS = ("support", "se", "ppv", "f1", "fpr")
H1_STATISTICS = ["macro_f1"] + [f"{c}_f1" for c in SCORED_CLASSES]


def ensemble_predictions(member_logits: np.ndarray, temperature: float):
    """Ensemble probabilities (members' softmax(logits / T), averaged) and the argmax class."""
    proba = ensemble_proba(member_logits, temperature)
    return proba, CLASS_NAMES[proba.argmax(axis=1)]


def confusion_with_missed(y_true, y_pred) -> np.ndarray:
    """4x5 matrix: rows true N, S, V, F; columns predicted N, S, V, F, then missed."""
    columns = {**CLASS_INDEX, MISSED: len(SCORED_CLASSES)}
    try:
        rows = [CLASS_INDEX[c] for c in y_true]
        cols = [columns[c] for c in y_pred]
    except KeyError as err:
        raise ValueError(f"label {err.args[0]!r} cannot be scored") from None
    cm = np.zeros((len(SCORED_CLASSES), len(SCORED_CLASSES) + 1), dtype=np.int64)
    np.add.at(cm, (rows, cols), 1)
    return cm


def per_class_with_missed(cm: np.ndarray) -> pd.DataFrame:
    """The columns of metrics.per_class_metrics for a 4x5 matrix with a 'missed' column."""
    tp = np.diag(cm[:, :4]).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm[:, :4].sum(axis=0).astype(float)
    fp = predicted - tp
    fn = support - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(support > 0, tp / support, np.nan)
        ppv = np.where(predicted > 0, tp / predicted, np.nan)
        f1 = np.where(support > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        fpr = np.where(fp + tn > 0, fp / (fp + tn), np.nan)
    return pd.DataFrame(
        {"support": support, "se": se, "ppv": ppv, "f1": f1, "fpr": fpr},
        index=pd.Index(SCORED_CLASSES, name="class"),
    )


def class_table(cm: np.ndarray) -> pd.DataFrame:
    """Per-class support, Se, PPV, F1 and FPR for a 4x4 or a 4x5 (missed) matrix."""
    if cm.shape == (4, 4):
        return per_class_metrics(cm)
    if cm.shape == (4, 5):
        return per_class_with_missed(cm)
    raise ValueError(f"expected a 4x4 or 4x5 confusion matrix, got {cm.shape}")


def _present_mean(table: pd.DataFrame, classes) -> float:
    """Mean F1 over the given classes that have true beats (as metrics.macro_f1)."""
    rows = table.loc[list(classes)]
    present = rows[rows["support"] > 0]
    return float(present["f1"].mean()) if len(present) else float("nan")


def headline_f1(cm: np.ndarray) -> np.ndarray:
    """Macro-F1 over N, S, V, F and over N, S, V."""
    table = class_table(cm)
    return np.array([_present_mean(table, SCORED_CLASSES), _present_mean(table, NSV)])


def h1_statistics(cm: np.ndarray) -> np.ndarray:
    """Macro-F1 followed by the F1 of N, S, V and F (NaN for a class with no true beats)."""
    return np.concatenate([[headline_f1(cm)[0]], class_table(cm)["f1"].to_numpy()])


def scores_from_matrix(cm: np.ndarray) -> dict:
    """Headline and per-class scores, as in metrics.score_predictions, for 4x4 or 4x5.

    With a 'missed' column, MCC treats 'missed' as a fifth predicted category, and accuracy
    counts a missed beat as wrong.
    """
    table = class_table(cm)
    macro, nsv = headline_f1(cm)
    present = table["support"] > 0
    padded = cm if cm.shape[1] == 4 else np.vstack([cm, np.zeros((1, cm.shape[1]), cm.dtype)])
    total = cm.sum()
    scores = {
        "n_beats": int(total),
        "n_missed": int(cm[:, 4].sum()) if cm.shape[1] == 5 else 0,
        "macro_f1": macro,
        "macro_f1_nsv": nsv,
        "balanced_accuracy": float(table.loc[present, "se"].mean()),
        "mcc": mcc(padded),
        "accuracy": float(np.trace(cm[:, :4]) / total) if total else float("nan"),
    }
    for cls in SCORED_CLASSES:
        for col in PER_CLASS:
            scores[f"{cls}_{col}"] = float(table.loc[cls, col])
    return scores


def group_matrices(y_true, y_pred, groups, with_missed: bool = False):
    """Group names (sorted) and one confusion matrix per group: (G, 4, 4) or (G, 4, 5)."""
    if not with_missed:
        return group_confusions(y_true, y_pred, groups)
    groups, y_true, y_pred = np.asarray(groups), np.asarray(y_true), np.asarray(y_pred)
    names = np.unique(groups)
    matrices = np.stack(
        [confusion_with_missed(y_true[groups == g], y_pred[groups == g]) for g in names]
    )
    return names, matrices


def interval(values: np.ndarray, level: float) -> tuple[float, float, int]:
    """Percentile interval over the defined resamples, and how many resamples were undefined."""
    undefined = int((~np.isfinite(values)).sum())
    if undefined == len(values):
        return float("nan"), float("nan"), undefined
    low, high = percentile_interval(values, level)
    return low, high, undefined


def _interval_columns(prefix: str, values: np.ndarray, level: float) -> dict:
    low, high, undefined = interval(values, level)
    return {f"{prefix}_ci_low": low, f"{prefix}_ci_high": high, f"{prefix}_n_undefined": undefined}


def _check_counts(names, counts) -> None:
    if counts.shape[1] != len(names):
        raise ValueError(f"{counts.shape[1]} resampling groups given, the data has {len(names)}")


def set_scores(y_true, y_pred, groups, counts, level, with_missed: bool = False) -> dict:
    """Point scores on all beats, plus intervals of macro-F1 and N, S, V macro-F1."""
    names, matrices = group_matrices(y_true, y_pred, groups, with_missed)
    _check_counts(names, counts)
    row = {"n_groups": len(names), **scores_from_matrix(matrices.sum(axis=0))}
    resampled = bootstrap_scores(matrices, counts, headline_f1)
    row |= _interval_columns("macro_f1", resampled[:, 0], level)
    row |= _interval_columns("macro_f1_nsv", resampled[:, 1], level)
    return row


def h1_row(y_true, pred_offline, pred_causal, groups, counts, level) -> dict:
    """Causal minus offline macro-F1 and per-class F1, paired, with the pre-registered verdicts.

    Supported if the macro-F1 interval lies entirely below 0. The S part is supported only
    if H1 itself is supported, the S-F1 interval also lies below 0, and the S point estimate
    is the largest in magnitude of the four classes (Deviations, point 12).
    """
    names, offline = group_confusions(y_true, pred_offline, groups)
    _, causal = group_confusions(y_true, pred_causal, groups)
    _check_counts(names, counts)
    point = h1_statistics(causal.sum(axis=0)) - h1_statistics(offline.sum(axis=0))
    resampled = paired_differences(causal, offline, counts, h1_statistics)
    row = {"n_groups": len(names), "n_beats": int(offline.sum())}
    for i, name in enumerate(H1_STATISTICS):
        row[f"{name}_diff"] = point[i]
        row |= _interval_columns(f"{name}_diff", resampled[:, i], level)
    class_points = np.abs(point[1:])
    largest = SCORED_CLASSES[int(np.nanargmax(class_points))]
    row["largest_class_change"] = largest
    row["verdict"] = "supported" if row["macro_f1_diff_ci_high"] < 0 else "not supported"
    s_supported = row["verdict"] == "supported" and row["S_f1_diff_ci_high"] < 0 and largest == "S"
    row["s_part_verdict"] = "supported" if s_supported else "not supported"
    return row


def h2_row(first: dict, second: dict, level: float) -> dict:
    """Δ = (F1_first - F1_second)_GBM - (F1_first - F1_second)_CNN, with its interval.

    `first` and `second` each hold y_true, gbm, cnn (predicted classes), groups and counts
    for one test set; the GBM and the CNN share each set's draws.
    """

    def macro(cm):
        return headline_f1(cm)[0]

    matrices = {}
    for name, part in (("first", first), ("second", second)):
        for model in ("gbm", "cnn"):
            names, m = group_confusions(part["y_true"], part[model], part["groups"])
            _check_counts(names, part["counts"])
            matrices[(name, model)] = m
    f1 = {key: macro(m.sum(axis=0)) for key, m in matrices.items()}
    drop_gbm = f1[("first", "gbm")] - f1[("second", "gbm")]
    drop_cnn = f1[("first", "cnn")] - f1[("second", "cnn")]
    deltas = difference_of_drops(
        matrices[("first", "gbm")],
        matrices[("second", "gbm")],
        matrices[("first", "cnn")],
        matrices[("second", "cnn")],
        first["counts"],
        second["counts"],
        macro,
    )
    row = {
        "gbm_first": f1[("first", "gbm")],
        "gbm_second": f1[("second", "gbm")],
        "cnn_first": f1[("first", "cnn")],
        "cnn_second": f1[("second", "cnn")],
        "drop_gbm": drop_gbm,
        "drop_cnn": drop_cnn,
        "delta": drop_gbm - drop_cnn,
    }
    return row | _interval_columns("delta", deltas, level)


def per_record_table(y_true, y_pred, records) -> pd.DataFrame:
    """For each record: beats per class, per-class Se and PPV, and the record's own macro-F1."""
    y_true, y_pred, records = map(np.asarray, (y_true, y_pred, records))
    rows = []
    for record in np.unique(records):
        mine = records == record
        scores = score_predictions(y_true[mine], y_pred[mine])
        row = {"record": record}
        row |= {f"n_{c}": int(scores[f"{c}_support"]) for c in SCORED_CLASSES}
        row |= {f"{c}_{m}": scores[f"{c}_{m}"] for c in SCORED_CLASSES for m in ("se", "ppv")}
        row["macro_f1"] = scores["macro_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def leave_one_out(y_true, y_pred, records) -> pd.DataFrame:
    """Macro-F1 with each record left out in turn, and its change from the full value."""
    names, matrices = group_confusions(y_true, y_pred, records)
    total = matrices.sum(axis=0)
    full = headline_f1(total)[0]
    without = [headline_f1(total - m)[0] for m in matrices]
    return pd.DataFrame(
        {"left_out": names, "macro_f1_without": without, "change": np.array(without) - full}
    )


def detected_outcomes(reasons: pd.DataFrame, detected_reasons: pd.DataFrame, fs: int):
    """Match each record's detections to its reference beats (Deviations, point 3).

    Returns one row per reference beat (with its status and matched detection sample) and
    one row per detection (with its status).
    """
    tolerance = tolerance_samples(fs)
    ref_rows, det_rows = [], []
    for record, ref in reasons.groupby("record", sort=True):
        det = detected_reasons[detected_reasons["record"] == record]
        scored = (ref["reason"] == "kept") & (ref["aami_class"] != "Q")
        match, ref_status, det_status = match_outcomes(
            ref["sample"].to_numpy(),
            scored.to_numpy(),
            det["sample"].to_numpy(),
            (det["reason"] == "kept").to_numpy(),
            tolerance,
        )
        det_samples = det["sample"].to_numpy()
        matched_sample = np.full(len(match), -1, dtype=np.int64)
        matched_sample[match >= 0] = det_samples[match[match >= 0]]
        ref_rows.append(ref.assign(status=ref_status, detection_sample=matched_sample))
        det_rows.append(det.assign(status=det_status))
    return pd.concat(ref_rows, ignore_index=True), pd.concat(det_rows, ignore_index=True)


def detected_frame(ref_outcomes: pd.DataFrame, det_predicted: pd.DataFrame) -> pd.DataFrame:
    """The scored reference beats with the prediction of their matched kept detection, or missed."""
    scored = ref_outcomes[ref_outcomes["status"] != ""].reset_index(drop=True)
    keys = det_predicted.set_index(["record", "sample"])
    frame = scored[["record", "sample", "aami_class", "status"]].copy()
    matched = (scored["status"] == MATCHED).to_numpy()
    index = pd.MultiIndex.from_frame(
        scored.loc[matched, ["record", "detection_sample"]].set_axis(["record", "sample"], axis=1)
    )
    for model, pipeline in VARIANTS:
        key = f"{model}_{pipeline}"
        pred = np.full(len(scored), MISSED, dtype=object)
        pred[matched] = keys.loc[index, key].to_numpy()
        frame[key] = pred
    return frame


def q_table(predicted: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """How many Q beats each set has and what each ensemble predicted for them (never scored)."""
    rows = []
    for name in names:
        q = predicted[name][predicted[name]["aami_class"] == "Q"]
        for model, pipeline in VARIANTS:
            counts = q[f"{model}_{pipeline}"].value_counts()
            row = {"set": name, "model": model, "pipeline": pipeline, "n_q": len(q)}
            row |= {f"predicted_{c}": int(counts.get(c, 0)) for c in SCORED_CLASSES}
            rows.append(row)
    return pd.DataFrame(rows)


def drop_table(reasons: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """Reference beats per set and class by drop reason, the new scale rule included."""
    parts = []
    for name in names:
        counts = pd.crosstab(reasons[name]["aami_class"], reasons[name]["reason"])
        counts = counts.reindex(columns=DROP_REASONS, fill_value=0)
        counts = counts.reindex(["N", "S", "V", "F", "Q"], fill_value=0)
        counts.insert(0, "set", name)
        parts.append(counts.reset_index().rename(columns={"aami_class": "class"}))
    table = pd.concat(parts, ignore_index=True)
    table.columns.name = None
    return table


def detected_table(ref_outcomes: pd.DataFrame, det_outcomes: pd.DataFrame) -> pd.DataFrame:
    """Per record: reference beats, detections, matches, missed beats by class, extras."""
    rows = []
    for record, ref in ref_outcomes.groupby("record", sort=True):
        det = det_outcomes[det_outcomes["record"] == record]
        missed = ref[ref["status"].isin([NOT_DETECTED, DROPPED])]
        row = {
            "record": record,
            "n_reference": len(ref),
            "n_scored": int((ref["status"] != "").sum()),
            "n_detections": len(det),
            "n_detections_kept": int((det["reason"] == "kept").sum()),
            "matched": int((ref["status"] == MATCHED).sum()),
            "missed_not_detected": int((ref["status"] == NOT_DETECTED).sum()),
            "missed_detection_dropped": int((ref["status"] == DROPPED).sum()),
            "extra": int((det["status"] == EXTRA).sum()),
            "ignored": int((det["status"] == IGNORED).sum()),
        }
        row["extra_per_1000_reference"] = 1000 * row["extra"] / row["n_reference"]
        row |= {f"missed_{c}": int((missed["aami_class"] == c).sum()) for c in SCORED_CLASSES}
        row |= {
            f"detections_{r}": int((det["reason"] == r).sum()) for r in DROP_REASONS if r != "kept"
        }
        rows.append(row)
    return pd.DataFrame(rows)


def extras_table(det_outcomes: pd.DataFrame, det_predicted: pd.DataFrame) -> pd.DataFrame:
    """Per record and ensemble: the predicted classes of the extra detections."""
    extras = det_outcomes.loc[det_outcomes["status"] == EXTRA, ["record", "sample"]]
    extras = extras.merge(det_predicted, on=["record", "sample"], how="left")
    rows = []
    for record in sorted(det_outcomes["record"].unique()):
        mine = extras[extras["record"] == record]
        for model, pipeline in VARIANTS:
            counts = mine[f"{model}_{pipeline}"].value_counts()
            row = {"record": record, "model": model, "pipeline": pipeline, "n_extra": len(mine)}
            row |= {f"predicted_{c}": int(counts.get(c, 0)) for c in SCORED_CLASSES}
            rows.append(row)
    return pd.DataFrame(rows)
