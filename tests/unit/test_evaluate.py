import numpy as np
import pandas as pd
import pytest

from ecg.bootstrap import resample_counts
from ecg.evaluate import (
    MISSED,
    VARIANTS,
    confusion_with_missed,
    detected_frame,
    detected_outcomes,
    detected_table,
    extras_table,
    h1_row,
    h2_row,
    headline_f1,
    leave_one_out,
    per_record_table,
    scores_from_matrix,
    set_scores,
)
from ecg.metrics import confusion_matrix, macro_f1, score_predictions
from ecg.rpeaks import DROPPED, EXTRA, IGNORED, MATCHED, NOT_DETECTED, SCORED


def predictions(seed=0, n_groups=6, per_group=80):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"r{i}" for i in range(n_groups)], per_group)
    y_true = rng.choice(["N", "S", "V", "F"], size=len(groups), p=[0.7, 0.12, 0.12, 0.06])
    flip = rng.random(len(groups)) < 0.25
    y_pred = np.where(flip, rng.choice(["N", "S", "V", "F"], size=len(groups)), y_true)
    return y_true, y_pred, groups


def test_matrix_scores_equal_metrics_score_predictions():
    y_true, y_pred, _ = predictions()
    expected = score_predictions(y_true, y_pred)
    got = scores_from_matrix(confusion_matrix(y_true, y_pred))
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, nan_ok=True), key


def test_a_missed_column_of_zeros_changes_nothing():
    y_true, y_pred, _ = predictions()
    four = scores_from_matrix(confusion_matrix(y_true, y_pred))
    five = scores_from_matrix(confusion_with_missed(y_true, y_pred))
    for key, value in four.items():
        assert five[key] == pytest.approx(value, nan_ok=True), key


def test_a_missed_beat_is_a_false_negative_of_its_class_only():
    y_true = np.array(["N", "N", "S", "S", "V"])
    y_pred = np.array(["N", "N", "S", MISSED, "V"])
    scores = scores_from_matrix(confusion_with_missed(y_true, y_pred))
    assert scores["S_support"] == 2 and scores["S_se"] == 0.5
    assert scores["S_ppv"] == 1.0  # a missed beat is no class's prediction
    assert scores["S_f1"] == pytest.approx(2 / 3)
    assert scores["N_f1"] == 1.0 and scores["n_missed"] == 1
    assert scores["accuracy"] == pytest.approx(4 / 5)


def test_headline_f1_matches_metrics_including_absent_classes():
    rng = np.random.default_rng(3)
    for _ in range(50):
        cm = rng.integers(0, 20, size=(4, 4))
        cm[rng.integers(0, 4)] = 0  # one class has no true beats
        assert headline_f1(cm)[0] == pytest.approx(macro_f1(cm), nan_ok=True)
        assert headline_f1(cm)[1] == pytest.approx(macro_f1(cm, ("N", "S", "V")), nan_ok=True)


def test_predictions_of_an_absent_class_are_not_penalised_as_its_own_f1():
    # No true F beats, but one beat is predicted F: macro-F1 is the mean over N, S, V.
    cm = np.array([[10, 0, 0, 1], [0, 5, 0, 0], [0, 0, 5, 0], [0, 0, 0, 0]])
    n_f1 = 2 * 10 / (2 * 10 + 0 + 1)
    assert headline_f1(cm)[0] == pytest.approx((n_f1 + 1 + 1) / 3)


def test_set_scores_with_and_without_missed_agree_when_nothing_is_missed():
    y_true, y_pred, groups = predictions()
    counts = resample_counts(6, 200, seed=0)
    plain = set_scores(y_true, y_pred, groups, counts, 0.95)
    missed = set_scores(y_true, y_pred, groups, counts, 0.95, with_missed=True)
    for key in ("macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "macro_f1_nsv_ci_high"):
        assert missed[key] == pytest.approx(plain[key])
    assert plain["macro_f1_ci_low"] <= plain["macro_f1"] <= plain["macro_f1_ci_high"]
    assert plain["macro_f1_n_undefined"] == 0


def test_set_scores_refuses_counts_for_another_number_of_groups():
    y_true, y_pred, groups = predictions()
    with pytest.raises(ValueError, match="groups"):
        set_scores(y_true, y_pred, groups, resample_counts(5, 10, seed=0), 0.95)


def test_h1_is_not_supported_when_both_pipelines_agree():
    y_true, y_pred, groups = predictions()
    row = h1_row(y_true, y_pred, y_pred, groups, resample_counts(6, 200, seed=0), 0.95)
    assert row["macro_f1_diff"] == 0 and row["macro_f1_diff_ci_high"] == 0
    assert row["verdict"] == "not supported" and row["s_part_verdict"] == "not supported"


def test_h1_is_supported_when_causal_loses_mostly_s_beats():
    y_true, y_pred, groups = predictions()
    causal = y_pred.copy()
    s_beats = np.flatnonzero(y_true == "S")
    causal[s_beats[: len(s_beats) * 2 // 3]] = "N"  # two thirds of S beats lost in every record
    row = h1_row(y_true, y_pred, causal, groups, resample_counts(6, 500, seed=0), 0.95)
    assert row["verdict"] == "supported"
    assert row["largest_class_change"] == "S" and row["s_part_verdict"] == "supported"


def test_the_s_part_needs_h1_itself_to_be_supported():
    y_true, y_pred, groups = predictions()
    causal = y_pred.copy()
    s_beats = np.flatnonzero(y_true == "S")
    causal[s_beats[::2]] = "N"  # half the S beats lost in every record
    # In two records only, causal gets every other beat right: a large but uneven gain.
    fix = np.isin(groups, ["r0", "r1"]) & (y_true != "S")
    causal[fix] = y_true[fix]
    row = h1_row(y_true, y_pred, causal, groups, resample_counts(6, 1000, seed=0), 0.95)
    assert row["macro_f1_diff_ci_low"] < 0 < row["macro_f1_diff_ci_high"]
    assert row["S_f1_diff_ci_high"] < 0 and row["largest_class_change"] == "S"
    assert row["verdict"] == "not supported" and row["s_part_verdict"] == "not supported"


def test_h2_delta_is_the_difference_of_drops():
    y1, p1, g1 = predictions(seed=0)
    y2, p2, g2 = predictions(seed=1, n_groups=4)
    _, c1, _ = predictions(seed=0)
    c1 = np.where(np.arange(len(y1)) % 3 == 0, y1, c1)  # a CNN that is better on set 1 only
    _, c2, _ = predictions(seed=1, n_groups=4)
    first = {"y_true": y1, "gbm": p1, "cnn": c1, "groups": g1}
    second = {"y_true": y2, "gbm": p2, "cnn": c2, "groups": g2}
    first["counts"] = resample_counts(6, 200, seed=0)
    second["counts"] = resample_counts(4, 200, seed=1)
    row = h2_row(first, second, 0.95)

    def drop(a, b):
        return macro_f1(confusion_matrix(y1, a)) - macro_f1(confusion_matrix(y2, b))

    assert row["drop_gbm"] == pytest.approx(drop(p1, p2))
    assert row["drop_cnn"] == pytest.approx(drop(c1, c2))
    assert row["drop_cnn"] != pytest.approx(row["drop_gbm"])
    assert row["delta"] == pytest.approx(drop(p1, p2) - drop(c1, c2))
    assert row["delta_ci_low"] <= row["delta_ci_high"]


def test_leave_one_out_and_per_record_table():
    y_true, y_pred, groups = predictions()
    loro = leave_one_out(y_true, y_pred, groups)
    keep = groups != "r2"
    expected = macro_f1(confusion_matrix(y_true[keep], y_pred[keep]))
    assert loro.set_index("left_out").loc["r2", "macro_f1_without"] == pytest.approx(expected)

    table = per_record_table(y_true, y_pred, groups).set_index("record")
    mine = groups == "r4"
    assert table.loc["r4", "macro_f1"] == pytest.approx(
        macro_f1(confusion_matrix(y_true[mine], y_pred[mine]))
    )
    assert table[["n_N", "n_S", "n_V", "n_F"]].to_numpy().sum() == len(y_true)


def test_detected_peaks_join_reference_beats_to_kept_detections():
    # At 360 Hz the tolerance is 54 samples.
    reasons = pd.DataFrame(
        {
            "record": "r1",
            "sample": [1000, 2000, 3000, 4000, 5000],
            "aami_class": ["N", "S", "V", "N", "Q"],
            "reason": ["kept", "kept", "kept", "first_last", "kept"],
        }
    )
    detected = pd.DataFrame(
        {
            "record": "r1",
            "sample": [1010, 2100, 3020, 4005, 5003],
            "reason": ["kept", "kept", "warmup", "kept", "kept"],
        }
    )
    ref, det = detected_outcomes(reasons, detected, fs=360)
    assert list(ref["status"]) == [MATCHED, NOT_DETECTED, DROPPED, "", ""]
    assert list(ref["detection_sample"]) == [1010, -1, 3020, 4005, 5003]
    assert list(det["status"]) == [SCORED, EXTRA, DROPPED, IGNORED, IGNORED]

    det_predicted = detected[["record", "sample"]].copy()
    for model, pipeline in VARIANTS:
        det_predicted[f"{model}_{pipeline}"] = ["S", "V", "N", "N", "N"]
    frame = detected_frame(ref, det_predicted)
    assert list(frame["sample"]) == [1000, 2000, 3000]
    assert list(frame["gbm_offline"]) == ["S", MISSED, MISSED]

    table = detected_table(ref, det).iloc[0]
    assert (table["n_scored"], table["matched"], table["extra"], table["ignored"]) == (3, 1, 1, 2)
    assert (table["missed_S"], table["missed_V"], table["missed_N"]) == (1, 1, 0)
    extras = extras_table(det, det_predicted)
    assert extras["predicted_V"].eq(1).all() and extras["n_extra"].eq(1).all()


def test_a_record_without_detections_misses_every_scored_beat():
    reasons = pd.DataFrame(
        {"record": "r1", "sample": [1000, 2000], "aami_class": ["N", "V"], "reason": "kept"}
    )
    detected = pd.DataFrame({"record": pd.Series([], dtype=str), "sample": [], "reason": []})
    detected["sample"] = detected["sample"].astype(np.int64)
    ref, det = detected_outcomes(reasons, detected, fs=360)
    assert list(ref["status"]) == [NOT_DETECTED, NOT_DETECTED] and len(det) == 0
