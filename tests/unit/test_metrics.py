import math

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from ecg.metrics import (
    balanced_accuracy,
    confusion_matrix,
    macro_f1,
    mcc,
    per_class_metrics,
    score_predictions,
)

# Hand-worked example. Rows are true classes, columns predicted, order N, S, V, F.
#            N   S   V   F    support
#   N       50   3   2   0    55
#   S        4   6   0   0    10
#   V        1   0  18   1    20
#   F        0   0   2   3     5
HAND_CM = np.array(
    [
        [50, 3, 2, 0],
        [4, 6, 0, 0],
        [1, 0, 18, 1],
        [0, 0, 2, 3],
    ]
)
# F1 = 2TP / (2TP + FP + FN), worked out by hand for each class.
HAND_F1 = {"N": 100 / 110, "S": 12 / 19, "V": 36 / 42, "F": 6 / 9}


def labels_from_cm(cm):
    """Expand a confusion matrix back into lists of true and predicted labels."""
    classes = ["N", "S", "V", "F"]
    y_true, y_pred = [], []
    for i, t in enumerate(classes):
        for j, p in enumerate(classes):
            y_true += [t] * int(cm[i, j])
            y_pred += [p] * int(cm[i, j])
    return y_true, y_pred


def test_confusion_matrix_is_always_4x4_in_fixed_order():
    cm = confusion_matrix(["V", "N", "N", "S"], ["V", "N", "S", "S"])
    expected = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(cm, expected)


def test_confusion_matrix_round_trips_the_hand_example():
    np.testing.assert_array_equal(confusion_matrix(*labels_from_cm(HAND_CM)), HAND_CM)


def test_confusion_matrix_rejects_q_and_unknown_labels():
    with pytest.raises(ValueError, match="Q"):
        confusion_matrix(["N", "Q"], ["N", "N"])
    with pytest.raises(ValueError, match="X"):
        confusion_matrix(["N"], ["X"])


def test_confusion_matrix_rejects_length_mismatch():
    with pytest.raises(ValueError):
        confusion_matrix(["N", "N"], ["N"])


def test_per_class_metrics_match_hand_computation():
    m = per_class_metrics(HAND_CM)
    assert m.loc["N", "se"] == pytest.approx(50 / 55)
    assert m.loc["N", "ppv"] == pytest.approx(50 / 55)
    assert m.loc["N", "fpr"] == pytest.approx(5 / 35)
    assert m.loc["S", "se"] == pytest.approx(6 / 10)
    assert m.loc["S", "ppv"] == pytest.approx(6 / 9)
    assert m.loc["S", "fpr"] == pytest.approx(3 / 80)
    assert m.loc["V", "se"] == pytest.approx(18 / 20)
    assert m.loc["V", "ppv"] == pytest.approx(18 / 22)
    assert m.loc["V", "fpr"] == pytest.approx(4 / 70)
    assert m.loc["F", "se"] == pytest.approx(3 / 5)
    assert m.loc["F", "ppv"] == pytest.approx(3 / 4)
    assert m.loc["F", "fpr"] == pytest.approx(1 / 85)
    for cls, f1 in HAND_F1.items():
        assert m.loc[cls, "f1"] == pytest.approx(f1)
    assert m["support"].tolist() == [55, 10, 20, 5]


def test_macro_scores_match_hand_computation():
    assert macro_f1(HAND_CM) == pytest.approx(sum(HAND_F1.values()) / 4)
    nsv = (HAND_F1["N"] + HAND_F1["S"] + HAND_F1["V"]) / 3
    assert macro_f1(HAND_CM, classes=("N", "S", "V")) == pytest.approx(nsv)
    assert balanced_accuracy(HAND_CM) == pytest.approx((50 / 55 + 0.6 + 0.9 + 0.6) / 4)
    # Gorodkin's multiclass MCC: c = 77 correct, s = 90 beats,
    # sum(p*t) = 3575, sum(p^2) = 3606, sum(t^2) = 3550.
    expected_mcc = (77 * 90 - 3575) / math.sqrt((8100 - 3606) * (8100 - 3550))
    assert mcc(HAND_CM) == pytest.approx(expected_mcc)


def test_present_class_never_predicted_gets_f1_zero_not_nan():
    # S has 2 true beats but the model never predicts S.
    cm = np.array(
        [
            [10, 0, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 5, 0],
            [0, 0, 0, 0],
        ]
    )
    m = per_class_metrics(cm)
    assert m.loc["S", "f1"] == 0.0
    assert m.loc["S", "se"] == 0.0
    assert math.isnan(m.loc["S", "ppv"])  # nothing predicted as S, so PPV is undefined
    # S stays in the average with F1 = 0; F (no true beats) is left out.
    f1_n = 20 / 22
    assert macro_f1(cm) == pytest.approx((f1_n + 0.0 + 1.0) / 3)
    assert balanced_accuracy(cm) == pytest.approx((1.0 + 0.0 + 1.0) / 3)


def test_absent_class_with_false_positives_is_left_out_of_the_average():
    # No true F beats (like DS1 fold 4), but two V beats are predicted as F.
    cm = np.array(
        [
            [10, 0, 0, 0],
            [0, 4, 0, 0],
            [0, 0, 6, 2],
            [0, 0, 0, 0],
        ]
    )
    m = per_class_metrics(cm)
    assert m.loc["F", "support"] == 0
    assert math.isnan(m.loc["F", "se"])
    assert math.isnan(m.loc["F", "f1"])
    assert m.loc["F", "ppv"] == 0.0  # 2 predictions, none right
    assert m.loc["F", "fpr"] == pytest.approx(2 / 22)
    # The false positives still cost V: its recall and F1 drop.
    f1_v = 12 / (12 + 0 + 2)
    assert m.loc["V", "f1"] == pytest.approx(f1_v)
    assert macro_f1(cm) == pytest.approx((1.0 + 1.0 + f1_v) / 3)


def test_macro_f1_is_nan_when_no_requested_class_is_present():
    cm = np.zeros((4, 4), dtype=int)
    cm[0, 0] = 5
    assert math.isnan(macro_f1(cm, classes=("S", "V", "F")))


def test_mcc_is_zero_when_undefined():
    cm = np.zeros((4, 4), dtype=int)
    cm[0, 0] = 5  # only one class, all correct: MCC has a zero denominator
    assert mcc(cm) == 0.0


def test_agrees_with_sklearn_on_random_labels():
    rng = np.random.default_rng(0)
    classes = np.array(["N", "S", "V", "F"])
    y_true = classes[rng.choice(4, size=500, p=[0.7, 0.1, 0.15, 0.05])]
    y_pred = np.where(rng.random(500) < 0.7, y_true, classes[rng.integers(0, 4, 500)])
    cm = confusion_matrix(y_true, y_pred)

    present = [c for c in classes if (y_true == c).any()]
    assert macro_f1(cm) == pytest.approx(f1_score(y_true, y_pred, labels=present, average="macro"))
    assert balanced_accuracy(cm) == pytest.approx(balanced_accuracy_score(y_true, y_pred))
    assert mcc(cm) == pytest.approx(matthews_corrcoef(y_true, y_pred))


def test_score_predictions_returns_flat_dict():
    scores = score_predictions(*labels_from_cm(HAND_CM))
    assert scores["macro_f1"] == pytest.approx(sum(HAND_F1.values()) / 4)
    assert scores["accuracy"] == pytest.approx(77 / 90)
    assert scores["S_f1"] == pytest.approx(HAND_F1["S"])
    assert scores["n_beats"] == 90
    assert {"macro_f1_nsv", "balanced_accuracy", "mcc", "F_se", "N_fpr"} <= scores.keys()
