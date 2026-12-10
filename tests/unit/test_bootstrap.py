import numpy as np
import pytest

from ecg.bootstrap import (
    bootstrap_scores,
    difference_of_drops,
    group_confusions,
    paired_differences,
    percentile_interval,
    resample_counts,
)
from ecg.metrics import confusion_matrix, macro_f1


def toy_predictions(seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"r{i}" for i in range(8)], 50)
    y_true = rng.choice(["N", "S", "V"], size=len(groups), p=[0.8, 0.1, 0.1])
    flip = rng.random(len(groups)) < 0.2
    y_pred = np.where(flip, rng.choice(["N", "S", "V"], size=len(groups)), y_true)
    return y_true, y_pred, groups


def test_group_matrices_add_up_to_the_full_matrix():
    y_true, y_pred, groups = toy_predictions()
    names, matrices = group_confusions(y_true, y_pred, groups)
    assert len(names) == 8 and matrices.shape == (8, 4, 4)
    np.testing.assert_array_equal(matrices.sum(axis=0), confusion_matrix(y_true, y_pred))


def test_each_resample_draws_every_group_count_once_in_total():
    counts = resample_counts(n_groups=8, n_resamples=1000, seed=0)
    assert counts.shape == (1000, 8)
    assert (counts.sum(axis=1) == 8).all()
    np.testing.assert_array_equal(counts, resample_counts(8, 1000, seed=0))  # seeded
    # Each group is drawn once per resample on average.
    assert counts.mean() == pytest.approx(1.0)


def test_a_resample_is_the_weighted_sum_of_record_matrices():
    y_true, y_pred, groups = toy_predictions()
    names, matrices = group_confusions(y_true, y_pred, groups)
    counts = np.zeros((1, 8), dtype=int)
    counts[0, 2] = 3  # record r2 drawn three times
    counts[0, 5] = 5
    expected = macro_f1(3 * matrices[2] + 5 * matrices[5])
    assert bootstrap_scores(matrices, counts, macro_f1)[0] == pytest.approx(expected)


def test_paired_difference_of_a_model_with_itself_is_zero():
    y_true, y_pred, groups = toy_predictions()
    _, matrices = group_confusions(y_true, y_pred, groups)
    counts = resample_counts(8, 200, seed=1)
    np.testing.assert_array_equal(paired_differences(matrices, matrices, counts, macro_f1), 0.0)


def test_percentile_interval():
    values = np.arange(1001, dtype=float) / 1000  # 0.000 .. 1.000
    low, high = percentile_interval(values, level=0.95)
    assert low == pytest.approx(0.025) and high == pytest.approx(0.975)
    with_nan = np.append(values, np.nan)
    assert percentile_interval(with_nan, 0.95) == (low, high)


def test_records_of_the_same_patient_are_always_drawn_together():
    y_true, y_pred, records = toy_predictions()
    patients = np.array([f"p{int(r[1:]) // 2}" for r in records])  # r0, r1 -> p0, ...
    names, matrices = group_confusions(y_true, y_pred, patients)
    _, by_record = group_confusions(y_true, y_pred, records)
    assert list(names) == ["p0", "p1", "p2", "p3"]
    np.testing.assert_array_equal(matrices[1], by_record[2] + by_record[3])


def test_difference_of_drops_is_zero_when_both_models_agree():
    y_true, y_pred, groups = toy_predictions()
    _, first = group_confusions(y_true, y_pred, groups)
    y2, p2, g2 = toy_predictions(seed=5)
    _, second = group_confusions(y2, p2, g2)
    c1, c2 = resample_counts(8, 300, seed=0), resample_counts(8, 300, seed=1)
    deltas = difference_of_drops(first, second, first, second, c1, c2, macro_f1)
    np.testing.assert_array_equal(deltas, 0.0)


def test_difference_of_drops_matches_the_hand_computation():
    y_true, y_pred, groups = toy_predictions()
    _, a1 = group_confusions(y_true, y_pred, groups)
    _, b1 = group_confusions(y_true, y_true, groups)  # B is perfect on the first set
    y2, p2, g2 = toy_predictions(seed=5)
    _, a2 = group_confusions(y2, p2, g2)
    _, b2 = group_confusions(y2, y2, g2)
    c1, c2 = resample_counts(8, 50, seed=0), resample_counts(8, 50, seed=1)
    deltas = difference_of_drops(a1, a2, b1, b2, c1, c2, macro_f1)
    r = 7
    expected = (
        macro_f1(np.einsum("g,gij->ij", c1[r], a1)) - macro_f1(np.einsum("g,gij->ij", c2[r], a2))
    ) - 0.0
    assert deltas[r] == pytest.approx(expected)


def test_the_two_test_sets_are_drawn_independently():
    assert not np.array_equal(resample_counts(22, 100, seed=0), resample_counts(22, 100, seed=1))
