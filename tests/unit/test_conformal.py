import numpy as np
import pandas as pd
import pytest

from ecg.conformal import (
    class_index,
    class_thresholds,
    conformal_quantile,
    lac_scores,
    low_confidence,
    marginal_threshold,
    prediction_sets,
    set_summary,
)


def test_quantile_is_the_finite_sample_rank():
    scores = np.arange(1, 10) / 10  # n = 9
    assert conformal_quantile(scores, 0.1) == pytest.approx(0.9)  # rank ceil(10 * 0.9) = 9
    assert conformal_quantile(scores, 0.2) == pytest.approx(0.8)  # rank 8
    assert conformal_quantile(scores[:5], 0.1) == 1.0  # rank 6 > 5: class always in the set


def test_lac_score_is_one_minus_true_class_probability():
    proba = np.array([[0.7, 0.2, 0.1, 0.0], [0.1, 0.1, 0.5, 0.3]])
    np.testing.assert_allclose(lac_scores(proba, np.array([0, 3])), [0.3, 0.7])


def test_class_thresholds_use_only_that_class():
    proba = np.array(
        [
            [0.9, 0.1, 0, 0],
            [0.8, 0.2, 0, 0],
            [0.4, 0.6, 0, 0],
            [0.7, 0.3, 0, 0],
            [0.1, 0, 0.9, 0],
            [0, 0, 0.2, 0.8],
        ]
    )
    y = np.array([0, 0, 1, 1, 2, 3])
    q = class_thresholds(proba, y, alpha=0.5)
    # class 0 scores 0.1, 0.2 -> rank ceil(3 * 0.5) = 2 -> 0.2; class 1 scores 0.4, 0.7 -> 0.7
    np.testing.assert_allclose(q[:2], [0.2, 0.7])
    with pytest.raises(ValueError):
        class_thresholds(proba[:4], y[:4], alpha=0.5)  # no V or F beats


def test_marginal_threshold_is_shared_by_all_classes():
    proba = np.array([[0.9, 0.1, 0, 0], [0.2, 0.8, 0, 0], [0.5, 0.0, 0.5, 0]])
    q = marginal_threshold(proba, np.array([0, 1, 2]), alpha=0.5)
    assert np.all(q == q[0]) and q[0] == pytest.approx(0.2)  # scores 0.1, 0.2, 0.5 -> rank 2


def test_a_class_is_in_the_set_at_its_threshold():
    proba = np.array([[0.75, 0.25, 0.0, 0.0]])
    sets = prediction_sets(proba, np.array([0.25, 0.5, 0.5, 0.5]))
    np.testing.assert_array_equal(sets, [[True, False, False, False]])


def test_mondrian_sets_reach_coverage_on_new_exchangeable_beats():
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([2, 1, 1, 0.5], size=40_000)
    y = np.array([rng.choice(4, p=p) for p in proba])
    fit, test = slice(0, 20_000), slice(20_000, None)
    sets = prediction_sets(proba[test], class_thresholds(proba[fit], y[fit], alpha=0.1))
    summary = set_summary(sets, y[test])
    for name in "NSVF":
        assert summary[f"coverage_{name}"] > 0.88


def test_empty_sets_are_misses_and_low_confidence():
    sets = np.array(
        [[True, False, False, False], [False, False, False, False], [True, True, False, False]]
    )
    y = np.array([0, 0, 1])
    np.testing.assert_array_equal(low_confidence(sets), [False, True, True])
    summary = set_summary(sets, y)
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["coverage_N"] == pytest.approx(1 / 2)
    assert summary["share_empty"] == pytest.approx(1 / 3)
    assert summary["share_low_confidence"] == pytest.approx(2 / 3)
    assert summary["mean_set_size"] == pytest.approx(1.0)
    assert summary["share_sets_with_S"] == pytest.approx(1 / 3)
    assert np.isnan(summary["coverage_F"])


def test_class_index_refuses_q_beats():
    np.testing.assert_array_equal(class_index(pd.Series(["N", "F", "V", "S"])), [0, 3, 2, 1])
    with pytest.raises(ValueError):
        class_index(pd.Series(["N", "Q"]))
