import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from ecg.calibrate import (
    ece,
    ensemble_proba,
    fit_temperature,
    nll,
    reliability_table,
    seed_averaged_predictions,
)
from ecg.cv import LOGIT_COLUMNS, PROB_COLUMNS


def sampled(true_temperature, n=20000, seed=0):
    """Logits and labels drawn from softmax(logits / true_temperature)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=3.0, size=(n, 4))
    p = softmax(logits / true_temperature, axis=1)
    y = np.array([rng.choice(4, p=row) for row in p])
    return logits, y


@pytest.mark.parametrize("true_temperature", [0.5, 1.0, 2.0])
def test_fit_temperature_recovers_the_true_temperature(true_temperature):
    logits, y = sampled(true_temperature)
    assert fit_temperature(logits, y) == pytest.approx(true_temperature, rel=0.05)


def test_temperature_lowers_nll_and_keeps_the_predictions():
    logits, y = sampled(2.0)
    t = fit_temperature(logits, y)
    assert nll(logits, y, t) < nll(logits, y)
    np.testing.assert_array_equal((logits / t).argmax(axis=1), logits.argmax(axis=1))


def test_ece_by_hand():
    # Two bins with 15 bins: confidence 0.9 (2 beats, 1 correct) and 0.6 (2 beats, 2 correct).
    proba = np.array([[0.9, 0.1, 0, 0], [0.9, 0.1, 0, 0], [0.6, 0.4, 0, 0], [0.4, 0.6, 0, 0]])
    y = np.array([0, 1, 0, 1])
    # |0.5 - 0.9| * 2/4 + |1.0 - 0.6| * 2/4 = 0.4
    assert ece(proba, y, n_bins=15) == pytest.approx(0.4)
    table = reliability_table(proba, y, n_bins=15)
    assert table["count"].sum() == 4
    assert table["count"][13] == 2  # 0.9 * 15 = 13.5 -> bin 13


def test_ece_is_small_when_calibrated():
    logits, y = sampled(1.0, n=50000)
    assert ece(softmax(logits, axis=1), y, n_bins=15) < 0.01


def test_temperature_is_applied_per_member_before_averaging():
    rng = np.random.default_rng(1)
    members = rng.normal(scale=4.0, size=(15, 10, 4))
    t = 1.7
    expected = np.mean([softmax(m / t, axis=1) for m in members], axis=0)
    np.testing.assert_allclose(ensemble_proba(members, t), expected)
    # Not the same as scaling the averaged output.
    averaged_then_scaled = softmax(np.log(softmax(members, axis=2).mean(axis=0)) / t, axis=1)
    assert not np.allclose(ensemble_proba(members, t), averaged_then_scaled)
    np.testing.assert_allclose(ensemble_proba(members, t).sum(axis=1), 1.0)


def oof_rows(seed, order, logits):
    return pd.DataFrame(
        {
            "record": ["a", "a", "b"],
            "sample": [10, 20, 5],
            "aami_class": ["N", "S", "V"],
            "seed": seed,
            **{c: logits[:, i] for i, c in enumerate(LOGIT_COLUMNS)},
        }
    ).iloc[order]


def test_seed_averaging_uses_the_ensemble_rule_on_matching_beats():
    rng = np.random.default_rng(2)
    l0, l1 = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    # Seed 1's rows arrive in a different order; they must still be matched by beat.
    oof = pd.concat([oof_rows(0, [0, 1, 2], l0), oof_rows(1, [2, 0, 1], l1)])
    out = seed_averaged_predictions(oof, temperature=2.0)
    expected = (softmax(l0 / 2.0, axis=1) + softmax(l1 / 2.0, axis=1)) / 2
    np.testing.assert_allclose(out[PROB_COLUMNS].to_numpy(), expected)
    assert out["record"].tolist() == ["a", "a", "b"]
    assert out["pred"].tolist() == list(np.array(["N", "S", "V", "F"])[expected.argmax(axis=1)])


def test_seed_averaging_refuses_seeds_with_different_beats():
    rng = np.random.default_rng(3)
    other = oof_rows(1, [0, 1, 2], rng.normal(size=(3, 4)))
    other.loc[2, "sample"] = 6
    oof = pd.concat([oof_rows(0, [0, 1, 2], rng.normal(size=(3, 4))), other])
    with pytest.raises(ValueError):
        seed_averaged_predictions(oof, temperature=1.0)
