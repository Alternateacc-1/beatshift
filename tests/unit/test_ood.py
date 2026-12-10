import numpy as np
import pandas as pd
import pytest

from ecg.ood import (
    SIGNALS,
    beat_signals,
    fit_bands,
    leave_one_record_out_shares,
    noise_index,
    out_of_range,
    record_shares,
    record_threshold,
)

PEAK, HALF = 90, 36


def test_noise_index_ignores_the_qrs_region_exactly():
    rng = np.random.default_rng(1)
    qrs = slice(PEAK - HALF, PEAK + HALF + 1)
    only_inside = np.zeros((1, 252))
    only_inside[0, qrs] = rng.normal(size=2 * HALF + 1)  # flat outside peak ± half_width
    assert noise_index(only_inside, PEAK, HALF)[0] == 0.0

    window = rng.normal(size=(1, 252))
    changed = window.copy()
    changed[0, qrs] += rng.normal(scale=20.0, size=2 * HALF + 1)
    np.testing.assert_array_equal(noise_index(changed, PEAK, HALF), noise_index(window, PEAK, HALF))

    after = np.zeros((1, 252))
    after[0, PEAK + HALF + 1 :] = rng.normal(size=252 - PEAK - HALF - 1)
    assert noise_index(after, PEAK, HALF)[0] > 0.1


def test_noise_index_is_zero_for_a_clean_ramp_and_grows_with_noise():
    ramp = np.tile(np.linspace(0, 1, 252), (2, 1))
    ramp[1] += np.random.default_rng(2).normal(scale=0.1, size=252)
    low, high = noise_index(ramp, PEAK, HALF)
    assert low == pytest.approx(0.0, abs=1e-12) and high > 0.01


def test_beat_signals_need_one_finite_window_per_row():
    features = pd.DataFrame(
        {"causal_rr_prev": [0.8, 0.9], "causal_scale_mv": [0.1, 0.2], "causal_r_amp": [5.0, 6.0]}
    )
    windows = np.random.default_rng(3).normal(size=(2, 252))
    assert list(beat_signals(features, windows, PEAK, HALF).columns) == SIGNALS
    with pytest.raises(ValueError):
        beat_signals(features, windows[:1], PEAK, HALF)
    features.loc[0, "causal_rr_prev"] = np.nan
    with pytest.raises(ValueError):
        beat_signals(features, windows, PEAK, HALF)


def test_bands_and_out_of_range():
    signals = pd.DataFrame({"a": np.arange(101.0), "b": np.zeros(101)})
    bands = fit_bands(signals, 10, 90)
    np.testing.assert_allclose(bands["low"], [10.0, 0.0])
    np.testing.assert_allclose(bands["high"], [90.0, 0.0])
    new = pd.DataFrame({"a": [50.0, 5.0, 50.0], "b": [0.0, 0.0, 1.0]})
    np.testing.assert_array_equal(out_of_range(new, bands), [False, True, True])


def test_a_held_out_record_never_shapes_its_own_bands():
    rng = np.random.default_rng(4)
    normal = rng.normal(size=(300, 1))
    odd = rng.normal(loc=10.0, size=(100, 1))  # record "c" sits far from the others
    signals = pd.DataFrame(np.vstack([normal, odd]), columns=["a"])
    records = pd.Series(["a"] * 150 + ["b"] * 150 + ["c"] * 100)
    loro = leave_one_record_out_shares(signals, records, 0.5, 99.5)
    in_sample = record_shares(signals, records, fit_bands(signals, 0.5, 99.5))
    assert loro["c"] == 1.0 and in_sample["c"] < 1.0
    assert list(loro.index) == ["a", "b", "c"]


def test_record_threshold_is_a_linear_percentile():
    shares = pd.Series(np.arange(22) / 100)
    assert record_threshold(shares, 95) == pytest.approx(np.percentile(np.arange(22) / 100, 95))
    assert record_threshold(pd.Series([0.0, 0.1]), 50) == pytest.approx(0.05)
