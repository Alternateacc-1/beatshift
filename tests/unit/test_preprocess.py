import numpy as np
import pandas as pd
import pytest
from scipy.signal import resample_poly

from ecg.config import load_config
from ecg.data.records import resampled_length
from ecg.preprocess import (
    bandpass,
    beat_windows,
    edge_drop_counts,
    edge_drop_reasons,
    robust_scale,
    snap_peaks,
    snap_radius,
    snap_shift_summary,
)

CFG = load_config().signal  # 360 Hz, window 90 + 162, snap radius 18


def sine(freq_hz, seconds=10.0, fs=360):
    t = np.arange(int(seconds * fs)) / fs
    return np.sin(2 * np.pi * freq_hz * t)


def test_snap_radius_is_18_samples_at_360_hz():
    assert snap_radius(CFG) == 18


def test_offline_filter_passes_10_hz_without_phase_shift_and_removes_dc():
    x = sine(10.0) + 2.0
    y = bandpass(x, CFG, "offline")
    middle = slice(1000, 2600)  # away from the record edges
    np.testing.assert_allclose(y[middle], x[middle] - 2.0, atol=0.02)


def test_causal_filter_never_looks_ahead():
    x = sine(10.0)
    changed = x.copy()
    changed[2000:] += 5.0
    np.testing.assert_array_equal(
        bandpass(x, CFG, "causal")[:2000], bandpass(changed, CFG, "causal")[:2000]
    )
    # The zero-phase filter does use the future, which is why it is offline only.
    assert not np.allclose(
        bandpass(x, CFG, "offline")[:2000], bandpass(changed, CFG, "offline")[:2000]
    )


def test_unknown_pipeline_raises():
    with pytest.raises(ValueError):
        bandpass(sine(10.0), CFG, "online")


def test_edge_reasons_drop_first_last_and_windows_that_could_cross():
    # Margins: 90 + 18 = 108 before, 162 + 18 = 180 after.
    samples = np.array([50, 107, 108, 500, 819, 820, 990])
    reasons = edge_drop_reasons(samples, n_samples=1000, cfg=CFG)
    assert reasons.tolist() == [
        "first_last",
        "window",  # 107 - 108 < 0
        "kept",  # 108 - 108 = 0
        "kept",
        "kept",  # 819 + 180 = 999 < 1000
        "window",  # 820 + 180 = 1000, not < 1000
        "first_last",
    ]


def test_snap_moves_to_a_positive_peak():
    filtered = np.zeros(200)
    filtered[105] = 1.0
    snapped, on_boundary = snap_peaks(filtered, np.array([100]), radius=18)
    assert snapped.tolist() == [105]
    assert on_boundary.tolist() == [False]


def test_snap_uses_absolute_value_for_inverted_beats():
    filtered = np.zeros(200)
    filtered[96] = -2.0  # inverted QRS, e.g. many V beats
    filtered[103] = 0.5  # small positive bump
    snapped, _ = snap_peaks(filtered, np.array([100]), radius=18)
    assert snapped.tolist() == [96]


def test_snap_keeps_annotation_when_maximum_is_on_the_boundary():
    filtered = np.linspace(0.0, 1.0, 200)  # rises steadily, so the max is at +radius
    snapped, on_boundary = snap_peaks(filtered, np.array([100]), radius=18)
    assert snapped.tolist() == [100]
    assert on_boundary.tolist() == [True]


def test_snap_refuses_beats_too_close_to_the_edge():
    with pytest.raises(ValueError):
        snap_peaks(np.zeros(200), np.array([10]), radius=18)


def test_robust_scale_is_the_mad():
    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])  # median 3, |x - 3| = 2,1,0,1,97
    assert robust_scale(x) == 1.0


def test_windows_are_centred_median_free_and_scaled():
    filtered = np.random.default_rng(0).normal(size=2000)
    filtered[500] = 50.0
    windows = beat_windows(filtered, np.array([500, 1000]), CFG, scale=2.0)
    assert windows.shape == (2, 252)
    np.testing.assert_allclose(np.median(windows, axis=1), 0.0, atol=1e-12)
    raw = filtered[500 - 90 : 500 + 162]
    np.testing.assert_allclose(windows[0], (raw - np.median(raw)) / 2.0)
    assert windows[0].argmax() == 90  # the peak sits at index 90


@pytest.mark.parametrize("n", [462600, 1000, 1001, 257])
def test_resampled_length_matches_resample_poly(n):
    assert resampled_length(n, 257, 360) == len(resample_poly(np.zeros(n), 360, 257))
    assert resampled_length(n, 360, 360) == n


def test_edge_drop_counts_per_split_and_class():
    table = pd.DataFrame(
        {
            "db": "mitdb",
            "record": ["a"] * 4 + ["b"] * 3,
            "split": ["DS1"] * 4 + ["DS2"] * 3,
            "sample": [50, 300, 600, 950, 200, 500, 800],
            "aami_class": ["N", "V", "Q", "N", "S", "N", "F"],
        }
    )
    lengths = {("mitdb", "a"): 1000, ("mitdb", "b"): 1000}
    counts = edge_drop_counts(table, lengths, CFG)
    assert counts.loc[("DS1", "N")].tolist() == [
        2,
        2,
        0,
        0,
        2,
    ]  # total, first_last, window, kept, dropped
    assert counts.loc[("DS1", "V")].tolist() == [1, 0, 0, 1, 0]
    assert counts.loc[("DS1", "Q")].tolist() == [1, 0, 0, 1, 0]
    assert counts.loc[("DS2", "S")].tolist() == [1, 1, 0, 0, 1]
    assert counts.loc[("DS2", "F")].tolist() == [1, 1, 0, 0, 1]
    assert counts.loc[("DS1", "F")].tolist() == [0, 0, 0, 0, 0]  # zero rows are kept


def test_snap_shift_summary_in_ms():
    shifts = pd.DataFrame(
        {
            "pipeline": "offline",
            "aami_class": ["N", "N", "N", "V"],
            "shift": [0, 3, -3, 0],
            "on_boundary": [False, False, False, True],
        }
    )
    summary = snap_shift_summary(shifts, fs=360)
    assert summary.loc[("offline", "N"), "median_abs_shift_ms"] == pytest.approx(
        3 * 1000 / 360, abs=0.01
    )
    assert summary.loc[("offline", "V"), "pct_at_boundary"] == 100.0
    assert summary.loc[("offline", "N"), "n_beats"] == 3


def test_edge_reasons_refuse_beats_out_of_time_order():
    with pytest.raises(ValueError):
        edge_drop_reasons(np.array([500, 300, 700]), n_samples=1000, cfg=CFG)
