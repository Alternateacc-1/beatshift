import numpy as np
import pandas as pd
import pytest
from scipy.signal import resample_poly

from ecg.config import load_config
from ecg.data.records import resampled_length
from ecg.preprocess import (
    bandpass,
    beat_windows,
    causal_scale,
    central_crop,
    check_settled,
    edge_drop_counts,
    edge_drop_reasons,
    robust_scale,
    settle_sample,
    snap_peaks,
    snap_radius,
    snap_shift_summary,
    warmup_samples,
)

CFG = load_config().signal  # 360 Hz, window 90 + 162, snap radius 18, shift margin 5
CAUSAL = load_config().causal  # settle 5 s + 2 s history: beats before sample 2520 skipped
NO_WARMUP = CAUSAL.model_copy(update={"filter_settle_s": 0.0, "min_history_s": 0.0})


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
    # Margins: 90 + 5 + 18 = 113 before, 162 + 5 + 18 = 185 after.
    samples = np.array([50, 112, 113, 500, 814, 815, 990])
    reasons = edge_drop_reasons(samples, n_samples=1000, sig=CFG, causal=NO_WARMUP)
    assert reasons.tolist() == [
        "first_last",
        "window",  # 112 - 113 < 0
        "kept",  # 113 - 113 = 0
        "kept",
        "kept",  # 814 + 185 = 999 < 1000
        "window",  # 815 + 185 = 1000, not < 1000
        "first_last",
    ]


def test_warmup_is_settle_time_plus_history():
    assert warmup_samples(CFG, CAUSAL) == 2520  # (5 s + 2 s) * 360 Hz


def test_edge_reasons_skip_beats_before_the_warmup_sample():
    samples = np.array([300, 1000, 2519, 2520, 5000, 9000])
    reasons = edge_drop_reasons(samples, n_samples=10000, sig=CFG, causal=CAUSAL)
    assert reasons.tolist() == ["first_last", "warmup", "warmup", "kept", "kept", "first_last"]


def test_worst_case_widened_window_after_snapping_stays_inside_the_record():
    # A beat right at the edge-rule limits, snapped the furthest possible (17 samples).
    n, margin = 1000, CFG.shift_margin
    first, last = 113, 1000 - 186
    reasons = edge_drop_reasons(np.array([0, first, last, 999]), n, CFG, NO_WARMUP)
    assert reasons.tolist() == ["first_last", "kept", "kept", "first_last"]
    peaks = np.array([first - 17, last + 17])
    windows = beat_windows(np.ones(n), peaks, CFG, scale=1.0, margin=margin)
    assert windows.shape == (2, 252 + 2 * margin)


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


def test_windows_refuse_indices_outside_the_record():
    filtered = np.zeros(1000)
    with pytest.raises(ValueError):
        beat_windows(filtered, np.array([94]), CFG, scale=1.0, margin=5)  # 94 - 95 < 0
    with pytest.raises(ValueError):
        beat_windows(filtered, np.array([1000 - 166]), CFG, scale=1.0, margin=5)
    beat_windows(filtered, np.array([95, 1000 - 167]), CFG, scale=1.0, margin=5)


def test_widened_windows_have_the_same_central_crop():
    filtered = np.random.default_rng(1).normal(size=3000)
    peaks = np.array([400, 1500, 2500])
    plain = beat_windows(filtered, peaks, CFG, scale=2.0)
    wide = beat_windows(filtered, peaks, CFG, scale=2.0, margin=5)
    assert wide.shape == (3, 262)
    np.testing.assert_array_equal(central_crop(wide, 5), plain)


def test_windows_accept_one_scale_per_beat():
    filtered = np.random.default_rng(2).normal(size=3000)
    peaks = np.array([400, 1500])
    one = beat_windows(filtered, peaks, CFG, scale=1.0)
    per_beat = beat_windows(filtered, peaks, CFG, scale=np.array([2.0, 4.0]))
    np.testing.assert_allclose(per_beat, one / np.array([[2.0], [4.0]]))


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
    one_second = NO_WARMUP.model_copy(update={"min_history_s": 1.0})  # warm-up sample 360
    counts = edge_drop_counts(table, lengths, CFG, one_second)
    # columns: total, first_last, warmup, window, kept, dropped
    assert counts.loc[("DS1", "N")].tolist() == [2, 2, 0, 0, 0, 2]
    assert counts.loc[("DS1", "V")].tolist() == [1, 0, 1, 0, 0, 1]  # 300 < 360
    assert counts.loc[("DS1", "Q")].tolist() == [1, 0, 0, 0, 1, 0]
    assert counts.loc[("DS2", "S")].tolist() == [1, 1, 0, 0, 0, 1]
    assert counts.loc[("DS2", "N")].tolist() == [1, 0, 0, 0, 1, 0]
    assert counts.loc[("DS2", "F")].tolist() == [1, 1, 0, 0, 0, 1]
    assert counts.loc[("DS1", "F")].tolist() == [0, 0, 0, 0, 0, 0]  # zero rows are kept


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
        edge_drop_reasons(np.array([500, 300, 700]), 1000, CFG, CAUSAL)


def test_causal_scale_is_the_mad_of_the_settled_past():
    filtered = np.random.default_rng(3).normal(size=10000) * np.linspace(1, 3, 10000)
    peaks = np.array([2600, 6000])
    scale = causal_scale(filtered, peaks, CFG, CAUSAL)
    # Settle at 1800 (5 s); the 10 s range reaches back 3600 samples.
    assert scale.tolist() == [robust_scale(filtered[1800:2600]), robust_scale(filtered[2400:6000])]


def test_causal_scale_never_uses_the_beat_or_later_signal():
    filtered = np.random.default_rng(4).normal(size=10000)
    changed = filtered.copy()
    changed[6000:] *= 10.0
    peaks = np.array([3000, 6000])
    np.testing.assert_array_equal(
        causal_scale(filtered, peaks, CFG, CAUSAL), causal_scale(changed, peaks, CFG, CAUSAL)
    )


def test_causal_scale_refuses_a_beat_without_settled_signal_before_it():
    with pytest.raises(ValueError):
        causal_scale(np.ones(5000), np.array([1800]), CFG, CAUSAL)


def test_check_settled_refuses_a_range_starting_before_the_settle_sample():
    assert settle_sample(CFG, CAUSAL) == 1800
    check_settled(np.array([1800, 2000]), 1800, "window")
    with pytest.raises(ValueError):
        check_settled(np.array([1799, 2000]), 1800, "window")


def test_windows_refuse_a_zero_or_missing_scale():
    filtered = np.random.default_rng(5).normal(size=2000)
    for bad in (0.0, np.nan, np.array([1.0, 0.0])):
        with pytest.raises(ValueError):
            beat_windows(filtered, np.array([500, 1000]), CFG, scale=bad)
