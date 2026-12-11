import numpy as np

from ecg.benchmark import milliseconds, synthetic_fast_strip
from ecg.rpeaks import detect_peaks


def test_synthetic_fast_strip_has_one_qrs_per_beat_at_the_set_rate():
    signal = synthetic_fast_strip(fs=360, seconds=60, bpm=220)
    peaks = detect_peaks(signal, 360)
    assert abs(len(peaks) - 220) <= 3
    assert abs(np.median(np.diff(peaks)) - 360 * 60 / 220) <= 2


def test_milliseconds_returns_percentiles_and_the_last_result():
    calls = []
    p50, p95, result = milliseconds(lambda: calls.append(1) or len(calls), repeats=4)
    assert 0 <= p50 <= p95
    assert result == 4 and len(calls) == 4
