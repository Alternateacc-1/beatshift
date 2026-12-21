import numpy as np
import pytest

from ecg.data.records import Record
from ecg.stage2.noise import (
    noise_gain,
    noise_power,
    noise_segment,
    noisy_record,
    record_offsets,
    signal_power,
    trimmed_mean,
)

FS = 360


def test_trimmed_mean_drops_five_percent_each_end():
    values = np.r_[np.full(90, 1.0), np.full(5, -100.0), np.full(5, 100.0)]
    assert trimmed_mean(values) == 1.0


def test_signal_power_is_peak_to_peak_squared_over_eight():
    signal = np.zeros(FS * 400)
    samples = np.arange(1, 350) * FS
    signal[samples] = 2.0  # peak-to-peak 2 mV around every beat
    s = signal_power(signal, samples, np.ones(len(samples), bool), FS)
    assert s == pytest.approx(2.0**2 / 8)


def test_only_normal_beats_and_the_first_300_count():
    signal = np.zeros(FS * 700)
    samples = np.arange(1, 650) * FS
    signal[samples[:300]] = 1.0
    signal[samples[300:]] = 5.0  # beats after the first 300 normal ones are not measured
    is_normal = np.ones(len(samples), bool)
    is_normal[:10] = False
    signal[samples[:10]] = 50.0  # non-normal beats are not measured either
    assert signal_power(signal, samples, is_normal, FS) == pytest.approx(1.0 / 8)


def test_noise_power_removes_each_chunk_mean():
    rng = np.random.default_rng(0)
    noise = rng.normal(scale=0.5, size=FS * 400) + np.repeat(rng.normal(size=400), FS)
    assert noise_power(noise, FS) == pytest.approx(0.25, rel=0.05)


def test_the_gain_reaches_the_target_snr():
    for snr in (24, 6, 0):
        a = noise_gain(2.0, 0.3, snr)
        assert 10 * np.log10(2.0 / (a**2 * 0.3)) == pytest.approx(snr)


def test_the_noise_wraps_around_the_end():
    noise = np.arange(10.0)
    np.testing.assert_array_equal(noise_segment(noise, 8, 4), [8, 9, 0, 1])


def test_offsets_are_fixed_by_the_seed_and_record_order():
    a = record_offsets(["101", "106"], 650000)
    assert a == record_offsets(["101", "106"], 650000)
    assert all(0 <= v < 650000 for v in a.values())


def test_noise_is_added_without_moving_the_beats():
    rec = Record("mitdb", "101", FS, np.zeros(20), np.array([5, 15]), np.array(["N", "N"]))
    out = noisy_record(rec, np.ones(8), start=3, gain=0.5)
    np.testing.assert_array_equal(out.signal, np.full(20, 0.5))
    np.testing.assert_array_equal(out.beat_samples, rec.beat_samples)
    np.testing.assert_array_equal(rec.signal, np.zeros(20))
