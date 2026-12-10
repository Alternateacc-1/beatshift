import numpy as np
from synthetic import synthetic_record

import ecg.eval_features as ef
from ecg.config import load_config
from ecg.data.beats import record_beats
from ecg.features import record_features

CONFIG = load_config()


def _record_and_beats(seconds=40):
    rec = synthetic_record(seconds=seconds)
    return rec, record_beats(rec, "s1", "DS1")


def test_same_features_and_windows_as_record_features():
    rec, beats = _record_and_beats()
    table, windows, reasons = ef.beat_features(beats, rec.signal, CONFIG)
    expected_table, expected_windows = record_features(beats, rec, CONFIG)

    assert table.equals(expected_table)
    for pipeline, expected in expected_windows.items():
        assert np.array_equal(windows[pipeline], expected)
    assert ef.SCALE_DROP not in set(reasons)
    assert (reasons == "kept").sum() == len(table)


def test_a_beat_with_a_zero_causal_scale_is_dropped(monkeypatch):
    rec, beats = _record_and_beats()
    real_scale = ef.causal_scale

    def scale_with_a_zero(filtered, peaks, sig, causal):
        scale = real_scale(filtered, peaks, sig, causal)
        scale[3] = 0.0
        return scale

    monkeypatch.setattr(ef, "causal_scale", scale_with_a_zero)
    table, windows, reasons = ef.beat_features(beats, rec.signal, CONFIG)

    kept_before = np.flatnonzero(
        ef.edge_drop_reasons(
            beats["sample"].to_numpy(), len(rec.signal), CONFIG.signal, CONFIG.causal
        )
        == "kept"
    )
    assert reasons[kept_before[3]] == ef.SCALE_DROP
    assert (reasons == ef.SCALE_DROP).sum() == 1
    assert beats["sample"].iloc[kept_before[3]] not in set(table["sample"])
    assert len(table) == len(kept_before) - 1 == len(windows["causal"])


def test_rr_still_uses_the_dropped_beat_as_a_neighbour(monkeypatch):
    rec, beats = _record_and_beats()
    monkeypatch.setattr(
        ef, "usable_scale", lambda signal, samples, config: np.arange(len(samples)) != 3
    )
    table, _, reasons = ef.beat_features(beats, rec.signal, CONFIG)
    dropped = np.flatnonzero(reasons == ef.SCALE_DROP)[0]
    after = table[table["sample"] == beats["sample"].iloc[dropped + 1]]
    gap = (beats["sample"].iloc[dropped + 1] - beats["sample"].iloc[dropped]) / rec.fs
    assert after["rr_prev"].iloc[0] == gap


def test_a_record_with_missing_samples_drops_every_beat_without_crashing():
    rec, beats = _record_and_beats()
    signal = rec.signal.copy()
    signal[20 * rec.fs : 21 * rec.fs] = np.nan
    table, windows, reasons = ef.beat_features(beats, signal, CONFIG)

    # The zero-phase filter spreads the gap over the whole record, so no beat is usable.
    assert len(table) == 0 and windows["causal"].shape[0] == 0
    assert set(reasons) <= {"first_last", "warmup", ef.SCALE_DROP}
    assert (reasons == ef.SCALE_DROP).any()
