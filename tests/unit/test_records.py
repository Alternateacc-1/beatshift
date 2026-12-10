import numpy as np
import pytest
import wfdb

from ecg.data.records import read_record, resample


def write_record(directory, name, fs, sig_names, signals, ann_samples, ann_symbols):
    wfdb.wrsamp(
        name,
        fs=fs,
        units=["mV"] * len(sig_names),
        sig_name=sig_names,
        p_signal=signals,
        fmt=["16"] * len(sig_names),
        write_dir=str(directory),
    )
    wfdb.wrann(name, "atr", np.asarray(ann_samples), ann_symbols, write_dir=str(directory))


def test_resample_moves_beats_with_the_signal():
    fs, target = 257, 360
    signal = np.zeros(2570)
    peaks = np.array([100, 901, 2000])
    signal[peaks] = 1.0
    new_signal, new_peaks = resample(signal, peaks, fs, target)
    assert len(new_signal) == 3600
    assert new_peaks.tolist() == np.round(peaks * target / fs).astype(int).tolist()
    for p in new_peaks:
        window = new_signal[p - 3 : p + 4]
        assert abs(int(np.argmax(window)) - 3) <= 1


def test_resample_maps_first_and_last_sample_inside_the_signal():
    new_signal, new_peaks = resample(np.zeros(257), np.array([0, 256]), 257, 360)
    assert new_peaks.tolist() == [0, 359]
    assert len(new_signal) == 360


def test_resample_fails_loudly_on_an_index_past_the_end():
    with pytest.raises(AssertionError):
        resample(np.zeros(257), np.array([300]), 257, 360)


@pytest.fixture
def swapped_lead_record(tmp_path):
    """A two-lead record with MLII stored second, like MIT-BIH record 114."""
    n = 3600
    v5 = np.full(n, -1.0)
    mlii = np.full(n, 2.0)
    db_dir = tmp_path / "mitdb"
    db_dir.mkdir()
    write_record(
        db_dir,
        "999",
        360,
        ["V5", "MLII"],
        np.column_stack([v5, mlii]),
        [10, 400, 800, 1200, 1600],
        ["+", "N", "V", "~", "A"],
    )
    return tmp_path


def test_read_record_picks_mlii_by_name(swapped_lead_record):
    rec = read_record("mitdb", "999", swapped_lead_record, target_fs=360)
    assert rec.signal.ndim == 1
    np.testing.assert_allclose(rec.signal, 2.0)


def test_read_record_drops_non_beat_annotations(swapped_lead_record):
    rec = read_record("mitdb", "999", swapped_lead_record, target_fs=360)
    assert rec.beat_samples.tolist() == [400, 800, 1600]
    assert rec.beat_symbols.tolist() == ["N", "V", "A"]


def test_read_record_drops_beats_annotated_outside_the_signal(tmp_path, monkeypatch):
    db_dir = tmp_path / "incartdb"
    db_dir.mkdir()
    write_record(db_dir, "I98", 257, ["I", "II"], np.zeros((2570, 2)), [5, 257, 1285], ["N"] * 3)

    real_reader = wfdb.read_annotations

    def shifted_reader(*args, **kwargs):
        ann = real_reader(*args, **kwargs)
        ann.sample = ann.sample - 10  # first beat now sits at -5, as in INCART I04
        return ann

    monkeypatch.setattr(wfdb, "read_annotations", shifted_reader)
    rec = read_record("incartdb", "I98", tmp_path, target_fs=360)
    assert rec.beat_samples.tolist() == [np.round(247 * 360 / 257), np.round(1275 * 360 / 257)]


def test_read_record_drops_beats_annotated_past_the_end(tmp_path, monkeypatch):
    db_dir = tmp_path / "mitdb"
    db_dir.mkdir()
    write_record(db_dir, "997", 360, ["MLII", "V1"], np.zeros((720, 2)), [100, 500], ["N", "V"])

    real_reader = wfdb.read_annotations

    def reader_with_extra_beats(*args, **kwargs):
        ann = real_reader(*args, **kwargs)
        ann.sample = np.append(ann.sample, [720, 900])
        ann.symbol = list(ann.symbol) + ["N", "N"]
        return ann

    monkeypatch.setattr(wfdb, "read_annotations", reader_with_extra_beats)
    rec = read_record("mitdb", "997", tmp_path, target_fs=360)
    assert rec.beat_samples.tolist() == [100, 500]


def test_read_record_fails_when_lead_is_missing(tmp_path):
    db_dir = tmp_path / "mitdb"
    db_dir.mkdir()
    write_record(db_dir, "998", 360, ["V1", "V5"], np.zeros((720, 2)), [100], ["N"])
    with pytest.raises(ValueError):
        read_record("mitdb", "998", tmp_path, target_fs=360)


def test_read_record_resamples_incart_to_target_rate(tmp_path):
    db_dir = tmp_path / "incartdb"
    db_dir.mkdir()
    write_record(db_dir, "I99", 257, ["I", "II"], np.zeros((2570, 2)), [257, 1285], ["N", "V"])
    rec = read_record("incartdb", "I99", tmp_path, target_fs=360)
    assert rec.fs == 360
    assert len(rec.signal) == 3600
    assert rec.beat_samples.tolist() == [360, 1800]
