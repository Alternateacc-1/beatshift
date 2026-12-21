import numpy as np
import wfdb
from toy import CONFIG as TOY_CONFIG

from ecg.stage2.svdb import header_row, label_counts, svdb_records


def write_toy_record(folder, name="800"):
    folder.mkdir(parents=True, exist_ok=True)
    fs, n = 128, 128 * 60
    signal = np.zeros((n, 2))
    wfdb.wrsamp(
        name, fs=fs, units=["mV", "mV"], sig_name=["ECG1", "ECG2"], p_signal=signal,
        fmt=["212", "212"], write_dir=str(folder),
    )  # fmt: skip
    samples = np.arange(64, n - 64, 128)
    symbols = ["N"] * len(samples)
    symbols[10], symbols[20] = "A", "V"
    symbols.insert(5, "+")  # a rhythm change is not a beat
    samples = np.insert(samples, 5, samples[5] - 3)
    wfdb.wrann(name, "atr", samples, symbol=symbols, write_dir=str(folder))
    return len(samples) - 1


def test_counts_come_from_annotations_and_headers(tmp_path):
    n_beats = write_toy_record(tmp_path / "svdb")
    assert svdb_records(tmp_path) == ["800"]
    row = header_row(tmp_path, "800")
    assert row["has_ecg1"] and row["fs"] == 128 and row["minutes"] == 1.0
    counts = label_counts(tmp_path, "800", TOY_CONFIG)
    assert sum(counts[c] for c in "NSVFQ") == n_beats
    assert (counts["S"], counts["V"]) == (1, 1)
    # The edge rule drops the warm-up beats and the last one, never adds any.
    assert 0 < sum(counts[f"kept_{c}"] for c in "NSVFQ") < n_beats
