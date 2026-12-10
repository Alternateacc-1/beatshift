"""Read one ECG record and its beat annotations, with the lead picked by name."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import resample_poly

from ecg.data.labels import beat_mask

LEAD = {"mitdb": "MLII", "incartdb": "II"}


@dataclass(frozen=True)
class Record:
    """One lead of a record with its beat positions (in samples at `fs`) and symbols."""

    db: str
    record_id: str
    fs: int
    signal: np.ndarray
    beat_samples: np.ndarray
    beat_symbols: np.ndarray


def resample(signal: np.ndarray, samples: np.ndarray, fs: int, target_fs: int):
    """Resample a signal and move annotation indices to the same time points at the new rate."""
    g = gcd(target_fs, fs)
    new_signal = resample_poly(signal, target_fs // g, fs // g)
    # Round rather than truncate, so beats don't drift early by up to one sample.
    new_samples = np.round(samples * target_fs / fs).astype(np.int64)
    assert new_samples.min(initial=0) >= 0 and new_samples.max(initial=0) < len(new_signal), (
        "a resampled beat index falls outside the signal"
    )
    return new_signal, new_samples


def resampled_length(n_samples: int, fs: int, target_fs: int) -> int:
    """Length of a signal after resample_poly from fs to target_fs (ceil of n * up / down)."""
    g = gcd(target_fs, fs)
    up, down = target_fs // g, fs // g
    return -(-n_samples * up // down)


def record_length(db: str, record_id: str, raw_dir: Path, target_fs: int) -> int:
    """Number of samples a record has at target_fs, read from its header without the signal."""
    header = wfdb.read_header(raw_dir / db / record_id)
    return resampled_length(header.n_frames, int(round(header.fs)), target_fs)


def read_record(db: str, record_id: str, raw_dir: Path, target_fs: int) -> Record:
    """Load one lead of a record plus its beat annotations, resampled to target_fs."""
    path = raw_dir / db / record_id
    lead = LEAD[db]
    rec = wfdb.read_record(
        path, layout="uniform", channel_names=[lead], missing_channels="error"
    ).to_legacy_record()
    if rec.sig_name != [lead]:
        raise ValueError(f"{db}/{record_id}: asked for {lead}, got {rec.sig_name}")
    signal = rec.p_signal[:, 0]

    ann = wfdb.read_annotations(path, annotator="atr")
    symbols = np.asarray(ann.symbol)
    samples = np.asarray(ann.sample)
    # Some INCART records have their first beat annotated a few samples before the
    # recording starts; there is no signal for those beats.
    keep = beat_mask(symbols) & (samples >= 0) & (samples < len(signal))
    samples = samples[keep]
    symbols = symbols[keep]

    fs = int(round(rec.fs))
    if fs != target_fs:
        signal, samples = resample(signal, samples, fs, target_fs)
    return Record(db, record_id, target_fs, signal, samples, symbols)
