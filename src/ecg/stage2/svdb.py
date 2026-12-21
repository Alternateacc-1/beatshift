"""SVDB (MIT-BIH Supraventricular Arrhythmia Database): what may be read before the registration.

Before the Stage 2 OSF registration only headers and reference beat labels are read: record
names, lead names, sampling rate, length and AAMI class counts. No signal sample is read
and no model is run.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ecg.config import Config
from ecg.data.labels import AAMI_CLASSES, beat_mask, to_aami
from ecg.data.records import resampled_length
from ecg.preprocess import edge_drop_reasons

SVDB_LEAD = "ECG1"  # picked by name; SVDB headers do not say which body lead it is
SVDB_FS = 128


def svdb_records(raw_dir: Path) -> list[str]:
    """Record names, from the downloaded headers."""
    return sorted(p.stem for p in (raw_dir / "svdb").glob("*.hea"))


def header_row(raw_dir: Path, record: str) -> dict:
    """Lead names, sampling rate and length from one header (no signal read)."""
    header = wfdb.rdheader(str(raw_dir / "svdb" / record))
    return {
        "record": record,
        "leads": " ".join(header.sig_name),
        "has_ecg1": SVDB_LEAD in header.sig_name,
        "fs": header.fs,
        "minutes": header.sig_len / header.fs / 60,
    }


def label_counts(raw_dir: Path, record: str, config: Config) -> dict:
    """AAMI counts of one record's reference beats: all of them, and those the v1 edge rule keeps.

    The edge rule needs only beat positions and the record length at 360 Hz, both known
    from the annotations and the header, so no signal is read.
    """
    ann = wfdb.rdann(str(raw_dir / "svdb" / record), "atr")
    header = wfdb.rdheader(str(raw_dir / "svdb" / record))
    symbols = np.asarray(ann.symbol)
    is_beat = beat_mask(symbols)
    classes = np.array([to_aami(s) for s in symbols[is_beat]])
    fs, target = int(round(header.fs)), config.signal.fs
    samples = np.round(np.asarray(ann.sample)[is_beat] * target / fs).astype(np.int64)
    n_samples = resampled_length(header.sig_len, fs, target)
    kept = edge_drop_reasons(samples, n_samples, config.signal, config.causal) == "kept"
    out = {c: int((classes == c).sum()) for c in AAMI_CLASSES}
    out.update({f"kept_{c}": int((classes[kept] == c).sum()) for c in AAMI_CLASSES})
    return out


def label_table(raw_dir: Path, config: Config) -> pd.DataFrame:
    """One row per record: header facts and AAMI beat counts."""
    rows = [
        {**header_row(raw_dir, r), **label_counts(raw_dir, r, config)}
        for r in svdb_records(raw_dir)
    ]
    return pd.DataFrame(rows)
