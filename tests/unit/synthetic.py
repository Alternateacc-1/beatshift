"""A synthetic single-lead ECG record with N, S and V beats, for tests that need a signal."""

import numpy as np

from ecg.data.records import Record

FS = 360


def _pulse(t: np.ndarray, centre: float, width: float, amplitude: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * ((t - centre) / width) ** 2)


def synthetic_record(
    record_id: str = "s1", db: str = "mitdb", seconds: float = 40.0, seed: int = 0
) -> Record:
    """Gaussian QRS and T waves on a slow baseline wander, with some premature S and V beats.

    Every 7th beat is an early, narrow S beat ('A'); every 11th an early, wide, inverted
    V beat. The first beat is at 0.4 s and the last leaves room for a full window.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    signal = 0.05 * np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.01, n)

    samples, symbols = [], []
    position, i = 0.4, 0
    while position < seconds - 0.7:
        symbol = "V" if i % 11 == 10 else "A" if i % 7 == 6 else "N"
        samples.append(round(position * FS))
        symbols.append(symbol)
        if symbol == "V":
            signal += _pulse(t, position, 0.03, -1.2)
        else:
            signal += _pulse(t, position, 0.008, 1.0)
        signal += _pulse(t, position + 0.25, 0.04, 0.25)
        i += 1
        next_early = i % 11 == 10 or i % 7 == 6
        position += (0.55 if next_early else 0.8) + rng.normal(0, 0.02)
    return Record(db, record_id, FS, signal, np.array(samples), np.array(symbols))
