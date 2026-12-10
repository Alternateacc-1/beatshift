"""RR-interval and morphology features for each beat, shared by training and the API.

RR features are computed per record from every annotated beat (Q and all other beat
classes included) before any beat is dropped, so a beat's neighbours are its true
neighbours. Morphology comes from the normalised beat windows.

The median-beat correlation uses the whole record's median beat, so it is offline only.
The causal pipeline needs a running-median version (phase 3).
"""

import hashlib
import json
from math import gcd

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from ecg.config import Config, MorphologyConfig, SignalConfig
from ecg.data.records import Record
from ecg.preprocess import (
    bandpass,
    beat_windows,
    edge_drop_reasons,
    robust_scale,
    snap_peaks,
    snap_radius,
)

OFFLINE_RR = ["rr_prev", "rr_next", "rr_prev_local", "rr_next_local", "rr_prev_rec", "rr_ratio"]
CAUSAL_RR = ["rr_prev", "rr_prev_local", "rr_prev_rec"]
ID_COLUMNS = ["db", "record", "subject", "sample", "symbol", "aami_class", "split", "fold"]
# Stored in the feature table for checking, never given to a model.
BOOKKEEPING_COLUMNS = ID_COLUMNS + ["snap_shift", "snap_on_boundary"]
SHAPE_COLUMNS = [
    "qrs_width_ms",
    "r_amp",
    "q_amp",
    "s_amp",
    "qrs_energy",
    "t_max",
    "t_min",
    "median_corr",
]
RR_SETS = {
    "none": [],
    "offline": OFFLINE_RR,
    "causal": [f"causal_{c}" for c in CAUSAL_RR],
}


# The config sections the feature table is built from; a change in any of them means
# the features must be rebuilt.
FEATURE_SECTIONS = ("signal", "morphology", "causal")


def feature_settings_hash(config: Config) -> str:
    """Short hash of the config sections the feature table depends on."""
    dumped = config.model_dump(mode="json")
    text = json.dumps({name: dumped[name] for name in FEATURE_SECTIONS}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def morphology_columns(morph: MorphologyConfig) -> list[str]:
    """Names of the morphology features, in the order morphology_features returns them."""
    return SHAPE_COLUMNS + [f"ds_{i:02d}" for i in range(morph.downsample_points)]


def feature_columns(rr_set: str, morph: MorphologyConfig) -> list[str]:
    """The model inputs: one RR set ('none', 'offline' or 'causal') plus all morphology features."""
    if rr_set not in RR_SETS:
        raise ValueError(f"unknown RR set {rr_set!r}, expected one of {list(RR_SETS)}")
    return RR_SETS[rr_set] + morphology_columns(morph)


def rr_features(samples: np.ndarray, fs: int, pipeline: str, local_beats: int) -> pd.DataFrame:
    """RR features in seconds or ratios for every beat of one record, in time order.

    Local RR is the mean of the last `local_beats` RR intervals up to and including rr_prev
    (fewer near the start). The record RR is the median of all the record's intervals
    (offline) or the running median of the intervals so far (causal).
    """
    if np.any(np.diff(samples) <= 0):
        raise ValueError("beat samples must be strictly increasing")
    rr_prev = pd.Series(np.diff(samples, prepend=np.nan) / fs)
    rr_next = rr_prev.shift(-1)
    local = rr_prev.rolling(local_beats, min_periods=1).mean()

    if pipeline == "offline":
        record_rr = rr_prev.median()
        out = {
            "rr_prev": rr_prev,
            "rr_next": rr_next,
            "rr_prev_local": rr_prev / local,
            "rr_next_local": rr_next / local,
            "rr_prev_rec": rr_prev / record_rr,
            "rr_ratio": rr_prev / rr_next,
        }
    elif pipeline == "causal":
        running_median = rr_prev.expanding(min_periods=1).median()
        out = {
            "rr_prev": rr_prev,
            "rr_prev_local": rr_prev / local,
            "rr_prev_rec": rr_prev / running_median,
        }
    else:
        raise ValueError(f"unknown pipeline {pipeline!r}")
    return pd.DataFrame(out)


def _ms_to_samples(ms: float, fs: int) -> int:
    return round(ms * fs / 1000)


def qrs_bounds(
    windows: np.ndarray, peak: int, half_width: int, slope_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """First and last sample (window index) around the peak where |slope| is steep.

    Steep means at least `slope_fraction` of the largest |slope| within ±half_width of
    the peak. The QRS is taken to run from the first to the last steep sample.
    """
    start = peak - half_width
    slopes = np.abs(np.diff(windows[:, start : peak + half_width + 1], axis=1))
    steep = slopes >= slope_fraction * slopes.max(axis=1, keepdims=True)
    first = steep.argmax(axis=1)
    last = steep.shape[1] - 1 - steep[:, ::-1].argmax(axis=1)
    # slope i spans samples i and i+1, so the QRS ends one sample after the last steep slope
    return start + first, start + last + 1


def _row_correlation(windows: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Pearson correlation of each window with the template (0 if either is flat)."""
    a = windows - windows.mean(axis=1, keepdims=True)
    b = template - template.mean()
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum())
    num = a @ b
    out = np.zeros(len(windows))
    np.divide(num, den, out=out, where=den > 0)
    return out


def morphology_features(
    windows: np.ndarray, sig: SignalConfig, morph: MorphologyConfig
) -> pd.DataFrame:
    """Shape features from normalised beat windows of one record (R peak at window_before)."""
    fs = sig.fs
    peak = sig.window_before
    half = _ms_to_samples(morph.qrs_half_width_ms, fs)
    t_start = peak + _ms_to_samples(morph.t_wave_start_ms, fs)

    onset, offset = qrs_bounds(windows, peak, half, morph.qrs_slope_fraction)
    idx = np.arange(windows.shape[1])
    in_qrs = (idx >= onset[:, None]) & (idx <= offset[:, None])

    median_beat = np.median(windows, axis=0)
    features = {
        "qrs_width_ms": (offset - onset) * 1000 / fs,
        "r_amp": windows[:, peak],
        "q_amp": windows[:, peak - half : peak].min(axis=1),
        "s_amp": windows[:, peak + 1 : peak + half + 1].min(axis=1),
        "qrs_energy": (np.where(in_qrs, windows, 0.0) ** 2).sum(axis=1),
        "t_max": windows[:, t_start:].max(axis=1),
        "t_min": windows[:, t_start:].min(axis=1),
        "median_corr": _row_correlation(windows, median_beat),
    }

    n = windows.shape[1]
    g = gcd(morph.downsample_points, n)
    small = resample_poly(windows, morph.downsample_points // g, n // g, axis=1)
    for i in range(morph.downsample_points):
        features[f"ds_{i:02d}"] = small[:, i]
    return pd.DataFrame(features)


def record_features(beats: pd.DataFrame, rec: Record, config: Config) -> pd.DataFrame:
    """All features for the kept beats of one record (offline windows and morphology).

    `beats` must be every beat of the record from the beat table, Q included, in time
    order. RR is computed on all of them first; the edge rule is applied afterwards.
    Causal RR columns get a 'causal_' prefix.
    """
    sig = config.signal
    samples = beats["sample"].to_numpy()
    if not np.array_equal(samples, rec.beat_samples):
        raise ValueError(f"beat table does not match record {rec.record_id}")

    local = config.causal.rr_local_beats
    rr_offline = rr_features(samples, sig.fs, "offline", local)
    rr_causal = rr_features(samples, sig.fs, "causal", local).add_prefix("causal_")

    keep = edge_drop_reasons(samples, len(rec.signal), sig) == "kept"
    filtered = bandpass(rec.signal, sig, "offline")
    peaks, on_boundary = snap_peaks(filtered, samples[keep], snap_radius(sig))
    windows = beat_windows(filtered, peaks, sig, robust_scale(filtered))
    morph = morphology_features(windows, sig, config.morphology)

    kept = beats.loc[keep, ID_COLUMNS].reset_index(drop=True)
    kept["snap_shift"] = peaks - samples[keep]
    kept["snap_on_boundary"] = on_boundary
    return pd.concat(
        [
            kept,
            rr_offline[keep].reset_index(drop=True),
            rr_causal[keep].reset_index(drop=True),
            morph,
        ],
        axis=1,
    )
