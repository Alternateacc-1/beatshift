"""RR-interval and morphology features for each beat, shared by training and the API.

RR features are computed per record from every annotated beat (Q and all other beat
classes included) before any beat is dropped, so a beat's neighbours are its true
neighbours. Morphology comes from the normalised beat windows of each pipeline:
- offline: zero-phase filter, record-wide MAD scale, correlation with the record's median beat;
- causal: forward filter, per-beat MAD over the previous 10 s of settled signal, correlation
  with the running median of the earlier kept beats (NaN for the first kept beat).
Causal columns carry a 'causal_' prefix. Every causal input of a beat comes from signal
before the end of its window (peak + 161), so a beat is classified 0.45 s after its peak.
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
    causal_scale,
    central_crop,
    check_settled,
    edge_drop_reasons,
    robust_scale,
    settle_sample,
    snap_peaks,
    snap_radius,
)

OFFLINE_RR = ["rr_prev", "rr_next", "rr_prev_local", "rr_next_local", "rr_prev_rec", "rr_ratio"]
CAUSAL_RR = ["rr_prev", "rr_prev_local", "rr_prev_rec"]
ID_COLUMNS = ["db", "record", "subject", "sample", "symbol", "aami_class", "split", "fold"]
# Stored in the feature table for checking, never given to a model.
SNAP_COLUMNS = ["snap_shift", "snap_on_boundary", "causal_snap_shift", "causal_snap_on_boundary"]
# Each beat's causal amplitude scale in mV, for the distribution-shift flag; never a model input.
SCALE_COLUMNS = ["causal_scale_mv"]
BOOKKEEPING_COLUMNS = ID_COLUMNS + SNAP_COLUMNS + SCALE_COLUMNS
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


def morphology_columns(morph: MorphologyConfig, pipeline: str = "offline") -> list[str]:
    """Names of one pipeline's morphology features, in morphology_features order."""
    names = SHAPE_COLUMNS + [f"ds_{i:02d}" for i in range(morph.downsample_points)]
    if pipeline == "offline":
        return names
    if pipeline == "causal":
        return [f"causal_{name}" for name in names]
    raise ValueError(f"unknown pipeline {pipeline!r}")


def feature_columns(rr_set: str, morph: MorphologyConfig, pipeline: str = "offline") -> list[str]:
    """Model inputs: one RR set ('none', 'offline' or 'causal') plus one pipeline's morphology."""
    if rr_set not in RR_SETS:
        raise ValueError(f"unknown RR set {rr_set!r}, expected one of {list(RR_SETS)}")
    return RR_SETS[rr_set] + morphology_columns(morph, pipeline)


def pipeline_columns(pipeline: str, morph: MorphologyConfig) -> list[str]:
    """The GBM inputs for a pipeline: its own RR set and its own morphology."""
    return feature_columns(pipeline, morph, pipeline)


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


def running_median_corr(windows: np.ndarray) -> np.ndarray:
    """Correlation of each window with the median of the earlier windows (causal).

    The first window has no earlier beats, so it gets NaN. The current beat is never
    part of its own template.
    """
    out = np.full(len(windows), np.nan)
    for i in range(1, len(windows)):
        template = np.median(windows[:i], axis=0)
        out[i] = _row_correlation(windows[i : i + 1], template)[0]
    return out


def morphology_features(
    windows: np.ndarray, sig: SignalConfig, morph: MorphologyConfig, pipeline: str = "offline"
) -> pd.DataFrame:
    """Shape features from the normalised 252-sample windows of one record, in time order.

    The R peak sits at index window_before. Only the median-beat correlation depends on
    the pipeline: whole-record median beat (offline) or running median (causal).
    """
    fs = sig.fs
    peak = sig.window_before
    half = _ms_to_samples(morph.qrs_half_width_ms, fs)
    t_start = peak + _ms_to_samples(morph.t_wave_start_ms, fs)

    onset, offset = qrs_bounds(windows, peak, half, morph.qrs_slope_fraction)
    idx = np.arange(windows.shape[1])
    in_qrs = (idx >= onset[:, None]) & (idx <= offset[:, None])

    if pipeline == "offline":
        median_corr = _row_correlation(windows, np.median(windows, axis=0))
    elif pipeline == "causal":
        median_corr = running_median_corr(windows)
    else:
        raise ValueError(f"unknown pipeline {pipeline!r}")
    features = {
        "qrs_width_ms": (offset - onset) * 1000 / fs,
        "r_amp": windows[:, peak],
        "q_amp": windows[:, peak - half : peak].min(axis=1),
        "s_amp": windows[:, peak + 1 : peak + half + 1].min(axis=1),
        "qrs_energy": (np.where(in_qrs, windows, 0.0) ** 2).sum(axis=1),
        "t_max": windows[:, t_start:].max(axis=1),
        "t_min": windows[:, t_start:].min(axis=1),
        "median_corr": median_corr,
    }

    n = windows.shape[1]
    g = gcd(morph.downsample_points, n)
    small = resample_poly(windows, morph.downsample_points // g, n // g, axis=1)
    for i in range(morph.downsample_points):
        features[f"ds_{i:02d}"] = small[:, i]
    return pd.DataFrame(features)


def pipeline_windows(
    signal: np.ndarray, samples: np.ndarray, config: Config, pipeline: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter, snap and cut the widened, normalised windows of the given beats for one pipeline.

    Offline windows are divided by the record's MAD, causal ones by each beat's causal MAD.
    Returns the windows (252 + 2 * shift_margin samples), the snapped peaks, the
    snap-boundary flags and each beat's amplitude scale (in the signal's units, mV).
    """
    sig = config.signal
    filtered = bandpass(signal, sig, pipeline)
    peaks, on_boundary = snap_peaks(filtered, samples, snap_radius(sig))
    if pipeline == "offline":
        scale = np.full(len(peaks), robust_scale(filtered))
    else:
        settle = settle_sample(sig, config.causal)
        check_settled(peaks - sig.window_before - sig.shift_margin, settle, "window")
        scale = causal_scale(filtered, peaks, sig, config.causal)
    windows = beat_windows(filtered, peaks, sig, scale, sig.shift_margin)
    return windows, peaks, on_boundary, scale


def record_features(
    beats: pd.DataFrame, rec: Record, config: Config
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """All features for the kept beats of one record, plus each pipeline's beat windows.

    `beats` must be every beat of the record from the beat table, Q included, in time
    order. RR is computed on all of them first; the edge rule is applied afterwards.
    The windows are float32 and widened by the shift margin; row i belongs to row i of
    the table.
    """
    sig = config.signal
    samples = beats["sample"].to_numpy()
    if not np.array_equal(samples, rec.beat_samples):
        raise ValueError(f"beat table does not match record {rec.record_id}")

    local = config.causal.rr_local_beats
    rr_offline = rr_features(samples, sig.fs, "offline", local)
    rr_causal = rr_features(samples, sig.fs, "causal", local).add_prefix("causal_")

    keep = edge_drop_reasons(samples, len(rec.signal), sig, config.causal) == "kept"
    kept = beats.loc[keep, ID_COLUMNS].reset_index(drop=True)
    snaps, morphs, windows = {}, [], {}
    for pipeline in ("offline", "causal"):
        wide, peaks, on_boundary, scale = pipeline_windows(
            rec.signal, samples[keep], config, pipeline
        )
        prefix = "" if pipeline == "offline" else "causal_"
        snaps[f"{prefix}snap_shift"] = peaks - samples[keep]
        snaps[f"{prefix}snap_on_boundary"] = on_boundary
        if pipeline == "causal":
            snaps["causal_scale_mv"] = scale
        central = central_crop(wide, sig.shift_margin)
        morphs.append(
            morphology_features(central, sig, config.morphology, pipeline).add_prefix(prefix)
        )
        windows[pipeline] = wide.astype(np.float32)
    parts = [
        kept,
        pd.DataFrame(snaps)[SNAP_COLUMNS + SCALE_COLUMNS],
        rr_offline[keep].reset_index(drop=True),
        rr_causal[keep].reset_index(drop=True),
        *morphs,
    ]
    return pd.concat(parts, axis=1), windows
