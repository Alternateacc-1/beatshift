"""Features for the beats of a test record, with the final evaluation's extra drop rule.

Builds the same feature table and windows as ecg.features.record_features, from the same
functions, for any list of beat positions: reference annotations or detected R peaks. On top
of the edge rule it drops beats whose amplitude scale is zero or not finite, or whose widened
window holds a non-finite value (pre-registration, Deviations, point 6), so that a flat or
broken stretch of a test record cannot stop the one-time run. The rule uses only the signal.
"""

import numpy as np
import pandas as pd

from ecg.config import Config
from ecg.features import (
    SCALE_COLUMNS,
    SNAP_COLUMNS,
    morphology_features,
    pipeline_windows,
    rr_features,
)
from ecg.preprocess import (
    PIPELINES,
    bandpass,
    causal_scale,
    central_crop,
    edge_drop_reasons,
    robust_scale,
    snap_peaks,
    snap_radius,
)

SCALE_DROP = "scale"
DROP_REASONS = ["first_last", "warmup", "window", SCALE_DROP, "kept"]


def usable_scale(signal: np.ndarray, samples: np.ndarray, config: Config) -> np.ndarray:
    """True for beats whose offline and causal scales are finite and positive and whose
    widened windows hold only finite values. `samples` must already pass the edge rule."""
    sig = config.signal
    offsets = np.arange(-sig.window_before - sig.shift_margin, sig.window_after + sig.shift_margin)
    usable = np.ones(len(samples), dtype=bool)
    for pipeline in PIPELINES:
        filtered = bandpass(signal, sig, pipeline)
        peaks, _ = snap_peaks(filtered, samples, snap_radius(sig))
        if pipeline == "offline":
            scale = np.full(len(peaks), robust_scale(filtered))
        else:
            scale = causal_scale(filtered, peaks, sig, config.causal)
        windows = filtered[peaks[:, None] + offsets]
        usable &= np.isfinite(scale) & (scale > 0) & np.isfinite(windows).all(axis=1)
    return usable


def drop_reasons(samples: np.ndarray, signal: np.ndarray, config: Config) -> np.ndarray:
    """The edge-rule reason for every beat, with 'scale' for kept beats that fail the scale rule."""
    reasons = edge_drop_reasons(samples, len(signal), config.signal, config.causal)
    kept = np.flatnonzero(reasons == "kept")
    usable = usable_scale(signal, samples[kept], config)
    reasons[kept[~usable]] = SCALE_DROP
    return reasons


def beat_features(
    beats: pd.DataFrame, signal: np.ndarray, config: Config
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Features and windows of the kept beats, as in record_features, plus every beat's reason.

    `beats` holds every beat of one record (reference or detected) in time order, with a
    `sample` column; all its columns are carried over for the kept beats. RR features are
    computed from all of them before any beat is dropped.
    """
    sig = config.signal
    beats = beats.reset_index(drop=True)
    samples = beats["sample"].to_numpy()
    local = config.causal.rr_local_beats
    rr_offline = rr_features(samples, sig.fs, "offline", local)
    rr_causal = rr_features(samples, sig.fs, "causal", local).add_prefix("causal_")

    reasons = drop_reasons(samples, signal, config)
    keep = reasons == "kept"
    width = sig.window_before + sig.window_after + 2 * sig.shift_margin
    if not keep.any():
        empty = {p: np.empty((0, width), dtype=np.float32) for p in PIPELINES}
        return beats.iloc[:0].copy(), empty, reasons

    kept = beats[keep].reset_index(drop=True)
    snaps, morphs, windows = {}, [], {}
    for pipeline in PIPELINES:
        wide, peaks, on_boundary, scale = pipeline_windows(signal, samples[keep], config, pipeline)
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
    return pd.concat(parts, axis=1), windows, reasons
