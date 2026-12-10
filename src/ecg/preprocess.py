"""Band-pass filtering, R-peak snapping, the record-edge rule and beat windows.

Shared by training and, later, the API. Two pipelines:
- offline: zero-phase filter (sosfiltfilt) over the whole record;
- causal: forward-only filter (sosfilt), usable in real time.
The whole record is always filtered once, never window by window.

The forward filter starts from zero state and needs about 5 s to forget its start
(measured on DS1, see DECISIONS), so causal signal before causal.filter_settle_s is
never used, and beats need causal.min_history_s of settled signal before them.
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfiltfilt

from ecg.config import CausalConfig, SignalConfig
from ecg.data.labels import AAMI_CLASSES

PIPELINES = ("offline", "causal")


def bandpass(signal: np.ndarray, cfg: SignalConfig, pipeline: str) -> np.ndarray:
    """Band-pass the whole record, zero-phase (offline) or forward-only (causal)."""
    sos = butter(
        cfg.filter_order,
        [cfg.bandpass_low_hz, cfg.bandpass_high_hz],
        btype="bandpass",
        fs=cfg.fs,
        output="sos",
    )
    if pipeline == "offline":
        return sosfiltfilt(sos, signal)
    if pipeline == "causal":
        return sosfilt(sos, signal)
    raise ValueError(f"unknown pipeline {pipeline!r}, expected one of {PIPELINES}")


def snap_radius(cfg: SignalConfig) -> int:
    """Peak-snapping radius in samples (50 ms is 18 samples at 360 Hz)."""
    return round(cfg.peak_snap_ms * cfg.fs / 1000)


def warmup_samples(sig: SignalConfig, causal: CausalConfig) -> int:
    """Beats annotated before this sample are skipped (settle time plus the history needed)."""
    return round((causal.filter_settle_s + causal.min_history_s) * sig.fs)


def edge_drop_reasons(
    samples: np.ndarray, n_samples: int, sig: SignalConfig, causal: CausalConfig
) -> np.ndarray:
    """Label each beat 'kept', 'first_last', 'warmup' or 'window'.

    The first and last beat of a record are dropped because one of their RR intervals
    is missing. Beats before the warm-up sample are dropped because the causal filter has
    not settled there. Any other beat is dropped if its window, widened by the training
    shift margin, could cross the record edge after snapping moves the peak by up to the
    snap radius. The rule uses only the annotated positions and the record length, so it
    is the same for both pipelines.
    """
    if np.any(np.diff(samples) <= 0):
        raise ValueError("beat samples must be strictly increasing (first/last depend on order)")
    r = snap_radius(sig)
    before = sig.window_before + sig.shift_margin + r
    after = sig.window_after + sig.shift_margin + r
    fits = (samples - before >= 0) & (samples + after < n_samples)
    reasons = np.where(fits, "kept", "window").astype(object)
    reasons[samples < warmup_samples(sig, causal)] = "warmup"
    if len(samples):
        reasons[0] = "first_last"
        reasons[-1] = "first_last"
    return reasons


def snap_peaks(
    filtered: np.ndarray, samples: np.ndarray, radius: int
) -> tuple[np.ndarray, np.ndarray]:
    """Move each peak to the largest |filtered| value within ±radius samples.

    If that maximum sits exactly on the ±radius boundary, the true peak is probably
    further away (or the beat is very wide), so the annotated position is kept.
    Returns the snapped positions and a flag for beats that hit the boundary.
    """
    if len(samples) and (samples.min() - radius < 0 or samples.max() + radius >= len(filtered)):
        raise ValueError(
            "a beat is too close to the record edge to snap; apply the edge rule first"
        )
    offsets = np.arange(-radius, radius + 1)
    segments = np.abs(filtered[samples[:, None] + offsets])
    best = segments.argmax(axis=1)
    on_boundary = (best == 0) | (best == 2 * radius)
    shift = np.where(on_boundary, 0, best - radius)
    return samples + shift, on_boundary


def settle_sample(sig: SignalConfig, causal: CausalConfig) -> int:
    """First sample of causally filtered signal that may be used (the filter has settled)."""
    return round(causal.filter_settle_s * sig.fs)


def check_settled(starts: np.ndarray, settle: int, what: str) -> None:
    """Raise if any causal range starts before the settle sample."""
    if len(starts) and starts.min() < settle:
        raise ValueError(f"a causal {what} starts before the filter has settled (sample {settle})")


def causal_scale(
    filtered: np.ndarray, peaks: np.ndarray, sig: SignalConfig, causal: CausalConfig
) -> np.ndarray:
    """Per-beat MAD of the causally filtered signal over [max(settle, peak - 10 s), peak)."""
    settle = settle_sample(sig, causal)
    starts = np.maximum(settle, peaks - round(causal.scale_window_s * sig.fs))
    # Holds by construction; kept as an explicit guard against later edits to the line above.
    check_settled(starts, settle, "scale range")
    if np.any(peaks <= starts):
        raise ValueError("a beat has no settled signal before it; apply the edge rule first")
    return np.array([robust_scale(filtered[a:b]) for a, b in zip(starts, peaks, strict=True)])


def robust_scale(filtered: np.ndarray) -> float:
    """Median absolute deviation of a stretch of filtered signal (uses no labels)."""
    return float(np.median(np.abs(filtered - np.median(filtered))))


def beat_windows(
    filtered: np.ndarray, peaks: np.ndarray, cfg: SignalConfig, scale, margin: int = 0
) -> np.ndarray:
    """Cut a window around each peak, subtract its median and divide by the scale.

    The window is peak-window_before .. peak+window_after-1, widened by `margin` samples on
    each side (the training shift margin). The median is taken over the unwidened window,
    so the central crop is the same whatever the margin. `scale` is one number (offline)
    or one per beat (causal).
    """
    offsets = np.arange(-cfg.window_before - margin, cfg.window_after + margin)
    index = peaks[:, None] + offsets
    # Negative indices would silently wrap around to the end of the record.
    if index.size and (index.min() < 0 or index.max() >= len(filtered)):
        raise ValueError("a beat window crosses the record edge; apply the edge rule first")
    scale = np.reshape(scale, (-1, 1))
    # A flat or saturated stretch would give a zero scale and infinite windows.
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("amplitude scale must be finite and positive")
    windows = filtered[index]
    central = windows[:, margin : windows.shape[1] - margin]
    windows = windows - np.median(central, axis=1, keepdims=True)
    return windows / scale


def central_crop(windows: np.ndarray, margin: int) -> np.ndarray:
    """The unwidened window (shift 0), as the models see it at evaluation."""
    return windows[:, margin : windows.shape[1] - margin]


def edge_drop_counts(
    table: pd.DataFrame,
    lengths: dict[tuple[str, str], int],
    sig: SignalConfig,
    causal: CausalConfig,
) -> pd.DataFrame:
    """Count beats dropped by the edge rule, per split and AAMI class (Q included)."""
    parts = []
    for (db, record), beats in table.groupby(["db", "record"], sort=False):
        samples = beats["sample"].to_numpy()
        reasons = edge_drop_reasons(samples, lengths[(db, record)], sig, causal)
        parts.append(beats[["split", "aami_class"]].assign(reason=reasons))
    reasons = pd.concat(parts, ignore_index=True)
    counts = pd.crosstab([reasons["split"], reasons["aami_class"]], reasons["reason"])
    counts = counts.reindex(columns=["first_last", "warmup", "window", "kept"], fill_value=0)
    full_index = pd.MultiIndex.from_product(
        [sorted(table["split"].unique()), list(AAMI_CLASSES)], names=["split", "class"]
    )
    counts = counts.reindex(full_index, fill_value=0)
    counts.insert(0, "total", counts.sum(axis=1))
    counts["dropped"] = counts["first_last"] + counts["warmup"] + counts["window"]
    counts.columns.name = None
    return counts


def snap_shift_summary(shifts: pd.DataFrame, fs: int) -> pd.DataFrame:
    """Summarise snap shifts per pipeline and class: median |shift|, median shift, % at boundary.

    Expects columns pipeline, aami_class, shift (samples) and on_boundary.
    """
    ms = 1000 / fs
    grouped = shifts.groupby(["pipeline", "aami_class"], sort=False)
    summary = pd.DataFrame(
        {
            "n_beats": grouped.size(),
            "median_abs_shift_ms": grouped["shift"].apply(lambda s: s.abs().median() * ms),
            "median_shift_ms": grouped["shift"].median() * ms,
            "pct_at_boundary": grouped["on_boundary"].mean() * 100,
        }
    )
    rank = {name: i for i, name in enumerate(PIPELINES + AAMI_CLASSES)}
    summary = summary.sort_index(key=lambda level: level.map(rank))
    return summary.round(2)
