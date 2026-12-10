"""A label-free flag for records that look unlike the DS1 training records.

Four per-beat signals are compared with percentile bands fitted on DS1. A beat is out of
range when any signal falls outside its band; a record is flagged when its share of
out-of-range beats exceeds X, a percentile of the same share over the DS1 records, each
measured against bands fitted on the other DS1 records (leave-one-record-out).
"""

import numpy as np
import pandas as pd

SIGNALS = ["causal_rr_prev", "causal_scale_mv", "causal_r_amp", "noise_index"]


def noise_index(central: np.ndarray, peak: int, half_width: int) -> np.ndarray:
    """MAD of the first difference of each causal window, leaving out peak ± half_width.

    Only slopes with both samples outside the QRS region count, so the QRS upstroke is
    never part of it. Windows are in units of the beat's causal MAD, so this is relative noise.
    """
    slopes = np.diff(central, axis=1)
    left = np.arange(slopes.shape[1])
    outside = (left + 1 < peak - half_width) | (left > peak + half_width)
    slopes = slopes[:, outside]
    centre = np.median(slopes, axis=1, keepdims=True)
    return np.median(np.abs(slopes - centre), axis=1)


def beat_signals(features: pd.DataFrame, central: np.ndarray, peak: int, half_width: int):
    """The four OOD signals per beat, from the feature table and its central causal windows."""
    if len(central) != len(features):
        raise ValueError("need one causal window per feature row")
    signals = features[SIGNALS[:3]].reset_index(drop=True).copy()
    signals["noise_index"] = noise_index(central, peak, half_width)
    if not np.isfinite(signals.to_numpy()).all():
        raise ValueError("OOD signals must be finite")
    return signals


def fit_bands(signals: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    """Lower and upper percentile of each signal (rows: signals; columns: low, high)."""
    return pd.DataFrame(
        {
            "low": np.percentile(signals.to_numpy(), lower, axis=0),
            "high": np.percentile(signals.to_numpy(), upper, axis=0),
        },
        index=signals.columns,
    )


def out_of_range(signals: pd.DataFrame, bands: pd.DataFrame) -> np.ndarray:
    """True for beats where any signal lies outside its band."""
    values = signals[bands.index].to_numpy()
    outside = (values < bands["low"].to_numpy()) | (values > bands["high"].to_numpy())
    return outside.any(axis=1)


def record_shares(signals: pd.DataFrame, records: pd.Series, bands: pd.DataFrame) -> pd.Series:
    """Share of each record's beats that are out of range."""
    flags = pd.Series(out_of_range(signals, bands), index=records.to_numpy())
    return flags.groupby(level=0, sort=True).mean()


def leave_one_record_out_shares(
    signals: pd.DataFrame, records: pd.Series, lower: float, upper: float
) -> pd.Series:
    """Each record's out-of-range share, against bands fitted on all the other records."""
    records = records.reset_index(drop=True)
    shares = {}
    for record in sorted(records.unique()):
        held_out = (records == record).to_numpy()
        bands = fit_bands(signals[~held_out], lower, upper)
        shares[record] = out_of_range(signals[held_out], bands).mean()
    return pd.Series(shares)


def record_threshold(shares: pd.Series, percentile: float) -> float:
    """X: the given percentile of the per-record shares (numpy's default linear interpolation)."""
    return float(np.percentile(shares.to_numpy(), percentile))
