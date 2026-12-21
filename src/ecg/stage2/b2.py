"""B2: a record RR reference that leaves out premature intervals.

In v1, rr_prev_rec divides the previous RR interval by the median of the record's intervals
(offline) or the running median of the intervals so far, the current one included (causal).
In a record with many S beats that median is itself pulled down by premature intervals.
B2 changes one thing: only intervals whose rr_prev_local is at least a cut-off c enter the
median. If no interval so far qualifies (causal), the v1 running median is used.

c is chosen by Youden's J between N and S beats on rr_prev_local (S when below c), on the
three training folds of each cross-validation round, the lowest value on ties. Each fold
model stores its own c. Everything else (features, folds, models, training) is v1.
"""

import numpy as np
import pandas as pd

from ecg.config import Config
from ecg.cv import FitPredict, fold_roles
from ecg.features import rr_features

LOCAL_COLUMN = "rr_prev_local"  # equal in both pipelines (same formula)
REC_COLUMN = {"offline": "rr_prev_rec", "causal": "causal_rr_prev_rec"}


def youden_cutoff(rr_local: np.ndarray, is_s: np.ndarray) -> float:
    """The cut-off c with the largest Youden's J for "S when rr_prev_local < c" (lowest on ties).

    rr_local holds N and S beats only; is_s marks the S beats.
    """
    s_values = np.sort(rr_local[is_s])
    n_values = np.sort(rr_local[~is_s])
    if len(s_values) == 0 or len(n_values) == 0:
        raise ValueError("need both N and S beats")
    candidates = np.unique(rr_local)
    sensitivity = np.searchsorted(s_values, candidates, side="left") / len(s_values)
    specificity = 1 - np.searchsorted(n_values, candidates, side="left") / len(n_values)
    j = sensitivity + specificity - 1
    return float(candidates[np.argmax(j)])  # argmax returns the first, i.e. lowest, maximum


def reference_rr(rr_prev: pd.Series, rr_local: pd.Series, cutoff: float, pipeline: str):
    """Median of the qualifying intervals: whole record (offline) or so far (causal)."""
    qualifying = rr_prev.where(rr_local >= cutoff)
    if pipeline == "offline":
        if qualifying.notna().any():
            return qualifying.median()
        return rr_prev.median()
    if pipeline == "causal":
        running = qualifying.expanding(min_periods=1).median()
        return running.fillna(rr_prev.expanding(min_periods=1).median())
    raise ValueError(f"unknown pipeline {pipeline!r}")


def rr_prev_rec2(samples: np.ndarray, fs: int, local_beats: int, cutoff: float, pipeline: str):
    """B2 rr_prev_rec for every beat of one record, in time order."""
    rr = rr_features(samples, fs, "causal", local_beats)
    reference = reference_rr(rr["rr_prev"], rr["rr_prev_local"], cutoff, pipeline)
    return (rr["rr_prev"] / reference).to_numpy()


def rr2_column(
    features: pd.DataFrame, beats: pd.DataFrame, config: Config, cutoff: float, pipeline: str
) -> np.ndarray:
    """B2 rr_prev_rec for the rows of `features`, computed on every beat of each record.

    As in v1, RR is computed on all of a record's beats (Q and edge beats included) and
    only then matched to the kept beats.
    """
    fs, local = config.signal.fs, config.causal.rr_local_beats
    parts = []
    for record, group in beats.groupby("record", sort=False):
        samples = group["sample"].to_numpy()
        values = rr_prev_rec2(samples, fs, local, cutoff, pipeline)
        parts.append(pd.DataFrame({"record": record, "sample": samples, "rr2": values}))
    table = pd.concat(parts, ignore_index=True)
    matched = features[["record", "sample"]].merge(table, on=["record", "sample"], how="left")
    if len(matched) != len(features) or matched["rr2"].isna().any():
        raise ValueError("every kept beat needs a B2 value")
    return matched["rr2"].to_numpy()


def fold_cutoffs(data: pd.DataFrame, n_folds: int) -> dict[int, float]:
    """Youden cut-off on the training folds of each round, keyed by the scored fold."""
    cutoffs = {}
    for k in range(n_folds):
        _, train = fold_roles(k, n_folds)
        rows = data[data["fold"].isin(train) & data["aami_class"].isin(["N", "S"])]
        is_s = (rows["aami_class"] == "S").to_numpy()
        cutoffs[k] = youden_cutoff(rows[LOCAL_COLUMN].to_numpy(), is_s)
    return cutoffs


def rr2_fit_predict(
    data: pd.DataFrame, rr2_for_cutoff, pipeline: str, cutoffs: dict[int, float], make_inner
) -> FitPredict:
    """Wrap a v1 fit/predict so each round trains and scores with its own B2 column.

    rr2_for_cutoff(c) gives the B2 column for the rows of `data`; make_inner(data, about)
    builds the v1 fit/predict function, with `about` added to each saved model's provenance.
    """
    column = REC_COLUMN[pipeline]
    cache = {}

    def fit_predict(is_train, is_stop, is_scored, fold, seed):
        cutoff = cutoffs[fold]
        if cutoff not in cache:
            cache[cutoff] = rr2_for_cutoff(cutoff)
        changed = data.copy()
        changed[column] = cache[cutoff]
        about = {"rr_reference": "b2", "rr_cutoff": cutoff}
        return make_inner(changed, about)(is_train, is_stop, is_scored, fold, seed)

    return fit_predict
