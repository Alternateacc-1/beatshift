import numpy as np
import pandas as pd
import pytest
from toy import CONFIG as TOY_CONFIG

from ecg.features import rr_features
from ecg.stage2.b2 import (
    fold_cutoffs,
    reference_rr,
    rr2_column,
    rr2_fit_predict,
    rr_prev_rec2,
    youden_cutoff,
)

FS = 360


def test_youden_picks_the_cut_that_separates_the_classes():
    values = np.array([0.6, 0.7, 0.8, 1.0, 1.1, 1.2])
    is_s = np.array([True, True, True, False, False, False])
    assert youden_cutoff(values, is_s) == 1.0  # S below 1.0, N at or above


def test_youden_takes_the_lowest_cut_on_ties():
    # 0.9 and 1.0 both separate S (0.8) from N (1.1) perfectly.
    values = np.array([0.8, 0.9, 1.0, 1.1])
    is_s = np.array([True, False, False, False])
    assert youden_cutoff(values[[0, 3]], is_s[[0, 3]]) == 1.1
    # With an N beat at 0.9, every cut in (0.8, 0.9] ties; the lowest candidate wins.
    assert youden_cutoff(values[[0, 1, 3]], is_s[[0, 1, 3]]) == 0.9


def test_youden_needs_both_classes():
    with pytest.raises(ValueError):
        youden_cutoff(np.array([1.0, 1.1]), np.array([False, False]))


def test_no_cut_off_gives_the_v1_feature():
    samples = np.cumsum(np.random.default_rng(0).integers(200, 400, size=300))
    v1 = rr_features(samples, FS, "offline", 10)["rr_prev_rec"].to_numpy()
    v1_causal = rr_features(samples, FS, "causal", 10)["rr_prev_rec"].to_numpy()
    np.testing.assert_array_equal(rr_prev_rec2(samples, FS, 10, -np.inf, "offline"), v1)
    np.testing.assert_array_equal(rr_prev_rec2(samples, FS, 10, -np.inf, "causal"), v1_causal)


def test_premature_intervals_leave_the_reference():
    # Alternating 1.0 s and 0.5 s intervals: the v1 median sits between them.
    rr_prev = pd.Series([np.nan] + [1.0, 0.5] * 20)
    rr_local = rr_prev / rr_prev.rolling(10, min_periods=1).mean()
    assert reference_rr(rr_prev, rr_local, -np.inf, "offline") == 0.75
    assert reference_rr(rr_prev, rr_local, 1.0, "offline") == 1.0
    causal = reference_rr(rr_prev, rr_local, 1.0, "causal")
    assert (causal.iloc[1:] == 1.0).all()


def test_the_causal_reference_uses_only_intervals_so_far():
    rr_prev = pd.Series([np.nan, 1.0, 1.0, 0.5, 2.0, 2.0])
    rr_local = pd.Series([np.nan, 1.0, 1.0, 0.5, 1.5, 1.5])
    early = reference_rr(rr_prev, rr_local, 0.9, "causal")
    late = reference_rr(rr_prev.iloc[:3], rr_local.iloc[:3], 0.9, "causal")
    np.testing.assert_array_equal(early.iloc[:3], late)


def test_before_any_qualifying_interval_the_v1_median_is_used():
    rr_prev = pd.Series([np.nan, 0.5, 0.5, 1.0])
    rr_local = pd.Series([np.nan, 0.5, 0.5, 1.2])
    out = reference_rr(rr_prev, rr_local, 1.0, "causal")
    assert out.iloc[1] == 0.5 and out.iloc[3] == 1.0


def toy_records():
    rng = np.random.default_rng(1)
    beats, kept = [], []
    for record in ("100", "101"):
        samples = np.cumsum(rng.integers(200, 400, size=60))
        beats.append(pd.DataFrame({"record": record, "sample": samples}))
        kept.append(pd.DataFrame({"record": record, "sample": samples[5:-1]}))
    return pd.concat(beats, ignore_index=True), pd.concat(kept, ignore_index=True)


def test_the_column_is_computed_on_all_beats_then_matched():
    beats, kept = toy_records()
    out = rr2_column(kept, beats, TOY_CONFIG, 0.9, "causal")
    first = beats[beats["record"] == "100"]["sample"].to_numpy()
    full = rr_prev_rec2(
        first, TOY_CONFIG.signal.fs, TOY_CONFIG.causal.rr_local_beats, 0.9, "causal"
    )
    np.testing.assert_array_equal(out[: len(first) - 6], full[5:-1])


def test_a_kept_beat_missing_from_the_beat_table_stops():
    beats, kept = toy_records()
    with pytest.raises(ValueError):
        rr2_column(kept, beats[beats["record"] == "100"], TOY_CONFIG, 0.9, "causal")


def test_cut_offs_come_from_the_training_folds_only():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "fold": np.repeat(np.arange(5), 40),
            "aami_class": rng.choice(["N", "S", "V"], size=200),
            "rr_prev_local": rng.uniform(0.5, 1.5, size=200),
        }
    )
    cutoffs = fold_cutoffs(data, 5)
    # Fold 3 scored: stop fold 4, training folds 0, 1 and 2.
    train = data[data["fold"].isin([0, 1, 2]) & data["aami_class"].isin(["N", "S"])]
    expected = youden_cutoff(
        train["rr_prev_local"].to_numpy(), (train["aami_class"] == "S").to_numpy()
    )
    assert cutoffs[3] == expected
    # Changing the scored and stop folds leaves that round's cut-off alone.
    changed = data.copy()
    changed.loc[changed["fold"].isin([3, 4]), "rr_prev_local"] = 9.0
    assert fold_cutoffs(changed, 5)[3] == expected


def test_each_round_trains_with_its_own_column_and_records_its_cut_off():
    data = pd.DataFrame({"causal_rr_prev_rec": [0.0, 0.0]})
    seen = []

    def make_inner(changed, about):
        def inner(is_train, is_stop, is_scored, fold, seed):
            seen.append((fold, changed["causal_rr_prev_rec"].tolist(), about["rr_cutoff"]))
            return None, None, {}

        return inner

    fit_predict = rr2_fit_predict(
        data, lambda c: np.array([c, c]), "causal", {0: 0.8, 1: 0.9}, make_inner
    )
    fit_predict(None, None, None, 0, 0)
    fit_predict(None, None, None, 1, 0)
    assert seen == [(0, [0.8, 0.8], 0.8), (1, [0.9, 0.9], 0.9)]
    assert data["causal_rr_prev_rec"].tolist() == [0.0, 0.0]  # the caller's table is untouched
