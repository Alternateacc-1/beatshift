import numpy as np
import pandas as pd

from ecg.ood import SIGNALS, leave_one_record_out_shares
from ecg.ood_windows import loro_out_of_range, run_shares, summarise


def signals(n_per_record=300, records=("a", "b", "c", "d"), seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n_per_record * len(records), 4)), columns=SIGNALS)
    return frame, pd.Series(np.repeat(records, n_per_record))


def test_run_shares_cuts_full_runs_per_record_and_drops_the_rest():
    flags = np.array([1, 0, 1, 1, 1, 0, 0, 1, 1], dtype=bool)
    records = pd.Series(["a"] * 5 + ["b"] * 4)
    runs = run_shares(flags, records, size=2)
    assert runs["record"].tolist() == ["a", "a", "b", "b"]
    assert runs["share"].tolist() == [0.5, 1.0, 0.0, 1.0]


def test_loro_flags_agree_with_the_shares_x_was_fitted_on():
    frame, records = signals()
    flags = loro_out_of_range(frame, records, frame, records, 0.5, 99.5)
    shares = pd.Series(flags).groupby(records.to_numpy()).mean()
    expected = leave_one_record_out_shares(frame, records, 0.5, 99.5)
    pd.testing.assert_series_equal(shares, expected, check_names=False)


def test_a_record_does_not_widen_its_own_bands():
    frame, records = signals()
    frame.loc[records == "d", "noise_index"] += 50
    flags = loro_out_of_range(frame, records, frame, records, 0.5, 99.5)
    assert flags[(records == "d").to_numpy()].all()


def test_detected_beats_are_scored_against_other_records_reference_beats():
    frame, records = signals()
    test = pd.DataFrame(np.zeros((3, 4)), columns=SIGNALS)
    test.loc[2, "causal_rr_prev"] = 100.0
    flags = loro_out_of_range(frame, records, test, pd.Series(["a", "a", "a"]), 0.5, 99.5)
    assert flags.tolist() == [False, False, True]


def test_summarise_counts_runs_and_records_above_the_limit():
    runs = pd.DataFrame({"record": ["a", "a", "b", "b"], "share": [0.3, 0.1, 0.1, 0.1]})
    shares = pd.Series({"a": 0.25, "b": 0.05})
    summary = summarise(runs, shares, limit=0.2)
    assert summary["run_flag_rate"] == 0.25
    assert summary["records_with_a_flagged_run"] == 1
    assert summary["record_run_flag_rate_max"] == 0.5
    assert summary["record_flag_rate"] == 0.5 and summary["n_records_flagged"] == 1
