import numpy as np
import pandas as pd
import pytest

from ecg.config import RESULTS_DIR, load_config
from ecg.stage2.svdb_followup import (
    add_groups,
    pattern_row,
    peak_to_peak,
    record_rr,
    run_lengths,
    s_groups,
)

CONFIG = load_config()
CUTOFF = 0.92


def rr_rows(seconds, classes):
    samples = np.cumsum([100, *np.round(np.array(seconds) * 360).astype(int)])
    return add_groups(record_rr(samples, np.array(classes), [CUTOFF], CONFIG), CUTOFF)


def test_run_lengths_counts_each_run_of_s_beats():
    flags = np.array([True, False, True, True, True, False, False, True])
    assert run_lengths(flags).tolist() == [1, 0, 3, 3, 3, 0, 0, 1]


def test_an_early_s_beat_in_a_normal_record_is_premature_but_not_hidden():
    rows = rr_rows([0.8] * 20 + [0.5] + [0.8] * 5, ["N"] * 21 + ["S"] + ["N"] * 5)
    s = rows[rows["aami_class"] == "S"]
    assert s["premature"].all() and not s["hidden"].any()


def test_s_beats_that_set_the_median_are_hidden_and_b2_reveals_them():
    # Groups of one long and three short intervals: the median interval is an S-to-S one.
    rows = rr_rows([1.0, 0.6, 0.6, 0.6] * 20, ["N"] + ["N", "S", "S", "S"] * 20)
    row = pattern_row("toy", "1", rows, np.ones(len(rows), dtype=bool), CUTOFF, 1)
    assert row["s_to_s_median"]
    assert row["n_s_hidden"] > 50
    assert row["n_s_revealed"] == row["n_s_hidden"]


def test_s_groups_split_every_s_beat_once():
    rows = rr_rows([1.0, 0.6, 0.6, 0.6] * 20, ["N"] + ["N", "S", "S", "S"] * 20)
    rows = rows.assign(old="N", new="S")
    groups = s_groups(rows, [("old", "new")])
    assert groups["n_s"].sum() == (rows["aami_class"] == "S").sum()
    assert groups["gained"].sum() == groups["n_s"].sum()


def test_peak_to_peak_does_not_depend_on_the_sign_of_the_beat():
    signal = np.zeros(100)
    signal[50] = -2.0
    samples = np.array([50, 20])
    assert peak_to_peak(signal, samples, 5).tolist() == [2.0, 0.0]
    assert peak_to_peak(-signal, samples, 5).tolist() == [2.0, 0.0]


@pytest.mark.parametrize("name", ["gbm_causal", "gbm_causal_rr2", "cnn_causal", "cnn_causal_rr2"])
def test_the_tables_add_up_to_the_registered_per_record_results(name):
    ours = pd.read_csv(RESULTS_DIR / "stage2/svdb_followup/per_record.csv", dtype={"record": str})
    ours = ours[ours["set"] == "SVDB"].set_index("record").sort_index()
    registered = pd.read_csv(RESULTS_DIR / "stage2/svdb/per_record.csv", dtype={"record": str})
    registered = registered[registered["ensemble"] == name].set_index("record").sort_index()
    assert ours["n_s"].tolist() == registered["n_S"].tolist()
    # The registered file stores shares rounded to 4 decimals.
    half_unit = 0.5001e-4
    right, false = ours[f"{name}_S_right"], ours[f"{name}_S_false"]
    np.testing.assert_allclose(right / ours["n_s"], registered["S_se"], rtol=0, atol=half_unit)
    ppv = registered["S_ppv"]
    np.testing.assert_allclose((right / (right + false))[ppv.notna()], ppv.dropna(), atol=half_unit)
