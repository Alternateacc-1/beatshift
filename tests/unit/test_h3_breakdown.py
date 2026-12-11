import numpy as np
import pandas as pd
import pytest

from ecg import h3, h3_breakdown
from ecg.evaluate import h1_statistics
from ecg.metrics import confusion_matrix


def toy_test_set():
    rows = []
    for record in ("r1", "r2", "r3", "r4"):
        classes = ["N"] * 8 + ["S"] * 2 + ["V"] * 2 + ["F"]
        rows += [{"record": record, "aami_class": c} for c in classes]
    return pd.DataFrame(rows)


def toy_predictions(test):
    truth = test["aami_class"].to_numpy()
    worse = truth.copy()
    worse[test["aami_class"].isin(["S", "F"]).to_numpy()] = "N"
    return {"gbm": {0: worse, 100: truth}, "cnn": {0: worse, 100: worse}}


def test_per_class_f1_is_the_pooled_f1_of_each_class():
    test = toy_test_set()
    predictions = toy_predictions(test)
    rows = h3_breakdown.breakdown_rows(
        test, predictions, {"ds2": ["r1", "r2", "r3", "r4"]}, 0, 200, 0.95
    )
    row = next(r for r in rows if r["model"] == "gbm" and r["k"] == 0)
    expected = h1_statistics(confusion_matrix(test["aami_class"], predictions["gbm"][0]))
    got = [row[name] for name in h3_breakdown.STATISTICS]
    np.testing.assert_allclose(got, expected)
    assert row["f1_V"] == pytest.approx(1.0) and row["f1_S"] == pytest.approx(0.0)


def test_macro_rows_match_the_h3_gain_rows_and_a_set_can_leave_a_record_out():
    test = toy_test_set()
    predictions = toy_predictions(test)
    sets = {"ds2": ["r1", "r2", "r3", "r4"], "no_r4": ["r1", "r2", "r3"]}
    ours = pd.DataFrame(h3_breakdown.breakdown_rows(test, predictions, sets, 5, 300, 0.95))
    theirs = pd.DataFrame(h3.gain_rows(test, predictions, sets, 5, 300, 0.95))
    columns = ["macro_f1", "macro_f1_ci_low", "macro_f1_gain", "macro_f1_gain_ci_high"]
    np.testing.assert_array_equal(ours[columns].to_numpy(), theirs[columns].to_numpy())
    assert (ours.loc[ours["set"] == "no_r4", "n_beats"] == 3 * 13).all()


def test_a_breakdown_that_does_not_reproduce_the_h3_scores_is_refused():
    test = toy_test_set()
    sets = {"ds2": ["r1", "r2", "r3", "r4"]}
    predictions = toy_predictions(test)
    table = pd.DataFrame(h3_breakdown.breakdown_rows(test, predictions, sets, 0, 200, 0.95))
    scores = pd.DataFrame(h3.gain_rows(test, predictions, sets, 0, 200, 0.95))
    h3_breakdown.check_against_h3(table, scores)
    scores.loc[0, "macro_f1_gain"] += 1e-6
    with pytest.raises(RuntimeError, match="does not reproduce"):
        h3_breakdown.check_against_h3(table, scores)


def test_the_h3_figure_is_drawn_from_the_breakdown_table(tmp_path):
    from ecg import plots

    test = toy_test_set()
    sets = {"ds2": ["r1", "r2", "r3", "r4"], "ds2_no232": ["r1", "r2", "r3"]}
    table = pd.DataFrame(
        h3_breakdown.breakdown_rows(test, toy_predictions(test), sets, 0, 100, 0.95)
    )
    path = tmp_path / "h3.png"
    plots.h3_figure(table, {"ds2": "DS2", "ds2_no232": "DS2 without 232"}, 100, "note", path)
    assert path.stat().st_size > 10_000
