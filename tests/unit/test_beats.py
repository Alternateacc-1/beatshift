import numpy as np
import pandas as pd

from ecg.data.beats import COLUMNS, assign_folds, class_counts, per_record_counts, record_beats
from ecg.data.records import Record


def make_record(record_id, symbols):
    samples = np.arange(len(symbols)) * 300 + 100
    return Record("mitdb", record_id, 360, np.zeros(10), samples, np.asarray(symbols))


def test_record_beats_has_one_row_per_beat_with_aami_class():
    table = record_beats(make_record("201", ["N", "a", "V", "f"]), subject="201", split="DS1")
    assert list(table.columns) == COLUMNS
    assert table["aami_class"].tolist() == ["N", "S", "V", "Q"]
    assert table["sample"].tolist() == [100, 400, 700, 1000]
    assert (table["fold"] == -1).all()


def small_table():
    parts = [
        record_beats(make_record("101", ["N", "N", "A"]), "101", "DS1"),
        record_beats(make_record("106", ["N", "V", "V"]), "106", "DS1"),
        record_beats(make_record("100", ["N", "F"]), "100", "DS2"),
    ]
    return pd.concat(parts, ignore_index=True)


def test_per_record_counts_includes_zero_columns():
    counts = per_record_counts(small_table())
    assert list(counts.columns) == ["N", "S", "V", "F", "Q", "total"]
    assert counts.loc[("mitdb", "DS1", "101")].tolist() == [2, 1, 0, 0, 0, 3]
    assert counts.loc[("mitdb", "DS2", "100")].tolist() == [1, 0, 0, 1, 0, 2]


def test_class_counts_per_split():
    counts = class_counts(small_table())
    assert counts.loc["DS1"].tolist() == [3, 1, 2, 0, 0, 6]
    assert counts.loc["DS2"].tolist() == [1, 0, 0, 1, 0, 2]


def test_assign_folds_only_touches_ds1_and_keeps_records_whole():
    parts = []
    for i in range(10):
        symbols = ["N", "A", "V"] if i < 5 else ["N", "N"]
        parts.append(record_beats(make_record(f"r{i}", symbols), f"r{i}", "DS1"))
    parts.append(record_beats(make_record("100", ["N", "A", "V"]), "100", "DS2"))
    table, folds = assign_folds(pd.concat(parts, ignore_index=True), n_folds=5, seed=0)

    assert (table.loc[table["split"] == "DS2", "fold"] == -1).all()
    assert "100" not in folds
    assert table.groupby("record")["fold"].nunique().max() == 1
    ds1 = table[table["split"] == "DS1"]
    assert (ds1["record"].map(folds) == ds1["fold"]).all()
    assert sorted(ds1["fold"].unique()) == [0, 1, 2, 3, 4]
