import numpy as np
import pandas as pd

from ecg.evaluate import VARIANTS
from ecg.final_report import (
    GALLERY_PER_RECORD,
    gallery_beats,
    predicted_frame,
    s_by_rr_bin,
    strip_start,
    worst_records,
)


def toy_frame():
    return pd.DataFrame(
        {
            "record": ["a"] * 4 + ["b"] * 4 + ["232"] * 4,
            "sample": list(range(0, 4000, 1000)) * 3,
            "aami_class": ["N", "S", "S", "N", "N", "V", "N", "N", "S", "S", "S", "N"],
            "gbm_offline": ["N", "N", "S", "N", "N", "N", "N", "N", "N", "N", "N", "N"],
            "gbm_offline_confidence": np.linspace(0.5, 0.99, 12),
            "rr_prev_local": [1.0, 0.7, 0.95, 1.0, 1.0, 0.6, 1.0, 1.0, 0.7, 0.85, 1.05, 1.0],
        }
    )


def test_worst_records_counts_errors_and_the_main_confusion():
    table = worst_records(toy_frame(), "gbm_offline", n=2)
    assert list(table["record"]) == ["232", "a"]
    assert list(table["n_errors"]) == [3, 1]
    assert table.loc[0, "main_confusion"] == "S as N" and table.loc[0, "main_confusion_count"] == 3


def test_s_sensitivity_by_rr_bin_splits_record_232_from_the_rest():
    table = s_by_rr_bin(toy_frame(), ["gbm_offline"]).set_index(["where", "rr_prev_local_bin"])
    assert table.loc[("other records", "[0.0, 0.8)"), "n_s_beats"] == 1
    assert table.loc[("other records", "[0.0, 0.8)"), "gbm_offline_s_sensitivity"] == 0
    assert table.loc[("other records", "[0.9, 1.0)"), "gbm_offline_s_sensitivity"] == 1
    assert table.xs("record 232")["n_s_beats"].sum() == 3


def test_gallery_takes_the_most_confident_errors_with_a_cap_per_record():
    gallery = gallery_beats(toy_frame(), "gbm_offline")
    assert (gallery["aami_class"] != gallery["gbm_offline"]).all()
    assert gallery["record"].value_counts().max() <= GALLERY_PER_RECORD
    assert gallery["gbm_offline_confidence"].is_monotonic_decreasing
    assert list(gallery["record"]) == ["232", "232", "b", "a"]


def test_strip_starts_half_a_second_before_the_densest_s_stretch():
    frame = toy_frame()
    assert strip_start(frame, "232", fs=360) == 0  # never before the record starts
    frame.loc[frame["record"] == "232", "sample"] = [50_000, 60_000, 61_000, 62_000]
    frame.loc[frame["record"] == "232", "aami_class"] = ["S", "N", "S", "S"]
    assert strip_start(frame, "232", fs=360) == 60_000 - 180


def test_scored_beats_keep_the_row_of_their_saved_window():
    beats = pd.DataFrame(
        {"aami_class": ["N", "Q", "S", "V"], "record": "r", "sample": [1, 2, 3, 4]}
    )
    beats["window_row"] = np.arange(len(beats))
    windows = np.arange(4)[:, None] * np.ones((4, 5))  # row i is filled with i
    logits = {f"{m}_{p}": np.zeros((2, 4, 4)) for m, p in VARIANTS}
    temperatures = {key: 1.0 for key in logits}
    frame = predicted_frame(beats, logits, temperatures)
    assert list(frame["aami_class"]) == ["N", "S", "V"]
    assert [windows[row][0] for row in frame["window_row"]] == [0, 2, 3]
