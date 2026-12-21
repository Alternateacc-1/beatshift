import numpy as np
import pandas as pd
import pytest
from test_stage2_svdb import write_toy_record

import ecg.stage2.svdb_eval as svdb_eval
from ecg.stage2.svdb_eval import (
    H4,
    beat_table,
    check_plan_frozen,
    detected_frame_all,
    h4_decision,
    read_svdb_record,
    registered_hashes,
)


def test_h4_has_three_outcomes_and_a_width_rule():
    assert h4_decision(0.01, 0.05) == "supported"
    assert h4_decision(-0.05, -0.01) == "contradicted"
    assert h4_decision(-0.02, 0.03) == "inconclusive"
    assert h4_decision(-0.02, 0.09).startswith("descriptive")
    assert H4 == ("gbm_causal_rr2", "gbm_causal")


def test_ecg1_is_read_by_name_and_resampled_to_360_hz(tmp_path):
    n_beats = write_toy_record(tmp_path / "svdb")
    rec = read_svdb_record(tmp_path, "800", 360)
    assert rec.fs == 360 and len(rec.signal) == 360 * 60
    assert len(rec.beat_samples) == n_beats  # the rhythm annotation is not a beat
    assert rec.beat_samples[0] == round(64 * 360 / 128)
    table = beat_table(rec, "SVDB", -1)
    assert list(table["aami_class"].value_counts().sort_index().items()) == [
        ("N", n_beats - 2),
        ("S", 1),
        ("V", 1),
    ]


def test_registered_hashes_are_read_from_the_plan():
    text = "Freeze: `results/stage2/frozen_v2.json` (SHA-256 `" + "a" * 64 + "`)."
    assert registered_hashes(text) == {"results/stage2/frozen_v2.json": "a" * 64}


def test_the_run_refuses_to_start_before_the_plan_is_frozen(monkeypatch):
    monkeypatch.setattr(svdb_eval, "FROZEN_PLAN_COMMIT", None)
    with pytest.raises(RuntimeError, match="not frozen"):
        check_plan_frozen()


def test_detections_carry_their_class_or_count_as_missed():
    ref = pd.DataFrame(
        {
            "record": ["800"] * 3,
            "sample": [100, 200, 300],
            "aami_class": ["N", "S", "V"],
            "status": ["matched", "missed", "matched"],
            "detection_sample": [101, -1, 299],
        }
    )
    det = pd.DataFrame({"record": ["800", "800"], "sample": [101, 299]})
    for name in svdb_eval.ENSEMBLES:
        det[name] = ["N", "V"]
    frame = detected_frame_all(ref, det)
    assert frame["gbm_causal_rr2"].tolist() == ["N", "missed", "V"]
    assert np.array_equal(frame["sample"], [100, 200, 300])
