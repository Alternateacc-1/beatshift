"""The data behind the site's pictures agrees with the published numbers, the saved folds and,
where the saved predictions are on disk, with the predictions themselves."""

import base64
import json

import numpy as np
import pandas as pd
import pytest

from ecg.config import RESULTS_DIR, load_config, resolve_data_dir
from ecg.cv import fold_roles
from ecg.data.records import read_record
from ecg.final_report import predicted_frame
from ecg.published_numbers import NUMBERS_PATH
from ecg.site_data import SITE_DATA_DIR
from ecg.site_pages import (
    MINUTE_S,
    display_signals,
    early_beat_strips,
    opening_strip,
    shown_minutes,
)
from ecg.site_scenes import (
    CARD_RECORD,
    CARDS_EACH,
    MV_STEP,
    STRIP_RECORD,
    patient_answers,
    patient_counts,
    served_counts,
    signal_steps,
)

NUMBERS = json.loads(NUMBERS_PATH.read_text(encoding="utf-8"))
SCENES = json.loads((SITE_DATA_DIR / "scenes.json").read_text(encoding="utf-8"))
PATIENT = json.loads((SITE_DATA_DIR / "patient.json").read_text(encoding="utf-8"))
COUNTS = json.loads((RESULTS_DIR / "analysis" / "site_counts.json").read_text(encoding="utf-8"))
RESULTS = json.loads((SITE_DATA_DIR / "results.json").read_text(encoding="utf-8"))
FIVE = json.loads((SITE_DATA_DIR / "five.json").read_text(encoding="utf-8"))
DRAWN = json.loads((SITE_DATA_DIR.parent / "drawn" / "strips.json").read_text(encoding="utf-8"))
INSIDE = json.loads((SITE_DATA_DIR.parent / "drawn" / "inside.json").read_text(encoding="utf-8"))
PROCESSED = resolve_data_dir(load_config()) / "processed"
needs_predictions = pytest.mark.skipif(
    not (PROCESSED / "holdout" / "ds2_logits.npz").exists()
    or not (PROCESSED / "h3" / "gbm_logits.npz").exists(),
    reason="needs the saved predictions",
)

needs_recordings = pytest.mark.skipif(
    not (resolve_data_dir(load_config()) / "raw" / "mitdb" / f"{STRIP_RECORD}.dat").exists(),
    reason="needs the raw recordings",
)


def unpacked(text: str, kind) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=kind)


def published(key: str) -> int:
    return int(NUMBERS[key]["text"].replace(",", ""))


def test_two_answers_on_the_strip_are_wrong_and_both_are_marked_unsure():
    beats = SCENES["beats"]
    wrong = [b for b in beats if b["true"] != b["said"]]
    assert len(beats) == 25 and len(wrong) == 2 and all(b["held"] for b in wrong)
    assert len(unpacked(SCENES["strip"], np.int8)) == SCENES["seconds"] * SCENES["rate"]


def test_the_votes_average_to_the_answer_on_the_first_beat():
    votes = np.array(SCENES["votes"])
    assert votes.shape == (15, 4)
    np.testing.assert_allclose(votes.mean(axis=0), SCENES["average"], atol=0.001)
    first = SCENES["beats"][0]
    assert first["said"] == "V" and first["sure"] == pytest.approx(max(SCENES["average"]))


def test_the_cards_show_one_real_round():
    folds = json.loads((RESULTS_DIR / "folds.json").read_text(encoding="utf-8"))
    stop, train = fold_roles(folds[CARD_RECORD], load_config().cv.n_folds)
    assert [p["record"] for p in SCENES["people"]] == sorted(folds)
    for person in SCENES["people"]:
        fold = folds[person["record"]]
        expected = "test" if fold == folds[CARD_RECORD] else "stop" if fold == stop else "train"
        assert person["part"] == expected
        assert (expected == "train") == (fold in train)
    assert len(unpacked(SCENES["cards"], np.int8)) == len(folds) * CARDS_EACH * 63


def test_the_marks_of_patient_232_are_the_published_counts():
    before, after = unpacked(PATIENT["before"], np.uint8), unpacked(PATIENT["after"], np.uint8)
    assert len(before) == len(after) == PATIENT["n"] == published("p232.early")
    assert before.sum() == published("p232.found_before")
    assert after.sum() == published("p232.found_after")
    at = unpacked(PATIENT["at"], np.uint32) / 100
    assert (np.diff(at) > 0).all() and at[0] >= PATIENT["from_s"]


@needs_predictions
def test_the_counts_are_those_of_the_saved_predictions():
    temperatures = json.loads((RESULTS_DIR / "temperatures.json").read_text(encoding="utf-8"))
    beats = pd.read_parquet(PROCESSED / "holdout" / "ds2_beats.parquet")
    beats["record"] = beats["record"].astype(str)
    with np.load(PROCESSED / "holdout" / "ds2_logits.npz") as saved:
        labels = predicted_frame(beats, {k: saved[k] for k in saved.files}, temperatures)
    assert served_counts(labels) == COUNTS["served_network_on_the_test_half"]
    late = pd.read_parquet(PROCESSED / "h3" / "test_beats.parquet")
    late["record"] = late["record"].astype(str)
    with np.load(PROCESSED / "h3" / "gbm_logits.npz") as saved:
        logits = {k: saved[k] for k in ("k0", "k100")}
    answers = patient_answers(late, logits, temperatures["gbm_causal"])
    assert patient_counts(answers) == COUNTS["trees_on_232_after_minute_5"]


@needs_recordings
def test_the_strip_is_the_recording_itself():
    fs = load_config().signal.fs
    record = read_record("mitdb", STRIP_RECORD, resolve_data_dir(load_config()) / "raw", fs)
    start = round(SCENES["start_s"] * fs)
    raw = record.signal[start : start + SCENES["seconds"] * fs : fs // SCENES["rate"]]
    drawn = unpacked(SCENES["strip"], np.int8)
    assert (signal_steps(raw) == drawn).all()
    assert np.abs(drawn * MV_STEP - (raw - np.median(raw))).max() <= MV_STEP


def test_the_pages_hold_the_counted_mistakes_and_a_minute_of_signal():
    mistakes = COUNTS["served_network_on_the_test_half"]["mistakes"]
    assert [page["record"] for page in RESULTS["pages"]] == sorted(mistakes)
    for page in RESULTS["pages"]:
        assert {"wrong": page["wrong"], "n": page["n"]} == mistakes[page["record"]]
        assert len(page["bad"]) == COUNTS["minutes_shown"][page["record"]]["wrong"]
        assert len(unpacked(page["wave"], np.int8)) == MINUTE_S * 120
    worst = sorted(RESULTS["pages"], key=lambda page: -page["wrong"])
    assert FIVE == worst[:5]
    assert [page["record"] for page in FIVE] == ["232", "222", "213", "202", "219"]


def test_the_opening_strip_shows_the_first_answers_of_the_ribbon():
    opening = RESULTS["opening"]["beats"]
    ribbon = SCENES["beats"][: len(opening)]
    assert [said for _, said in opening] == [beat["said"] for beat in ribbon]
    shift = [beat["at"] - at for (at, _), beat in zip(opening, ribbon, strict=True)]
    assert max(shift) - min(shift) < 0.003


def test_the_strip_of_232_is_like_the_rest_of_the_recording():
    early = [right for _, cls, right in DRAWN["strips"][1]["beats"] if cls == "S"]
    share = published("early_232.found") / published("early_232.n_beats")
    assert sum(early) / len(early) == pytest.approx(share, abs=0.03)
    usual = [right for _, _, right in DRAWN["strips"][0]["beats"]]
    assert all(usual) and [cls for _, cls, _ in DRAWN["strips"][0]["beats"]].count("S") == 1


def test_the_look_inside_a_network_is_the_one_in_the_write_up():
    ventricular, normal = INSIDE["beats"]
    for k in range(3):
        assert (
            f"{ventricular['peak'][k]:.2f}" == NUMBERS[f"inside.peak_ventricular.{k + 1}"]["text"]
        )
        assert f"{normal['peak'][k]:.2f}" == NUMBERS[f"inside.peak_normal.{k + 1}"]["text"]
    assert ventricular["peak"][2] / normal["peak"][2] == pytest.approx(4, abs=0.1)
    shapes = [(layer["rows"], layer["steps"]) for layer in INSIDE["layers"]]
    assert shapes == [(16, 252), (32, 126), (64, 63), (64, 31), (64, 1)]


@needs_predictions
@needs_recordings
def test_the_pages_are_made_from_the_saved_predictions_and_the_recordings():
    config = load_config()
    fs, raw_dir = config.signal.fs, resolve_data_dir(config) / "raw"
    temperatures = json.loads((RESULTS_DIR / "temperatures.json").read_text(encoding="utf-8"))
    beats = pd.read_parquet(PROCESSED / "holdout" / "ds2_beats.parquet")
    beats["record"] = beats["record"].astype(str)
    with np.load(PROCESSED / "holdout" / "ds2_logits.npz") as saved:
        labels = predicted_frame(beats, {k: saved[k] for k in saved.files}, temperatures)
    signals = display_signals(sorted(labels["record"].unique()), raw_dir, config)
    minutes = shown_minutes(labels, signals, fs)
    for page, minute in zip(RESULTS["pages"], minutes, strict=True):
        assert page == {part: minute[part] for part in page}
    assert RESULTS["opening"] == opening_strip(labels, minutes, fs)
    assert DRAWN["strips"] == json.loads(json.dumps(early_beat_strips(labels, signals, fs)))
