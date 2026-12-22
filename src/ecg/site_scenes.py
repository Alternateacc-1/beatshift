"""Data for the site's pictures, and the counts behind them, from recordings and saved outputs.

Writes:
- results/analysis/site_counts.json: counts of the saved predictions that no other results file
  holds (docs/RESULTS.md prints them, marked as counted afterwards);
- site/data/scenes.json: a strip of recording 210 with the served network's saved answers, the 15
  votes on one beat, and 20 beats from each training recording for the cards;
- site/data/patient.json: every early beat of recording 232 after minute 5, found or missed
  before and after adaptation;
- the files of ecg/site_pages.py.

Nothing is scored again: the predictions are those of the registered runs. The only model that runs
is one network on two beats of a training recording (ecg/site_pages.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from ecg.calibrate import ensemble_proba
from ecg.config import MODELS_DIR, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.cv import fold_roles
from ecg.data.labels import SCORED_CLASSES
from ecg.data.records import read_record
from ecg.data.splits import DS1
from ecg.final_report import predicted_frame
from ecg.metrics import confusion_matrix
from ecg.site_data import SITE_DATA_DIR, write_json
from ecg.site_pages import (
    beat_of_each_kind,
    display_signals,
    early_beat_strips,
    early_gaps,
    gap_medians,
    inside_one_network,
    opening_strip,
    packed,
    shown_minutes,
)

DRAWN_DIR = SITE_DATA_DIR.parent / "drawn"  # read by the site builder, not by the pages
COUNTS_PATH = RESULTS_DIR / "analysis" / "site_counts.json"
SERVED = "cnn_causal"
STRIP_RECORD, STRIP_START, STRIP_SECONDS, STRIP_STEP = "210", 1623.714, 17, 3
PATIENT, FUSION_PATIENT = "232", "213"
SCORED_FROM_S = 300  # patient adaptation is scored on the beats after minute 5
ADAPTED_ON = 100
CARDS_EACH, CARD_STEP = 20, 4  # beats shown per training recording; every fourth sample is drawn
CARD_RECORD = "122"  # the person followed in blue; the round drawn is the one that tests them
MV_STEP = 0.025  # signals are stored in whole steps of this many millivolts
FIVE = 5  # recordings with the most mistakes, shown on their own
TIMING_BINS = np.arange(0.3, 1.51, 0.05)


def signal_steps(values: np.ndarray) -> np.ndarray:
    """A signal around its median, in whole steps of MV_STEP."""
    return np.clip(np.round((values - np.median(values)) / MV_STEP), -127, 127)


def saved_logits(path: Path) -> dict:
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def unsure(confidence: pd.Series) -> pd.Series:
    """The served rule: unsure when no type's probability reaches 1 - q."""
    text = (RESULTS_DIR / "conformal_thresholds.json").read_text(encoding="utf-8")
    return 1 - confidence > json.loads(text)[SERVED]["marginal"]["N"]


def served_counts(labels: pd.DataFrame) -> dict:
    """The served network on DS2: its confusion matrix, and what became of the early beats."""
    early = labels[labels["aami_class"] == "S"]
    found = early[SERVED] == "S"
    held = unsure(early[f"{SERVED}_confidence"])
    in_patient = early["record"] == PATIENT
    fusion = labels[labels["aami_class"] == "F"]
    wrong = labels["aami_class"] != labels[SERVED]
    per_record = wrong.groupby(labels["record"]).agg(["sum", "size"])
    return {
        "classes": list(SCORED_CLASSES),
        "matrix": confusion_matrix(labels["aami_class"], labels[SERVED]).tolist(),
        "early": {
            "n": len(early),
            "unsure": int(held.sum()),
            "sure_and_wrong": int((~held & ~found).sum()),
            "sure_and_right": int((~held & found).sum()),
            "missed": int((~found).sum()),
            "missed_in_232": int((~found & in_patient).sum()),
            "n_in_232": int(in_patient.sum()),
        },
        "fusion": {"n": len(fusion), "in_213": int((fusion["record"] == FUSION_PATIENT).sum())},
        "mistakes": {
            name: {"wrong": int(row["sum"]), "n": int(row["size"])}
            for name, row in per_record.iterrows()
        },
    }


def patient_answers(beats: pd.DataFrame, logits: dict, temperature: float) -> pd.DataFrame:
    """Recording 232 after minute 5: each beat, and whether the trees called it early."""
    is_patient = (beats["record"] == PATIENT).to_numpy()
    out = beats[is_patient][["sample", "aami_class"]].copy()
    for name, k in (("before", 0), ("after", ADAPTED_ON)):
        answers = ensemble_proba(logits[f"k{k}"][:, is_patient], temperature).argmax(axis=1)
        out[name] = answers == SCORED_CLASSES.index("S")
    return out


def patient_counts(answers: pd.DataFrame) -> dict:
    early = answers["aami_class"] == "S"
    return {
        "early": int(early.sum()),
        "found_before": int(answers[early]["before"].sum()),
        "found_after": int(answers[early]["after"].sum()),
        "other": int((~early).sum()),
        "false_before": int(answers[~early]["before"].sum()),
        "false_after": int(answers[~early]["after"].sum()),
    }


def early_timing(beats: pd.DataFrame, fs: int) -> dict:
    """How early the early beats of DS2 look after minute 5 to the trees that do not look ahead.

    Two of their inputs: the gap before the beat against the last ten gaps, and against the usual
    (median) gap of the recording so far.
    """
    rows = beats[(beats["aami_class"] == "S") & (beats["sample"] >= SCORED_FROM_S * fs)]
    out = {"bins": [round(float(b), 2) for b in TIMING_BINS]}
    for name, part in (
        ("232", rows[rows["record"] == PATIENT]),
        ("others", rows[rows["record"] != PATIENT]),
    ):
        out[name] = {"n": len(part)}
        for measure in ("causal_rr_prev_local", "causal_rr_prev_rec"):
            inside = part[measure].clip(TIMING_BINS[0], TIMING_BINS[-1] - 1e-9)
            counts, _ = np.histogram(inside, TIMING_BINS)
            median = round(float(part[measure].median()), 4)
            out[name][measure] = {"median": median, "counts": counts.tolist()}
    return out


def strip(labels: pd.DataFrame, member_logits: np.ndarray, temperature: float, record) -> dict:
    """The strip of recording 210, the network's answers on it, and the votes on its first beat."""
    fs = record.fs
    start = round(STRIP_START * fs)
    stop = start + STRIP_SECONDS * fs
    inside = (labels["record"] == STRIP_RECORD) & labels["sample"].between(start, stop - 1)
    rows = labels[inside]
    held = unsure(rows[f"{SERVED}_confidence"])
    votes = softmax(member_logits[:, rows["row"].iloc[0]] / temperature, axis=1)
    return {
        "record": STRIP_RECORD,
        "start_s": STRIP_START,
        "seconds": STRIP_SECONDS,
        "rate": fs // STRIP_STEP,
        "strip": packed(signal_steps(record.signal[start:stop:STRIP_STEP]), np.int8),
        "beats": [
            {"at": round((s - start) / fs, 3), "true": t, "said": p, "sure": round(c, 3), "held": h}
            for s, t, p, c, h in zip(
                rows["sample"].tolist(),
                rows["aami_class"],
                rows[SERVED],
                rows[f"{SERVED}_confidence"].tolist(),
                held.tolist(),
                strict=True,
            )
        ],
        "votes": np.round(votes, 3).tolist(),
        "average": np.round(votes.mean(axis=0), 3).tolist(),
    }


def card_people(folds: dict, n_folds: int) -> list[dict]:
    """Each training recording's part in the round that tests CARD_RECORD."""
    stop, _ = fold_roles(folds[CARD_RECORD], n_folds)
    part = {folds[CARD_RECORD]: "test", stop: "stop"}
    names = sorted(str(name) for name in DS1)
    return [{"record": name, "part": part.get(folds[name], "train")} for name in names]


def cards(features: pd.DataFrame, raw_dir: Path, config: Config) -> np.ndarray:
    """CARDS_EACH beats of every training recording, evenly spread over its scored beats."""
    signal_config = config.signal
    out = []
    for name in sorted(str(name) for name in DS1):
        signal = read_record("mitdb", name, raw_dir, signal_config.fs).signal
        rows = features[(features["record"] == name) & (features["aami_class"] != "Q")]
        picked = np.linspace(0, len(rows) - 1, CARDS_EACH).round().astype(int)
        for at in rows["sample"].to_numpy()[picked]:
            window = signal[at - signal_config.window_before : at + signal_config.window_after]
            out.append(signal_steps(window[::CARD_STEP]))
    return np.array(out)


def run_site_scenes(config: Config | None = None) -> None:
    """Write the files listed at the top of this module."""
    config = config or load_config()
    data_dir, fs = resolve_data_dir(config), config.signal.fs
    raw_dir, processed = data_dir / "raw", data_dir / "processed"
    temperatures = json.loads((RESULTS_DIR / "temperatures.json").read_text(encoding="utf-8"))
    folds = json.loads((RESULTS_DIR / "folds.json").read_text(encoding="utf-8"))

    beats = pd.read_parquet(processed / "holdout" / "ds2_beats.parquet")
    beats["record"] = beats["record"].astype(str)
    beats["row"] = np.arange(len(beats))  # its place in the saved logits
    logits = saved_logits(processed / "holdout" / "ds2_logits.npz")
    labels = predicted_frame(beats, logits, temperatures)

    late = pd.read_parquet(processed / "h3" / "test_beats.parquet")
    late["record"] = late["record"].astype(str)
    late_logits = saved_logits(processed / "h3" / "gbm_logits.npz")
    answers = patient_answers(late, late_logits, temperatures["gbm_causal"])

    signals = display_signals(sorted(labels["record"].unique()), raw_dir, config)
    minutes = shown_minutes(labels, signals, fs)
    strips = early_beat_strips(labels, signals, fs)
    network, network_counts = inside_one_network(MODELS_DIR / "cv" / SERVED)

    counts = {
        "served_network_on_the_test_half": served_counts(labels),
        "trees_on_232_after_minute_5": patient_counts(answers),
        "early_beat_timing_after_minute_5": early_timing(labels, fs),
        "median_gap_before_a_beat_s": gap_medians(labels, fs),
        "minutes_shown": {
            m["record"]: {"start_s": m["start_s"], "n": m["shown"], "wrong": len(m["bad"])}
            for m in minutes
        },
        "strips_shown": {
            s["record"]: {"start_s": s["start_s"], "gap_before_early_s": early_gaps(s)}
            for s in strips
        },
        "inside_one_network": network_counts,
    }
    COUNTS_PATH.write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8", newline="\n")

    record = read_record("mitdb", STRIP_RECORD, raw_dir, fs)
    features = pd.read_parquet(processed / "features_ds1.parquet")
    features["record"] = features["record"].astype(str)
    scenes = strip(labels, logits[SERVED], temperatures[SERVED], record)
    scenes["people"] = card_people(folds, config.cv.n_folds)
    scenes["cards"] = packed(cards(features, raw_dir, config), np.int8)
    write_json("scenes.json", scenes)

    early = answers[answers["aami_class"] == "S"]
    patient = {"record": PATIENT, "from_s": SCORED_FROM_S, "n": len(early)}
    patient["at"] = packed(np.round(early["sample"] / fs * 100), np.uint32)  # in 0.01 s
    patient["before"] = packed(early["before"], np.uint8)
    patient["after"] = packed(early["after"], np.uint8)
    write_json("patient.json", patient)

    pages = [
        {
            "record": m["record"],
            "wrong": m["wrong"],
            "n": m["n"],
            "bad": m["bad"],
            "wave": m["wave"],
        }
        for m in minutes
    ]
    opening = opening_strip(labels, minutes, fs)
    write_json("results.json", {"pages": pages, "opening": opening})
    write_json("five.json", sorted(pages, key=lambda page: -page["wrong"])[:FIVE])
    kinds = beat_of_each_kind(labels, signals, config)
    DRAWN_DIR.mkdir(exist_ok=True)
    write_json("strips.json", {"strips": strips, "kinds": kinds}, DRAWN_DIR)
    write_json("inside.json", network, DRAWN_DIR)
