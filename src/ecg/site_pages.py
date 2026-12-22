"""Data for the results page and for the look inside one network, with the counts behind them.

Called by ecg/site_scenes.py, which writes the files:
- site/data/results.json: one minute of each DS2 recording with the served network's mistakes;
- site/data/five.json: the same for the five recordings with the most mistakes;
- site/drawn/strips.json: the strips and beats the site builder draws into the results page;
- site/drawn/inside.json: what one network computed for two beats of training recording 119.

The predictions are the saved ones of the registered final evaluation. The only model that runs
here is one of the 15 networks, on two beats of a training recording.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg.config import Config
from ecg.data.labels import SCORED_CLASSES
from ecg.data.records import read_record
from ecg.preprocess import bandpass
from ecg.site_data import RR_COLUMNS, SITE_DATA_DIR
from ecg.train import load_checkpoint

SERVED = "cnn_causal"
MINUTE_S = 60
MINUTE_STEP = 3  # the page draws every third sample, 120 a second
SCALE = 100  # signals are stored as whole hundredths of the recording's own height
# The first strip of the page is this row of recording 210's minute: the beats of page 1's ribbon.
OPENING_RECORD, OPENING_START_S, OPENING_ROW, ROW_S = "210", 1623.714, 4, 6
STRIP_S, STRIP_STEP = 10, 2
# Recording 100 around an early beat that comes after its median gap, and a stretch of 232 with
# early beats on both sides of the one that is not; as many of them are found as in the whole.
STRIP_STARTS = {"100": 1441.273, "232": 1346.5}
KIND_RECORDS = {"N": "100", "V": "200", "S": "100", "F": "213"}
KIND_SAMPLES = 460  # from the window of the beat before to well past the beat itself
INSIDE_RECORD, INSIDE_MEMBER, INSIDE_FILTERS = "119", "fold0_seed0", [10, 1, 4]


def packed(values: np.ndarray, kind) -> str:
    """An array as base64 text, which the page unpacks into a typed array."""
    return base64.b64encode(np.asarray(values).astype(kind).tobytes()).decode("ascii")


def display_signals(records: list[str], raw_dir: Path, config: Config) -> dict:
    """Each recording's band-passed signal (zero phase, for the eye; no model reads this one)."""
    fs = config.signal.fs
    return {
        name: bandpass(read_record("mitdb", name, raw_dir, fs).signal, config.signal, "offline")
        for name in records
    }


def shown_start(beats: pd.DataFrame, signal: np.ndarray, fs: int) -> int:
    """The second at which a recording's shown minute starts.

    The minute whose share of mistakes is closest to the whole half hour; near ties go to the
    closest mix of beat types, then to the quieter signal.
    """
    at = beats["sample"].to_numpy() / fs
    wrong = (beats["aami_class"] != beats[SERVED]).to_numpy()
    types = np.array([beats["aami_class"] == cls for cls in SCORED_CLASSES], dtype=float)
    height = np.percentile(np.abs(signal), 99.8)
    best, best_start = np.inf, 0
    for start in range(20, 1735):
        inside = (at >= start) & (at < start + MINUTE_S)
        if inside.sum() < 20:
            continue
        distance = 4 * abs(wrong[inside].mean() - wrong.mean())
        distance += 0.5 * np.abs(types[:, inside].mean(axis=1) - types.mean(axis=1)).sum()
        if distance >= best:
            continue  # the last term only adds to it
        part = np.abs(signal[start * fs : (start + MINUTE_S) * fs])
        distance += 0.05 * np.percentile(part, 99.8) / height
        if distance < best:
            best, best_start = distance, start
    return best_start


def shown_minutes(labels: pd.DataFrame, signals: dict, fs: int) -> list[dict]:
    """One minute per DS2 recording: where it starts, its signal and its wrong beats."""
    out = []
    for name, beats in labels.groupby("record"):
        signal = signals[name]
        start = OPENING_START_S + 0.005 - OPENING_ROW * ROW_S
        if name != OPENING_RECORD:
            start = shown_start(beats, signal, fs)
        first = round(start * fs)
        wave = signal[first : first + MINUTE_S * fs : MINUTE_STEP]
        height = np.percentile(np.abs(wave), 99.7)
        at = beats["sample"].to_numpy() / fs - start
        inside = (at >= 0) & (at < MINUTE_S)
        wrong = (beats["aami_class"] != beats[SERVED]).to_numpy()
        out.append(
            {
                "record": name,
                "start_s": round(start, 2),
                "wrong": int(wrong.sum()),
                "n": len(beats),
                "shown": int(inside.sum()),
                "bad": [round(float(t), 2) for t in at[inside & wrong]],
                "wave": packed(np.clip(wave / height, -1.25, 1.25) * SCALE, np.int8),
            }
        )
    return out


def opening_strip(labels: pd.DataFrame, minutes: list[dict], fs: int) -> dict:
    """The row of recording 210 the page opens on, and the network's answers on it."""
    page = next(m for m in minutes if m["record"] == OPENING_RECORD)
    row_start = page["start_s"] + OPENING_ROW * ROW_S
    beats = labels[labels["record"] == OPENING_RECORD]
    at = beats["sample"].to_numpy() / fs - row_start
    inside = (at > 0) & (at < ROW_S)
    said = beats[SERVED].to_numpy()[inside]
    return {
        "row": OPENING_ROW,
        "beats": [[round(float(t), 3), s] for t, s in zip(at[inside], said, strict=True)],
    }


def ten_seconds(beats: pd.DataFrame, signal: np.ndarray, start: float, fs: int) -> dict:
    """Ten seconds of a recording: every other sample, and each beat's time, type and answer."""
    first = int(start * fs)
    at = beats["sample"].to_numpy() / fs - start
    inside = (at > 0.1) & (at < STRIP_S - 0.1)
    right = (beats["aami_class"] == beats[SERVED]).to_numpy()
    return {
        "record": beats["record"].iloc[0],
        "start_s": round(float(start), 3),
        "wave": [round(float(v), 3) for v in signal[first : first + STRIP_S * fs : STRIP_STEP]],
        "beats": [
            [round(float(t), 3), cls, bool(ok)]
            for t, cls, ok in zip(
                at[inside], beats["aami_class"].to_numpy()[inside], right[inside], strict=True
            )
        ],
    }


def early_beat_strips(labels: pd.DataFrame, signals: dict, fs: int) -> list[dict]:
    """The two strips of early beats: one that stands alone, and a run of them."""
    return [
        ten_seconds(labels[labels["record"] == name], signals[name], start, fs)
        for name, start in STRIP_STARTS.items()
    ]


def early_gaps(strip: dict) -> list[float]:
    """The gap before each early beat of a strip, in seconds."""
    beats = strip["beats"]
    return [
        round(beat[0] - before[0], 3)
        for before, beat in zip(beats, beats[1:], strict=False)
        if beat[1] == "S"
    ]


def beat_of_each_kind(labels: pd.DataFrame, signals: dict, config: Config) -> list[dict]:
    """One typical beat of each type after a normal one, with a normal beat of the same person."""
    fs, before, after = config.signal.fs, config.signal.window_before, config.signal.window_after
    out = []
    for cls, name in KIND_RECORDS.items():
        beats, signal = labels[labels["record"] == name], signals[name]
        samples, types = beats["sample"].to_numpy(), beats["aami_class"].to_numpy()
        gaps = np.diff(samples, prepend=np.nan) / fs
        usable = [
            i
            for i in range(2, len(beats) - 2)
            if samples[i] > 200 and samples[i] + 300 < len(signal)
        ]
        shape = {i: signal[samples[i] - before : samples[i] + after] for i in usable}
        normal = [i for i in usable if (types[i - 1 : i + 2] == "N").all()]
        picks = normal if cls == "N" else [i for i in usable if types[i] == cls]
        picks = [i for i in picks if types[i - 1] == "N"]

        def most_typical(candidates, group, shape=shape, gaps=gaps):
            """The beat closest to the group's median shape and to its median gap."""
            middle = np.median([shape[i] for i in group], axis=0)
            gap = np.median(gaps[candidates])
            return max(
                candidates,
                key=lambda i: np.corrcoef(shape[i], middle)[0, 1] - 2 * abs(gaps[i] - gap),
            )

        chosen = most_typical(picks, [i for i in usable if types[i] == cls])
        usual = most_typical(normal, normal)
        drawn = {}
        for part, i in (("beat", chosen), ("normal", usual)):
            start = samples[i - 1] - before
            drawn[part] = [
                round(float(v), 3) for v in signal[start : start + KIND_SAMPLES : STRIP_STEP]
            ]
        out.append({"type": cls, "record": name, **drawn})
    return out


def gap_medians(labels: pd.DataFrame, fs: int) -> dict:
    """Median gap before the normal and the early beats of recordings 100 and 232, in seconds."""
    out = {}
    for name in STRIP_STARTS:
        beats = labels[labels["record"] == name]
        gaps = beats["sample"].diff() / fs
        out[name] = {
            cls: round(float(gaps[beats["aami_class"] == cls].median()), 4) for cls in ("N", "S")
        }
    return out


def sheet(values: np.ndarray) -> dict:
    """One layer's output as a picture: a row per filter, 0 to 255 from no to strong reaction.

    Filters have no natural order, so the rows are sorted by where in the beat they react.
    """
    steps = np.arange(values.shape[1])
    centre = (values * steps).sum(axis=1) / (values.sum(axis=1) + 1e-6)
    order = np.argsort(centre, kind="stable")
    shade = np.clip(values / np.percentile(values, 99.5), 0, 1)[order] * 255
    return {"rows": values.shape[0], "steps": values.shape[1], "values": packed(shade, np.uint8)}


def inside_one_network(model_dir: Path) -> tuple[dict, dict]:
    """The outputs of every layer of one network for two real beats of recording 119.

    The beats and their inputs are those of the browser demo (site/data/live.json).
    """
    live = json.loads((SITE_DATA_DIR / "live.json").read_text(encoding="utf-8"))["live"]
    beats = next(item for item in live if item["record"] == INSIDE_RECORD)["beats"]
    ventricular = next(b for b in beats if b["true"] == "V")
    normal = [b for b in beats if b["true"] == "N"][1]
    model, checkpoint = load_checkpoint(model_dir / f"{INSIDE_MEMBER}.pt")
    assert checkpoint["rr_columns"] == RR_COLUMNS

    reactions, sheets, answers = [], [], []
    for beat in (ventricular, normal):
        rr = (np.array(beat["rr"]) - checkpoint["rr_mean"]) / checkpoint["rr_sd"]
        signal = torch.tensor(beat["window"], dtype=torch.float32)[None, None]
        with torch.no_grad():
            answers.append(model(signal, torch.tensor(rr, dtype=torch.float32)[None]))
            layers = []
            for block in model.waveform:
                layers.append(block[:3](signal)[0].numpy())  # before the block halves the length
                signal = block(signal)
            layers.append(signal.mean(dim=-1)[0, :, None].numpy())
        reactions.append(layers[0][INSIDE_FILTERS])
        sheets.append(layers)
    strongest = np.maximum(reactions[0].max(axis=1), reactions[1].max(axis=1))
    peaks = [[round(float(v), 2) for v in on.max(axis=1)] for on in reactions]
    # One temperature is fitted for the 15 networks together, so one network has none.
    chances = [torch.softmax(a, dim=1)[0].numpy().round(3).tolist() for a in answers]

    drawn = {
        "beats": [
            {
                "wave": [round(v, 2) for v in beat["window"]],
                "reaction": (on / strongest[:, None]).round(2).tolist(),
                "peak": peak,
            }
            for beat, on, peak in zip((ventricular, normal), reactions, peaks, strict=True)
        ],
        "layers": [sheet(values) for values in sheets[0]],
        "answer": chances[0],
    }
    gap, against_last_ten, _ = ventricular["rr"]
    counts = {
        "record": INSIDE_RECORD,
        "network": INSIDE_MEMBER,
        "filters": INSIDE_FILTERS,
        "peak_ventricular": peaks[0],
        "peak_normal": peaks[1],
        "gap_s": round(gap, 4),
        "last_ten_s": round(gap / against_last_ten, 4),
        "answer": dict(zip(SCORED_CLASSES, [round(p, 3) for p in chances[0]], strict=True)),
    }
    return drawn, counts
