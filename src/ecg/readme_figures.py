"""The README figures, from committed results and the saved final-run outputs.

banner.png (also the repository's social preview) shows the three headline scores over
twelve seconds of a DS1 record. hero.png shows the leakage gap, summary.png the DS2 scores
and the H3 gains. Two strips show ten seconds of a DS2 record as the served model (the causal
CNN) saw it in the final run: a typical record (per-record macro-F1 at the median) and record
232, which holds most of DS2's S beats. Each strip is the 10 s with the most S beats, and each
also gets a plain version (strip_typical_simple.png, strip_232_simple.png). No model is run:
labels and prediction sets come from the saved logits with the frozen temperature and q, and
the out-of-range flags from the saved beat signals with the frozen DS1 bands, exactly as in
the uncertainty stage.
"""

import json

import mlflow
import numpy as np
import pandas as pd

from ecg import plots
from ecg.config import REPO_ROOT, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.conformal import low_confidence, prediction_sets
from ecg.data.records import read_record
from ecg.final_report import S_RECORD, STRIP_SECONDS, strip_start
from ecg.models.gbm import CLASS_NAMES
from ecg.ood import SIGNALS, out_of_range
from ecg.plots import ACCENT, CONTEXT
from ecg.tracking import start_run
from ecg.uncertainty import (
    FINAL_DIR,
    PREREG_PATH,
    bands_and_threshold,
    check_inputs,
    load_set,
    proba_of,
)

FIGURES_DIR = REPO_ROOT / "reports" / "figures"
SERVED = "cnn_causal"
BANNER_RECORD, BANNER_SECONDS = "119", 12  # a DS1 (training) record with two V beats
VARIANTS = [("gbm", "offline"), ("gbm", "causal"), ("cnn", "offline"), ("cnn", "causal")]


def _mean_sd(path) -> dict:
    """Mean and SD over seeds from the run the CSV names; the CSV itself is rounded to 4 places."""
    run_id = pd.read_csv(path)["mlflow_run_id"].iloc[0]
    mlflow.set_tracking_uri(f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
    metrics = mlflow.get_run(run_id).data.metrics
    return {"value": metrics["macro_f1_mean"], "sd": metrics["macro_f1_sd"]}


def _interval(row: pd.Series, prefix: str) -> dict:
    return {
        "value": row[prefix],
        "low": row[f"{prefix}_ci_low"],
        "high": row[f"{prefix}_ci_high"],
    }


def plotted_numbers() -> dict[str, dict]:
    """Every number the hero and summary figures show (DS1 rows from MLflow, the rest from CSVs)."""
    numbers = {
        "leaky_gbm_offline": _mean_sd(RESULTS_DIR / "development" / "leaky.csv"),
        "cv_gbm_offline": _mean_sd(RESULTS_DIR / "cv" / "cv_gbm_offline.csv"),
    }
    scores = pd.read_csv(RESULTS_DIR / "final" / "scores.csv")
    for test_set in ("ds2", "ds2_detected"):
        for model, pipeline in VARIANTS:
            pick = (
                (scores["set"] == test_set)
                & (scores["model"] == model)
                & (scores["pipeline"] == pipeline)
            )
            numbers[f"{test_set}_{model}_{pipeline}"] = _interval(scores[pick].iloc[0], "macro_f1")
    h3 = pd.read_csv(RESULTS_DIR / "h3" / "scores.csv")
    breakdown = pd.read_csv(RESULTS_DIR / "analysis" / "h3_breakdown.csv")
    for model in ("gbm", "cnn"):
        row = h3[(h3["set"] == "ds2") & (h3["model"] == model) & (h3["k"] == 100)].iloc[0]
        numbers[f"h3_{model}_gain_k100"] = _interval(row, "macro_f1_gain")
        pick = (breakdown["set"] == "ds2_no232") & (breakdown["model"] == model)
        row = breakdown[pick & (breakdown["k"] == 100)].iloc[0]
        numbers[f"h3_{model}_gain_k100_no232"] = _interval(row, "macro_f1_gain")
    return numbers


NAMES = {"gbm": "GBM", "cnn": "CNN"}


def number_text(x: float) -> str:
    """Three decimals; a negative value that would print as -0.000 keeps its sign.

    Four decimals down to -0.0001, scientific notation closer to zero.
    """
    if f"{x:.3f}" != "-0.000":
        return f"{x:.3f}"
    return f"{x:.4f}" if x <= -1e-4 else f"{x:.1e}"


def interval_text(n: dict, signed: bool = False) -> str:
    sign = "+" if signed and n["value"] >= 0 else ""
    return f"{sign}{number_text(n['value'])} [{number_text(n['low'])}, {number_text(n['high'])}]"


def sd_row(n: dict, label: str) -> dict:
    text = f"{n['value']:.3f} ± {n['sd']:.3f}"
    low, high = n["value"] - n["sd"], n["value"] + n["sd"]
    return {
        "label": label,
        "value": n["value"],
        "low": low,
        "high": high,
        "text": text,
        "colour": ACCENT,
    }


def interval_row(n: dict, label: str, colour: str, filled=True, signed=False) -> dict:
    return {
        **n,
        "label": label,
        "text": interval_text(n, signed),
        "colour": colour,
        "filled": filled,
    }


def hero_panels(numbers: dict) -> list[dict]:
    """The leakage gap: random split and grouped CV on DS1, then DS2 (offline GBM)."""
    rows = [
        sd_row(numbers["leaky_gbm_offline"], "Random beat split, DS1\n(deliberately wrong)"),
        sd_row(numbers["cv_gbm_offline"], "Patients kept apart, DS1\n(grouped CV)"),
        interval_row(
            numbers["ds2_gbm_offline"], "Test records, DS2\n(21 of 22 people new)", ACCENT
        ),
    ]
    return [
        {
            "rows": rows,
            "xlim": (0.3, 1.0),
            "xlabel": "macro-F1 (N, S, V, F), gradient-boosted trees, offline pipeline",
            "title": "Error bars: SD over 3 seeds (DS1), 95 % record-bootstrap interval (DS2)",
            "divider": (1.5, "same 22 patients above, separate test records below"),
        }
    ]


def summary_panels(numbers: dict) -> list[dict]:
    """DS2 macro-F1 of the four variants (served model marked), and the H3 gains at k = 100."""
    left = [
        interval_row(numbers[f"ds2_{m}_{p}"], f"{NAMES[m]}, {p}", CONTEXT)
        for m, p in (("gbm", "offline"), ("gbm", "causal"), ("cnn", "offline"))
    ]
    left.append(interval_row(numbers["ds2_cnn_causal"], "CNN, causal (served)", ACCENT))
    served_xqrs = "CNN, causal (served),\nbeats found by XQRS"
    left.append(interval_row(numbers["ds2_detected_cnn_causal"], served_xqrs, ACCENT))
    right = []
    for m in ("gbm", "cnn"):
        right.append(
            interval_row(numbers[f"h3_{m}_gain_k100"], f"{NAMES[m]}, causal", ACCENT, signed=True)
        )
        label = f"{NAMES[m]}, causal,\nwithout record 232"
        n = numbers[f"h3_{m}_gain_k100_no232"]
        right.append(interval_row(n, label, ACCENT, filled=False, signed=True))
    return [
        {
            "rows": left,
            "xlim": (0.4, 0.8),
            "xlabel": "macro-F1 (N, S, V, F) on DS2, 95 % record-bootstrap interval",
            "title": "MIT-BIH DS2: 22 test records, 21 people not in training",
        },
        {
            "rows": right,
            "xlim": (-0.05, 0.42),
            "xlabel": "macro-F1 gain on the patient's beats after minute 5",
            "title": "With the patient's first 100 labelled beats (H3)",
            "zero_line": True,
            "legend": {"registered (k = 100)": True, "added at review, not registered": False},
        },
    ]


def banner_rows(numbers: dict) -> list[dict]:
    """The three headline scores: random split, grouped CV (DS1) and DS2, offline GBM."""
    return [
        {
            "label": "Same people",
            "note": "in training and test",
            "value": numbers["leaky_gbm_offline"]["value"],
            "accent": False,
        },
        {
            "label": "People kept apart",
            "note": "same data, fair split",
            "value": numbers["cv_gbm_offline"]["value"],
            "accent": True,
        },
        {
            "label": "Separate test set",
            "note": "22 other recordings",
            "value": numbers["ds2_gbm_offline"]["value"],
            "accent": True,
        },
    ]


BANNER_TAGLINE = "A heartbeat classifier looks great until you test it on new people."
BANNER_FOOTNOTE = (
    "Score: macro-F1, 1.00 is perfect. Same type of model each time. "
    "21 of the 22 test recordings are from people not in training."
)


def simple_strip_title(shown: pd.DataFrame) -> str:
    """Title naming how many annotated S beats in the strip the model calls N."""
    s_beats = shown[shown["aami_class"] == "S"]
    called_n = int((s_beats["label"] == "N").sum())
    return f"Test record {S_RECORD}: the model calls {called_n} of {len(s_beats)} S beats normal"


def typical_strip_title(shown: pd.DataFrame, record: str) -> str:
    """Title naming how many beats in the strip the model labels correctly."""
    right = int((shown["label"] == shown["aami_class"]).sum())
    return f"A typical test record, {record}: {right} of {len(shown)} beats labelled correctly"


def typical_record(per_record: pd.DataFrame) -> str:
    """The DS2 record whose causal-CNN macro-F1 is closest to the median over records.

    With an even number of records the two middle ones are equally close; the lower is taken.
    """
    rows = per_record[(per_record["model"] == "cnn") & (per_record["pipeline"] == "causal")]
    rows = rows.sort_values(["macro_f1", "record"])
    return str(rows["record"].iloc[(len(rows) - 1) // 2])


def served_beats(config: Config) -> pd.DataFrame:
    """Saved DS2 beats with the served model's label, prediction set and flags."""
    pred_dir = resolve_data_dir(config) / "processed" / "holdout"
    run = check_inputs(pred_dir, FINAL_DIR, PREREG_PATH.read_text(encoding="utf-8"))
    thresholds = json.loads((RESULTS_DIR / "conformal_thresholds.json").read_text("utf-8"))
    bands, _ = bands_and_threshold(json.loads((RESULTS_DIR / "ood_bands.json").read_text("utf-8")))
    frame = load_set(pred_dir, "ds2", run["temperatures"])
    frame = frame[frame["aami_class"] != "Q"].reset_index(drop=True)
    q = thresholds[SERVED]["marginal"]["N"]  # marginal LAC: one q for every class
    sets = prediction_sets(proba_of(frame, SERVED), np.full(len(CLASS_NAMES), q))
    frame["label"] = frame[SERVED]
    frame["prediction_set"] = ["".join(CLASS_NAMES[row]) for row in sets]
    frame["low_confidence"] = low_confidence(sets)
    frame["out_of_range"] = out_of_range(frame[SIGNALS], bands)
    return frame


def run_readme_figures(config: Config | None = None) -> None:
    """Write the banner, hero.png, summary.png and the served-model strips to reports/figures/."""
    config = config or load_config()
    numbers = plotted_numbers()
    beats = served_beats(config)
    per_record = pd.read_csv(RESULTS_DIR / "final" / "per_record.csv", dtype={"record": str})
    typical = typical_record(per_record)
    strips = {"strip_served_typical.png": typical, "strip_served_232.png": S_RECORD}
    simple = {typical: "strip_typical_simple.png", S_RECORD: "strip_232_simple.png"}
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = resolve_data_dir(config) / "raw"
    with start_run(config, "readme-figures") as run:
        banner_record = read_record("mitdb", BANNER_RECORD, raw_dir, config.signal.fs)
        ecg = banner_record.signal[: BANNER_SECONDS * banner_record.fs]
        rows = banner_rows(numbers)
        plots.banner_figure(rows, ecg, BANNER_TAGLINE, BANNER_FOOTNOTE, FIGURES_DIR / "banner.png")
        mlflow.log_param("banner_record", BANNER_RECORD)
        plots.dot_panels_figure(hero_panels(numbers), (8, 2.9), FIGURES_DIR / "hero.png")
        plots.dot_panels_figure(summary_panels(numbers), (13, 3.6), FIGURES_DIR / "summary.png")
        for name, record_name in strips.items():
            record = read_record("mitdb", record_name, raw_dir, config.signal.fs)
            start = strip_start(beats, record_name, record.fs)
            shown = beats[beats["record"] == record_name]
            plots.served_strip_figure(record, shown, start, STRIP_SECONDS, FIGURES_DIR / name)
            mlflow.log_param(name.removesuffix(".png"), record_name)
            stop = start + STRIP_SECONDS * record.fs
            in_strip = shown[(shown["sample"] >= start) & (shown["sample"] < stop)]
            if record_name == S_RECORD:
                title = simple_strip_title(in_strip)
            else:
                title = typical_strip_title(in_strip, record_name)
            path = FIGURES_DIR / simple[record_name]
            plots.simple_strip_figure(record, shown, start, STRIP_SECONDS, title, path)
        for name in ("banner.png", "hero.png", "summary.png", *strips, *simple.values()):
            mlflow.log_artifact(str(FIGURES_DIR / name))
    print(f"readme-figures: MLflow run {run.info.run_id}")
