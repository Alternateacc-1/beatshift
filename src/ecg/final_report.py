"""Tables and figures from the saved final-evaluation outputs: python -m ecg final-report.

Everything here is read from what final-eval saved (results/final and the per-member logits
under data/processed/holdout), plus the raw signal of one DS2 record for the ECG strip. No
model is loaded and no registered number is recomputed differently.
"""

import json

import mlflow
import numpy as np
import pandas as pd

from ecg import plots
from ecg.config import REPO_ROOT, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.data.labels import SCORED_CLASSES
from ecg.data.records import read_record
from ecg.evaluate import VARIANTS, ensemble_predictions
from ecg.metrics import confusion_matrix
from ecg.preprocess import central_crop
from ecg.tracking import start_run

FINAL_DIR = RESULTS_DIR / "final"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
# The record that holds three quarters of DS2's S beats, and the one that holds its F beats.
S_RECORD, F_RECORD = "232", "213"
RR_BINS = [0, 0.8, 0.9, 1.0, 1.1, np.inf]
GALLERY_SIZE, GALLERY_PER_RECORD = 12, 2
STRIP_SECONDS = 10


def predicted_frame(beats: pd.DataFrame, logits: dict, temperatures: dict) -> pd.DataFrame:
    """Scored beats (no Q) with each ensemble's predicted class and its confidence."""
    frame = beats.copy()
    for model, pipeline in VARIANTS:
        key = f"{model}_{pipeline}"
        proba, predicted = ensemble_predictions(logits[key], temperatures[key])
        frame[key] = predicted
        frame[f"{key}_confidence"] = proba.max(axis=1)
    return frame[frame["aami_class"] != "Q"].reset_index(drop=True)


def worst_records(frame: pd.DataFrame, key: str, n: int = 5) -> pd.DataFrame:
    """The n records with the most misclassified beats, with their most common confusion."""
    rows = []
    for record, part in frame.groupby("record", sort=True):
        wrong = part[part["aami_class"] != part[key]]
        row = {"record": record, "n_beats": len(part), "n_errors": len(wrong)}
        row["error_rate"] = len(wrong) / len(part)
        if len(wrong):
            pairs = (wrong["aami_class"] + " as " + wrong[key]).value_counts()
            row["main_confusion"] = pairs.index[0]
            row["main_confusion_count"] = int(pairs.iloc[0])
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["n_errors", "record"], ascending=[False, True])
    return table.head(n).reset_index(drop=True)


def s_rr_table(frame: pd.DataFrame, ds1: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """RR context of S beats in record 232, in the other DS2 records and in DS1, and N beats.

    rr_prev_local is the preceding RR interval over the mean of the recent ones, rr_prev_rec
    the same over the record median: an S beat comes early, so both are usually below 1.
    """
    s_beats = frame["aami_class"] == "S"
    groups = {
        f"DS2 S beats, record {S_RECORD}": frame[s_beats & (frame["record"] == S_RECORD)],
        "DS2 S beats, other records": frame[s_beats & (frame["record"] != S_RECORD)],
        "DS2 N beats": frame[frame["aami_class"] == "N"],
        "DS1 S beats (training)": ds1[ds1["aami_class"] == "S"],
    }
    rows = []
    for name, part in groups.items():
        row = {"group": name, "n_beats": len(part)}
        for column in ("rr_prev_local", "rr_prev_rec"):
            row[f"{column}_median"] = part[column].median()
        row["share_rr_prev_local_below_0.9"] = (part["rr_prev_local"] < 0.9).mean()
        for key in keys:
            row[f"{key}_predicted_S"] = (part[key] == "S").mean() if key in part else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def s_by_rr_bin(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """S sensitivity by rr_prev_local bin, for record 232 and for the other DS2 records."""
    s = frame[frame["aami_class"] == "S"].copy()
    s["where"] = np.where(s["record"] == S_RECORD, f"record {S_RECORD}", "other records")
    s["rr_prev_local_bin"] = pd.cut(s["rr_prev_local"], RR_BINS, right=False).astype(str)
    rows = []
    for (where, rr_bin), part in s.groupby(["where", "rr_prev_local_bin"], sort=True):
        row = {"where": where, "rr_prev_local_bin": rr_bin, "n_s_beats": len(part)}
        row |= {f"{key}_s_sensitivity": (part[key] == "S").mean() for key in keys}
        rows.append(row)
    return pd.DataFrame(rows)


def gallery_beats(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """The most confident errors of one ensemble, at most GALLERY_PER_RECORD per record."""
    wrong = frame[frame["aami_class"] != frame[key]]
    wrong = wrong.sort_values(f"{key}_confidence", ascending=False)
    picked = wrong.groupby("record", sort=False).head(GALLERY_PER_RECORD)
    return picked.head(GALLERY_SIZE)


def strip_start(frame: pd.DataFrame, record: str, fs: int) -> int:
    """First sample of the 10 s stretch of a record with the most S beats (never below 0)."""
    beats = frame[frame["record"] == record]
    samples = beats["sample"].to_numpy()
    is_s = (beats["aami_class"] == "S").to_numpy()
    width = STRIP_SECONDS * fs
    counts = [is_s[(samples >= s) & (samples < s + width)].sum() for s in samples]
    return max(0, int(samples[int(np.argmax(counts))]) - fs // 2)


def _save(table: pd.DataFrame, name: str, run_id: str) -> None:
    path = ANALYSIS_DIR / name
    table.assign(mlflow_run_id=run_id).to_csv(path, index=False, lineterminator="\n")
    mlflow.log_artifact(str(path))


def run_final_report(config: Config | None = None) -> None:
    """Write the analysis tables to results/analysis/ and the figures to reports/figures/."""
    config = config or load_config()
    data_dir = resolve_data_dir(config)
    holdout = data_dir / "processed" / "holdout"
    temperatures = json.loads((RESULTS_DIR / "temperatures.json").read_text(encoding="utf-8"))
    run = json.loads((FINAL_DIR / "run.json").read_text(encoding="utf-8"))
    if run["temperatures"] != temperatures:
        raise RuntimeError("results/temperatures.json differs from the final run's temperatures")
    beats = pd.read_parquet(holdout / "ds2_beats.parquet")
    with np.load(holdout / "ds2_logits.npz") as saved:
        logits = {key: saved[key] for key in saved.files}
    windows = np.load(holdout / "ds2_causal_windows.npy")
    ds1 = pd.read_parquet(data_dir / "processed" / "features_ds1.parquet")

    beats["window_row"] = np.arange(len(beats))
    frame = predicted_frame(beats, logits, temperatures)
    offline = ["gbm_offline", "cnn_offline"]
    h1 = pd.read_csv(FINAL_DIR / "h1.csv")
    h2 = pd.read_csv(FINAL_DIR / "h2.csv")
    per_record = pd.read_csv(FINAL_DIR / "per_record.csv", dtype={"record": str})
    reliability = pd.read_csv(FINAL_DIR / "reliability.csv")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with start_run(config, "final_report") as run:
        mlflow.set_tag("evaluation", "final-analysis")
        run_id = run.info.run_id
        worst = pd.concat(
            [worst_records(frame, key).assign(ensemble=key) for key in offline],
            ignore_index=True,
        )
        _save(worst, "worst_records_ds2.csv", run_id)
        _save(s_rr_table(frame, ds1, offline), "s_rr_ds2.csv", run_id)
        _save(s_by_rr_bin(frame, offline), "s_by_rr_bin_ds2.csv", run_id)
        gallery = gallery_beats(frame, "cnn_causal")
        gallery_columns = ["record", "sample", "aami_class", "cnn_causal"]
        gallery_columns += ["cnn_causal_confidence", "causal_rr_prev_local", "rr_prev_local"]
        _save(gallery[gallery_columns], "gallery_ds2_cnn_causal.csv", run_id)

        matrices = {
            name: confusion_matrix(frame["aami_class"], frame[key])
            for name, key in (("GBM, offline", "gbm_offline"), ("CNN, offline", "cnn_offline"))
        }
        plots.confusion_figure(matrices, SCORED_CLASSES, FIGURES_DIR / "confusion_ds2.png")
        plots.per_record_figure(per_record, FIGURES_DIR / "per_record_ds2.png")
        plots.test_reliability_figure(reliability, FIGURES_DIR / "reliability_test.png")
        plots.interval_figure(h1, h2, FIGURES_DIR / "h1_h2_intervals.png")
        s_beats = frame["aami_class"] == "S"
        in_record = frame["record"] == S_RECORD
        groups = {
            f"S beats, record {S_RECORD}": frame[s_beats & in_record],
            "S beats, other DS2 records": frame[s_beats & ~in_record],
            "N beats, DS2": frame[frame["aami_class"] == "N"],
        }
        plots.rr_histogram_figure(groups, FIGURES_DIR / "s_rr_ds2.png")
        central = central_crop(windows, config.signal.shift_margin)
        plots.gallery_figure(
            gallery,
            central,
            "cnn_causal",
            config.signal.window_before,
            config.signal.fs,
            FIGURES_DIR / "gallery_ds2.png",
        )

        record = read_record("mitdb", S_RECORD, data_dir / "raw", config.signal.fs)
        start = strip_start(frame, S_RECORD, record.fs)
        strip_beats = frame[frame["record"] == S_RECORD]
        plots.strip_figure(
            record,
            strip_beats,
            "gbm_offline",
            start,
            STRIP_SECONDS,
            FIGURES_DIR / "strip_232.png",
        )
        for name in (
            "confusion_ds2.png",
            "per_record_ds2.png",
            "reliability_test.png",
            "h1_h2_intervals.png",
            "s_rr_ds2.png",
            "gallery_ds2.png",
            "strip_232.png",
        ):
            mlflow.log_artifact(str(FIGURES_DIR / name))
        mlflow.log_metric("n_scored_ds2", len(frame))
    print(worst.to_string(index=False))
    print(f"final-report: MLflow run {run_id}")
