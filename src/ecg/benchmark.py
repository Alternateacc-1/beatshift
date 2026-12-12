"""Size, CPU latency and peak memory of the served model and of the GBM: python -m ecg benchmark.

Latency per beat is the model alone on one beat. Latency per record is the whole pipeline on
a 30-minute strip: XQRS, features, model, sets and the out-of-range share for the CNN (the
API's analyze); XQRS, features and the 15 boosters for the GBM. Strips: DS1 record 101
(typical), DS1 record 215 (the most XQRS beats in DS1), and two synthetic worst cases, a
220 bpm strip and Gaussian noise. The typical record is timed 3 times, the slow strips once.
Peak memory is measured in a fresh process per model. Numbers are for this machine only.
"""

import json
import os
import platform
import subprocess
import sys
import time

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from ecg.api import inference
from ecg.config import REPO_ROOT, RESULTS_DIR, Config, load_config
from ecg.eval_features import beat_features
from ecg.features import pipeline_columns
from ecg.models.cnn import BeatCNN, parameter_count
from ecg.peak_memory import (
    RECORD_SECONDS,
    TYPICAL_RECORD,
    ds1_strip,
    gbm_paths,
    gbm_proba,
    gbm_record,
    load_gbm,
)
from ecg.preprocess import central_crop
from ecg.rpeaks import detect_peaks
from ecg.tracking import start_run

BEAT_REPEATS = 300
RECORD_REPEATS = 3
BUSIEST_RECORD = "215"
FAST_BPM = 220


def synthetic_fast_strip(fs: int, seconds: int, bpm: int, seed: int = 0) -> np.ndarray:
    """Narrow Gaussian QRS and a T wave at a fixed fast rate, on light noise, in mV."""
    rng = np.random.default_rng(seed)
    t = np.arange(fs * seconds) / fs
    signal = rng.normal(0, 0.02, len(t))
    pulse_t = np.arange(-0.3, 0.3, 1 / fs)
    qrs = np.exp(-0.5 * (pulse_t / 0.01) ** 2)
    t_wave = 0.2 * np.exp(-0.5 * ((pulse_t - 0.12) / 0.03) ** 2)
    half = len(pulse_t) // 2
    for start in np.arange(0.5, seconds - 0.5, 60 / bpm):
        i = int(start * fs)
        signal[i - half : i - half + len(pulse_t)] += qrs + t_wave
    return signal


def strips(config: Config) -> dict[str, np.ndarray]:
    """The four 30-minute test strips at 360 Hz (DS1 records only)."""
    fs = config.signal.fs
    return {
        f"ds1_{TYPICAL_RECORD}": ds1_strip(TYPICAL_RECORD, config),
        f"ds1_{BUSIEST_RECORD}": ds1_strip(BUSIEST_RECORD, config),
        f"synthetic_{FAST_BPM}bpm": synthetic_fast_strip(fs, RECORD_SECONDS, FAST_BPM),
        "noise": np.random.default_rng(1).normal(0, 0.05, fs * RECORD_SECONDS),
    }


def milliseconds(fn, repeats: int):
    """Median and 95th percentile wall time of fn(), in ms, and fn's last result."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95)), result


def child_peak_mb(model: str) -> float:
    """Peak memory of a fresh process that serves the typical record with one model."""
    result = subprocess.run(
        [sys.executable, "-m", "ecg.peak_memory", model],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])["peak_mb"]


def size_rows(config: Config, boosters: list[lgb.Booster]) -> list[dict]:
    """CNN parameters and ONNX size; GBM trees, leaves and model-file size (15 members each)."""
    onnx = inference.MODEL_DIR / "model.onnx"
    gbm_files = gbm_paths(config)
    trees = [b.trees_to_dataframe() for b in boosters]
    sizes = {
        "cnn_causal": {
            "parameters": 15 * parameter_count(BeatCNN(n_rr=3, dropout=0.0)),
            "file_kb": onnx.stat().st_size / 1024,
        },
        "gbm_causal": {
            "trees": sum(t["tree_index"].nunique() for t in trees),
            "leaves": sum(int(t["left_child"].isna().sum()) for t in trees),
            "file_kb": sum(p.stat().st_size for p in gbm_files) / 1024,
        },
    }
    return [
        {"model": model, "measure": measure, "value": value}
        for model, values in sizes.items()
        for measure, value in values.items()
    ]


def run_benchmark(config: Config | None = None) -> None:
    """Measure everything and write results/development/benchmark.csv."""
    config = config or load_config()
    model = inference.load_model(config=config)
    boosters, temperature = load_gbm(config)
    fs = config.signal.fs
    rows = size_rows(config, boosters)
    all_strips = strips(config)
    typical = all_strips[f"ds1_{TYPICAL_RECORD}"]
    peaks = detect_peaks(typical, fs)
    table, windows, _ = beat_features(pd.DataFrame({"sample": peaks}), typical, config)
    beat = table.iloc[[0]]
    central = central_crop(windows["causal"][:1], config.signal.shift_margin)
    window = central[:, None, :].astype(np.float32)
    rr = beat[model.metadata["rr_columns"]].to_numpy(dtype=np.float32)
    columns = pipeline_columns("causal", config.morphology)

    per_beat = {
        "cnn_causal": lambda: model.session.run(["proba"], {"window": window, "rr": rr}),
        "gbm_causal": lambda: gbm_proba(boosters, temperature, beat, columns),
    }
    for name, fn in per_beat.items():
        p50, p95, _ = milliseconds(fn, BEAT_REPEATS)
        rows.append(
            {
                "model": name,
                "measure": "latency_per_beat",
                "strip": "",
                "n_beats": 1,
                "p50_ms": p50,
                "p95_ms": p95,
            }
        )
    for strip_name, signal in all_strips.items():
        strip = inference.Strip(signal, fs, None)
        runs = {
            "cnn_causal": lambda s=strip: inference.analyze(s, model)["n_beats"],
            "gbm_causal": lambda s=signal: gbm_record(s, boosters, temperature, config),
        }
        repeats = RECORD_REPEATS if strip_name == f"ds1_{TYPICAL_RECORD}" else 1
        for name, fn in runs.items():
            p50, p95, n_beats = milliseconds(fn, repeats)
            print(f"{name} {strip_name}: {n_beats} beats, {p50 / 1000:.1f} s", flush=True)
            rows.append(
                {
                    "model": name,
                    "measure": "latency_per_30min_strip",
                    "strip": strip_name,
                    "n_beats": n_beats,
                    "p50_ms": p50,
                    "p95_ms": p95,
                }
            )
    for name, child in (("cnn_causal", "cnn"), ("gbm_causal", "gbm")):
        rows.append(
            {
                "model": name,
                "measure": "peak_memory_mb",
                "strip": f"ds1_{TYPICAL_RECORD}",
                "value": child_peak_mb(child),
            }
        )

    result = pd.DataFrame(rows)
    result["machine"] = f"{platform.processor()} ({os.cpu_count()} logical CPUs)"
    with start_run(config, "benchmark") as run:
        result["mlflow_run_id"] = run.info.run_id
        path = RESULTS_DIR / "development" / "benchmark.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False, float_format="%.2f", lineterminator="\n")
        mlflow.log_artifact(str(path))
    print(result.drop(columns=["machine", "mlflow_run_id"]).to_string(index=False))
    print(f"benchmark: MLflow run {run.info.run_id}")
