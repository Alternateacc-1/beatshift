"""Inputs for the model the project site runs in the browser, from DS1 training records only.

Writes site/data/live.json: three 10 s DS1 strips with the served model's inputs (beat windows and
RR features), so the page can run the ONNX file itself.
DS1 is training data, so these labels are optimistic; the page says so. The probabilities from
onnxruntime in Python are stored too, for the browser and the parity test to compare against.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from ecg.config import REPO_ROOT, Config, load_config, resolve_data_dir
from ecg.data.records import read_record
from ecg.final_report import STRIP_SECONDS
from ecg.models.gbm import CLASS_NAMES
from ecg.preprocess import central_crop

SITE_DATA_DIR = REPO_ROOT / "site" / "data"
MODEL_DIR = REPO_ROOT / "models" / "ecg_cnn_causal_v1"
RR_COLUMNS = ["causal_rr_prev", "causal_rr_prev_local", "causal_rr_prev_rec"]
# DS1 strips for the in-browser model, one per class it should show: the record and the
# class whose beats the 10 s stretch is chosen to hold most of.
LIVE_STRIPS = {"101": "N", "119": "V", "209": "S"}
SERVED = "CNN, causal (served)"


def busiest_start(beats: pd.DataFrame, cls: str, fs: int) -> int:
    """First sample of the 10 s stretch with the most beats of one class (never below 0)."""
    samples = beats["sample"].to_numpy()
    is_cls = (beats["aami_class"] == cls).to_numpy()
    width = STRIP_SECONDS * fs
    counts = [is_cls[(samples >= s) & (samples < s + width)].sum() for s in samples]
    return max(0, int(samples[int(np.argmax(counts))]) - fs // 2)


def in_strip(beats: pd.DataFrame, start: int, fs: int) -> pd.DataFrame:
    stop = start + STRIP_SECONDS * fs
    return beats[(beats["sample"] >= start) & (beats["sample"] < stop)]


def strip(record_id: str, test_set: str, model: str, source: str, start: int, signal) -> dict:
    return {
        "record": record_id,
        "set": test_set,
        "model": model,
        "source": source,
        "start_sample": start,
        "signal": signal,
        "beats": [],
    }


def live_item(record_id, shown, central, signal, start, session, fs, source) -> dict:
    """One strip for the in-browser model: inputs, signal and the Python ONNX output."""
    # Rounded first, so the stored inputs are exactly what both runtimes see.
    window = np.round(central, 4).astype(np.float32)
    rr = np.round(shown[RR_COLUMNS].to_numpy(), 6).astype(np.float32)
    proba = session.run(["proba"], {"window": window[:, None, :], "rr": rr})[0]
    trace = [round(float(x), 3) for x in signal[start : start + STRIP_SECONDS * fs]]
    item = strip(record_id, "DS1", SERVED, source, start, trace)
    for i, (_, beat) in enumerate(shown.iterrows()):
        item["beats"].append(
            {
                "at": int(beat["sample"]) - start,
                "true": beat["aami_class"],
                "window": [float(x) for x in window[i]],
                "rr": [float(x) for x in rr[i]],
                "python": [round(float(x), 6) for x in proba[i]],
            }
        )
    return item


def live_session() -> ort.InferenceSession:
    return ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"])


def live_rows(features: pd.DataFrame, record_id: str, start: int, fs: int) -> pd.DataFrame:
    """The scored beats of one live strip."""
    rows = features["record"].astype(str) == record_id
    return in_strip(features[rows & (features["aami_class"] != "Q")], start, fs)


def live_starts(features: pd.DataFrame, fs: int) -> dict[str, int]:
    """Where each live strip starts: the 10 s holding most beats of its class (clean beats)."""
    starts = {}
    for record_id, cls in LIVE_STRIPS.items():
        rows = features["record"].astype(str) == record_id
        starts[record_id] = busiest_start(features[rows & (features["aami_class"] != "Q")], cls, fs)
    return starts


def live_strips(config: Config, raw_dir) -> list[dict]:
    """Clean DS1 strips with the served model's inputs and its Python output on them."""
    fs = config.signal.fs
    data_dir = resolve_data_dir(config) / "processed"
    features = pd.read_parquet(data_dir / "features_ds1.parquet")
    windows = central_crop(np.load(data_dir / "windows_ds1_causal.npy"), config.signal.shift_margin)
    if len(windows) != len(features):
        raise ValueError("windows do not match the feature table; rerun: python -m ecg features")
    session = live_session()
    source = "the served ONNX file, run on DS1 training records"
    out = []
    for record_id, start in live_starts(features, fs).items():
        shown = live_rows(features, record_id, start, fs)
        signal = read_record("mitdb", record_id, raw_dir, fs).signal
        central = windows[shown.index.to_numpy()]
        out.append(live_item(record_id, shown, central, signal, start, session, fs, source))
    return out


def write_json(name: str, data, folder: Path = SITE_DATA_DIR) -> None:
    path = folder / name
    text = json.dumps(data, separators=(",", ":")) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"site data: {path.relative_to(REPO_ROOT).as_posix()}")


def run_site_data(config: Config | None = None) -> None:
    """Write site/data/live.json."""
    config = config or load_config()
    raw_dir = resolve_data_dir(config) / "raw"
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    common = {
        "fs": config.signal.fs,
        "seconds": STRIP_SECONDS,
        "classes": list(CLASS_NAMES),
        "threshold": 1 - metadata["conformal"]["q"],
    }
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_json("live.json", {**common, "live": live_strips(config, raw_dir)})
