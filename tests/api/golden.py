"""Golden snippets: two short DS1 strips and their expected output, built without the API.

The expected values follow the final evaluation's own path for detected peaks:
read_record, the snippet, XQRS, final_eval._record_part, cnn_member_logits on the CPU for
the 15 frozen causal members, calibrate.ensemble_proba, then the frozen
conformal.prediction_sets and conformal.low_confidence with the stored marginal q.

To rebuild them (needs data/raw and models/cv): python tests/api/golden.py
"""

import json

import numpy as np
import pandas as pd

from ecg.calibrate import ensemble_proba
from ecg.config import REPO_ROOT, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.conformal import low_confidence, prediction_sets
from ecg.data.records import read_record
from ecg.data.splits import DS1
from ecg.export import cpu_config
from ecg.final_eval import _record_part, cnn_member_logits, member_paths
from ecg.models.gbm import CLASS_NAMES
from ecg.rpeaks import detect_peaks

FIXTURES = REPO_ROOT / "tests" / "fixtures"
EXPECTED = FIXTURES / "golden.json"
# name: (DS1 record, start in seconds, length in seconds)
SNIPPETS = {"mitdb_101": ("101", 0, 30), "mitdb_201": ("201", 1205, 30)}
# A beat whose top probability is this close to 1 - q could flip its flag on rounding.
BORDER = 1e-4


def snippet_path(name: str):
    return FIXTURES / f"golden_{name}.npy"


def snippet_signal(record: str, start_s: int, seconds: int, config: Config) -> np.ndarray:
    """The raw MLII signal (mV, float64, 360 Hz) of a DS1 record from start_s on."""
    if record not in DS1:
        raise ValueError(f"golden snippets come from DS1 only, not {record}")
    rec = read_record("mitdb", record, resolve_data_dir(config) / "raw", config.signal.fs)
    first = start_s * config.signal.fs
    return rec.signal[first : first + seconds * config.signal.fs].copy()


def expected_output(signal: np.ndarray, config: Config) -> dict:
    """Per-beat samples, labels, probabilities, sets and flags, via the final-eval path."""
    cpu = cpu_config(config)
    temperatures = json.loads((RESULTS_DIR / "temperatures.json").read_text(encoding="utf-8"))
    thresholds = json.loads((RESULTS_DIR / "conformal_thresholds.json").read_text("utf-8"))
    q = np.array([thresholds["cnn_causal"]["marginal"][c] for c in CLASS_NAMES])

    peaks = detect_peaks(signal, cpu.signal.fs)
    table, windows, _ = _record_part(pd.DataFrame({"sample": peaks}), signal, cpu)
    logits = [
        cnn_member_logits(path, "causal", table, windows["causal"], cpu)
        for _, _, path in member_paths("cnn", "causal", cpu)
    ]
    proba = ensemble_proba(np.stack(logits), temperatures["cnn_causal"])
    sets = prediction_sets(proba, q)
    return {
        "n_detected": len(peaks),
        "sample": table["sample"].astype(int).tolist(),
        "label": CLASS_NAMES[proba.argmax(axis=1)].tolist(),
        "probabilities": proba.tolist(),
        "prediction_set": [CLASS_NAMES[s].tolist() for s in sets],
        "low_confidence": low_confidence(sets).tolist(),
        "margin_to_threshold": float(np.abs(proba.max(axis=1) - (1 - q[0])).min()),
    }


def write_fixtures() -> None:
    """Save the snippets and golden.json; refuse a snippet with a beat near the threshold."""
    config = load_config()
    golden = {}
    for name, (record, start_s, seconds) in SNIPPETS.items():
        signal = snippet_signal(record, start_s, seconds, config)
        expected = expected_output(signal, config)
        if expected["margin_to_threshold"] < BORDER:
            raise RuntimeError(f"{name}: a beat lies within {BORDER} of 1 - q; pick another")
        np.save(snippet_path(name), signal)
        golden[name] = {"record": record, "start_s": start_s, "seconds": seconds, **expected}
        print(name, len(expected["sample"]), "beats", pd.Series(expected["label"]).value_counts())
    EXPECTED.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_fixtures()
