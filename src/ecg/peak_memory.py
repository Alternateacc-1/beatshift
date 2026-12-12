"""Peak memory of serving one 30-minute strip: python -m ecg.peak_memory cnn|gbm.

Runs in its own process, started by the benchmark. Before anything else is imported, the
packages a serving image would not have are blocked, so the number covers only what serving
needs (pandas also loads pyarrow whenever it is installed). That is why the ecg imports
below sit inside the functions. Also holds the GBM serving path and the DS1 strip loader
that the benchmark times.
"""

import importlib.abc
import json
import sys

import numpy as np
import psutil

RECORD_SECONDS = 30 * 60
TYPICAL_RECORD = "101"
NOT_IN_SERVING = {"torch", "mlflow", "pyarrow", "sklearn"}
BLOCKED = {"cnn": NOT_IN_SERVING | {"lightgbm"}, "gbm": NOT_IN_SERVING | {"onnxruntime"}}


class _Block(importlib.abc.MetaPathFinder):
    def __init__(self, names: set[str]):
        self.names = names

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.names:
            raise ImportError(f"{name} is not available when measuring serving memory")
        return None


def ds1_strip(record: str, config) -> np.ndarray:
    """The first 30 minutes of a DS1 record's MLII lead at 360 Hz."""
    from ecg.config import resolve_data_dir
    from ecg.data.records import read_record

    fs = config.signal.fs
    raw_dir = resolve_data_dir(config) / "raw"
    return read_record("mitdb", record, raw_dir, fs).signal[: fs * RECORD_SECONDS]


def gbm_paths(config) -> list:
    """The 15 frozen causal GBM files, in final_eval.member_paths order."""
    from ecg.config import MODELS_DIR

    folder = MODELS_DIR / "cv" / "gbm_causal"
    return [
        folder / f"fold{fold}_seed{seed}.txt"
        for fold in range(config.cv.n_folds)
        for seed in config.cv.seeds
    ]


def load_gbm(config) -> tuple[list, float]:
    """The 15 frozen causal GBMs and their temperature."""
    import lightgbm as lgb

    from ecg.config import RESULTS_DIR

    boosters = [lgb.Booster(model_file=str(p)) for p in gbm_paths(config)]
    temperatures = json.loads((RESULTS_DIR / "temperatures.json").read_text(encoding="utf-8"))
    return boosters, temperatures["gbm_causal"]


def gbm_proba(boosters, temperature: float, table, columns) -> np.ndarray:
    from ecg.calibrate import ensemble_proba

    logits = np.stack([b.predict(table[columns], raw_score=True) for b in boosters])
    return ensemble_proba(logits, temperature)


def gbm_record(signal: np.ndarray, boosters, temperature: float, config) -> int:
    """The GBM pipeline on one strip: XQRS, features, the 15 boosters. Returns the beat count."""
    import pandas as pd

    from ecg.eval_features import beat_features
    from ecg.features import pipeline_columns
    from ecg.rpeaks import detect_peaks

    peaks = detect_peaks(signal, config.signal.fs)
    table, _, _ = beat_features(pd.DataFrame({"sample": peaks}), signal, config)
    if len(table):
        gbm_proba(boosters, temperature, table, pipeline_columns("causal", config.morphology))
    return len(table)


def peak_memory_mb() -> float:
    """Peak resident memory of this process so far, in MB."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def main(model: str) -> None:
    """Serve the typical 30-minute DS1 record once with one model, print the peak in MB."""
    sys.meta_path.insert(0, _Block(BLOCKED[model]))
    from ecg.config import load_config

    config = load_config()
    signal = ds1_strip(TYPICAL_RECORD, config)
    if model == "cnn":
        from ecg.api import inference

        strip = inference.Strip(signal, config.signal.fs, None)
        inference.analyze(strip, inference.load_model(config=config))
    else:
        boosters, temperature = load_gbm(config)
        gbm_record(signal, boosters, temperature, config)
    print(json.dumps({"peak_mb": peak_memory_mb()}))


if __name__ == "__main__":
    main(sys.argv[1])
