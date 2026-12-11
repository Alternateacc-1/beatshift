"""The API uses the training code's own functions, and runs without the training packages."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from golden import EXPECTED, snippet_path

import ecg.api.inference as inference
import ecg.conformal as conformal
import ecg.data.records as records
import ecg.eval_features as eval_features
import ecg.rpeaks as rpeaks
from ecg.config import REPO_ROOT


def test_the_api_calls_the_functions_the_final_evaluation_used():
    assert inference.detect_peaks is rpeaks.detect_peaks
    assert inference.beat_features is eval_features.beat_features
    assert inference.resample is records.resample


def test_analyze_feeds_xqrs_peaks_of_the_resampled_signal_to_beat_features(monkeypatch):
    calls = []
    original = inference.beat_features

    def spy(beats, signal, config):
        calls.append((beats["sample"].to_numpy().copy(), signal.copy()))
        return original(beats, signal, config)

    monkeypatch.setattr(inference, "beat_features", spy)
    model = inference.load_model()
    strip = np.load(snippet_path("mitdb_101"))
    inference.analyze(inference.Strip(strip, 360, None), model)
    assert len(calls) == 1
    samples, signal = calls[0]
    np.testing.assert_array_equal(signal, strip)
    np.testing.assert_array_equal(samples, rpeaks.detect_peaks(strip, 360))


@pytest.mark.parametrize("seed", range(5))
def test_marginal_set_and_flag_equal_the_frozen_conformal_functions(seed):
    rng = np.random.default_rng(seed)
    proba = rng.dirichlet(np.ones(4) * 0.5, size=2000)
    for q in (0.05, 0.4168758593813279, 0.49):
        frozen_sets = conformal.prediction_sets(proba, np.full(4, q))
        api_sets = inference.marginal_set(proba, q)
        np.testing.assert_array_equal(api_sets, frozen_sets)
        np.testing.assert_array_equal(
            inference.low_confidence(api_sets), conformal.low_confidence(frozen_sets)
        )


def test_marginal_set_equals_the_frozen_one_exactly_at_the_threshold():
    q = 0.4168758593813279
    top = np.float64(np.float32(1 - q))  # a float32 ONNX output cast to float64
    values = [1 - q, np.nextafter(1 - q, 0), np.nextafter(1 - q, 1), top]
    proba = np.array([[v, 1 - v, 0, 0] for v in values])
    for qq in (q, np.nextafter(q, 0), np.nextafter(q, 1)):
        np.testing.assert_array_equal(
            inference.marginal_set(proba, qq), conformal.prediction_sets(proba, np.full(4, qq))
        )


BLOCKED_IMPORT_SCRIPT = """
import importlib.abc, io, json, sys

BLOCKED = {"torch", "lightgbm", "mlflow", "pyarrow"}

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked in the serving test: {name}")
        return None

sys.meta_path.insert(0, Block())

import numpy as np
from fastapi.testclient import TestClient
from ecg.api.app import app

client = TestClient(app)
assert client.get("/health").status_code == 200
buffer = io.BytesIO()
np.save(buffer, np.load(sys.argv[1]))
response = client.post(
    "/v1/analyze",
    files={"files": ("strip.npy", buffer.getvalue())},
    data={"fs": "360", "units": "mV"},
)
assert response.status_code == 200, response.text
labels = [b["label"] for b in response.json()["beats"]]
expected = json.load(open(sys.argv[2], encoding="utf-8"))["mitdb_201"]["label"]
assert labels == expected, (labels, expected)
loaded = sorted(BLOCKED & {m.split(".")[0] for m in sys.modules})
assert not loaded, loaded
print("ok")
"""


def test_the_api_runs_without_torch_lightgbm_mlflow_or_pyarrow():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            BLOCKED_IMPORT_SCRIPT,
            str(snippet_path("mitdb_201")),
            str(EXPECTED),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("ok")


def test_beat_features_handles_no_beats():
    config = inference.load_model().config
    table, windows, reasons = eval_features.beat_features(
        pd.DataFrame({"sample": np.array([], dtype=np.int64)}), np.zeros(3600), config
    )
    assert len(table) == 0 and len(reasons) == 0 and windows["causal"].shape[0] == 0
