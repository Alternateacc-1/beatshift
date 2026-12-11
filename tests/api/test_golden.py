import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from golden import EXPECTED, SNIPPETS, expected_output, snippet_path, snippet_signal

from ecg.api.app import app
from ecg.config import load_config, resolve_data_dir
from ecg.final_eval import member_paths

PROBABILITY_ATOL = 1e-4
GOLDEN = json.loads(EXPECTED.read_text(encoding="utf-8"))
client = TestClient(app)


def post_snippet(name: str) -> dict:
    buffer = io.BytesIO()
    np.save(buffer, np.load(snippet_path(name)))
    response = client.post(
        "/v1/analyze",
        files={"files": (f"{name}.npy", buffer.getvalue())},
        data={"fs": "360", "units": "mV"},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_api_reproduces_the_golden_snippet(name):
    expected = GOLDEN[name]
    got = post_snippet(name)
    beats = got["beats"]
    assert got["n_detected"] == expected["n_detected"]
    assert [b["sample"] for b in beats] == expected["sample"]
    assert [b["label"] for b in beats] == expected["label"]
    assert [b["prediction_set"] for b in beats] == expected["prediction_set"]
    assert [b["low_confidence"] for b in beats] == expected["low_confidence"]
    proba = np.array([[b["probabilities"][c] for c in "NSVF"] for b in beats])
    np.testing.assert_allclose(proba, expected["probabilities"], atol=PROBABILITY_ATOL)


def test_the_golden_snippets_cover_s_v_and_flagged_beats():
    labels = [label for g in GOLDEN.values() for label in g["label"]]
    assert {"N", "S", "V"} <= set(labels)
    assert any(flag for g in GOLDEN.values() for flag in g["low_confidence"])


DATA_AND_MODELS = (resolve_data_dir(load_config()) / "raw" / "mitdb").exists() and all(
    p.exists() for _, _, p in member_paths("cnn", "causal", load_config())
)


@pytest.mark.data
@pytest.mark.skipif(not DATA_AND_MODELS, reason="needs data/raw and the frozen models")
@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_golden_values_rebuild_from_the_raw_record(name):
    config = load_config()
    record, start_s, seconds = SNIPPETS[name]
    signal = snippet_signal(record, start_s, seconds, config)
    np.testing.assert_array_equal(signal, np.load(snippet_path(name)))
    rebuilt = expected_output(signal, config)
    stored = GOLDEN[name]
    for key in ("n_detected", "sample", "label", "prediction_set", "low_confidence"):
        assert rebuilt[key] == stored[key]
    np.testing.assert_allclose(rebuilt["probabilities"], stored["probabilities"], atol=1e-9)
