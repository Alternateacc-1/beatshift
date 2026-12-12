"""The served labels of a beat do not depend on the signal after that beat's window.

XQRS looks at the whole strip, so it is replaced here by fixed peak positions: the test
checks the rest of the served path (features, windows, ONNX ensemble, set and flag).
"""

import numpy as np
import pytest
from golden import snippet_path

from ecg.api import inference
from ecg.preprocess import snap_radius
from ecg.rpeaks import detect_peaks

STRIP = np.load(snippet_path("mitdb_201"))
PER_BEAT_FIELDS = ("label", "probabilities", "prediction_set", "low_confidence", "out_of_range")


@pytest.fixture(scope="module")
def model():
    return inference.load_model()


@pytest.fixture
def fixed_peaks(monkeypatch):
    peaks = detect_peaks(STRIP, 360)
    monkeypatch.setattr(inference, "detect_peaks", lambda signal, fs: peaks)
    return peaks


def window_end(model, peak: int) -> int:
    """Last sample a causal window can reach: snap radius plus the samples after the peak."""
    sig = model.config.signal
    return peak + snap_radius(sig) + sig.window_after - 1


def per_beat(response: dict) -> dict[int, dict]:
    return {b["sample"]: {f: b[f] for f in PER_BEAT_FIELDS} for b in response["beats"]}


@pytest.mark.parametrize("position", [0, 5, -3])
def test_a_beat_ignores_the_signal_after_its_window(model, fixed_peaks, position):
    before = inference.analyze(inference.Strip(STRIP, 360, None), model)
    beat = before["beats"][position]["sample"]
    cut = window_end(model, beat) + 1

    changed = STRIP.copy()
    changed[cut:] += np.random.default_rng(1).normal(0, 0.5, len(STRIP) - cut)
    after = inference.analyze(inference.Strip(changed, 360, None), model)

    old, new = per_beat(before), per_beat(after)
    for sample in [s for s in old if s <= beat]:
        assert new[sample] == old[sample]
    # The later beats do see the noise, so the test is not trivially true.
    later = [s for s in old if s > beat]
    if later:
        assert any(new[s]["probabilities"] != old[s]["probabilities"] for s in later)
