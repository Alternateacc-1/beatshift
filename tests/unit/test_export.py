import json

import numpy as np
import pytest
import torch

import ecg.export as export
from ecg.calibrate import ensemble_proba
from ecg.config import RESULTS_DIR, load_config
from ecg.data.download import sha256_of
from ecg.final_eval import FROZEN_FEATURE_HASH, member_paths
from ecg.models.cnn import BeatCNN

METADATA = export.SERVED_DIR / "metadata.json"
ONNX = export.SERVED_DIR / "model.onnx"
FROZEN_MODELS_PRESENT = all(p.exists() for _, _, p in member_paths("cnn", "causal", load_config()))


def small_ensemble(n_members=3, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    members = [BeatCNN(n_rr=3, dropout=0.3).eval() for _ in range(n_members)]
    means = rng.uniform(0.5, 1.0, size=(n_members, 3))
    sds = rng.uniform(0.1, 0.3, size=(n_members, 3))
    return export.EnsembleCNN(members, means, sds, temperature=1.3).eval(), means, sds


def random_beats(n=20, seed=1):
    rng = np.random.default_rng(seed)
    windows = rng.normal(size=(n, 252)).astype(np.float32)
    rr = rng.uniform(0.4, 1.5, size=(n, 3))
    return windows, rr


def test_ensemble_module_matches_ensemble_proba():
    ensemble, means, sds = small_ensemble()
    windows, rr = random_beats()
    x = torch.as_tensor(windows)[:, None, :]
    with torch.no_grad():
        got = ensemble(x, torch.as_tensor(rr, dtype=torch.float32)).numpy()
        logits = [
            member(x, torch.as_tensor((rr - means[i]) / sds[i], dtype=torch.float32)).numpy()
            for i, member in enumerate(ensemble.members)
        ]
    expected = ensemble_proba(np.stack(logits).astype(np.float64), 1.3)
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_exported_graph_matches_torch_for_any_number_of_beats(tmp_path):
    ensemble, _, _ = small_ensemble()
    path = tmp_path / "model.onnx"
    export.export_onnx(ensemble, path, window_length=252)
    for n in (1, 7, 300):
        windows, rr = random_beats(n, seed=n)
        with torch.no_grad():
            expected = ensemble(
                torch.as_tensor(windows)[:, None, :], torch.as_tensor(rr, dtype=torch.float32)
            ).numpy()
        got = export.onnx_proba(path, windows, rr)
        assert got.shape == (n, 4)
        np.testing.assert_allclose(got, expected, atol=export.PARITY_ATOL)


def test_exported_file_holds_no_paths_or_stack_traces(tmp_path):
    ensemble, _, _ = small_ensemble()
    path = tmp_path / "model.onnx"
    export.export_onnx(ensemble, path, window_length=252)
    for file in (path, ONNX):
        content = file.read_bytes()
        assert b"stack_trace" not in content
        assert b".py" not in content


def test_metadata_describes_the_committed_model_file():
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    assert metadata["onnx_sha256"] == sha256_of(ONNX)
    assert metadata["class_names"] == ["N", "S", "V", "F"]
    assert metadata["feature_settings_hash"] == FROZEN_FEATURE_HASH
    assert metadata["conformal"]["source_sha256"] == sha256_of(
        RESULTS_DIR / "conformal_thresholds.json"
    )
    assert metadata["ood"]["source_sha256"] == sha256_of(RESULTS_DIR / "ood_bands.json")
    assert metadata["parity_max_abs_diff"] <= export.PARITY_ATOL


def test_marginal_q_below_one_half_so_a_set_holds_at_most_one_class():
    # A class is in the set when p >= 1 - q. With q < 0.5 that needs p > 0.5, which at
    # most one class can have, so a marginal set is empty or a single class.
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    assert 0 < metadata["conformal"]["q"] < 0.5


@pytest.mark.skipif(not FROZEN_MODELS_PRESENT, reason="needs the frozen models in models/cv")
def test_onnx_matches_the_frozen_torch_members():
    config = load_config()
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    assert [m["sha256"] for m in metadata["members"]] == [
        sha256_of(p) for _, _, p in member_paths("cnn", "causal", config)
    ]
    difference = export.parity_difference(ONNX, config, metadata["temperature"])
    assert difference <= export.PARITY_ATOL
