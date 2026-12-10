import numpy as np
import pandas as pd
import pytest
import torch
from toy import CONFIG as TOY_CONFIG
from toy import toy_features

import ecg.train as train
from ecg.cv import check_oof_complete, cross_validate, model_file, scored_beats
from ecg.preprocess import central_crop
from ecg.train import (
    augment,
    check_environment,
    cnn_fit_predict,
    crop,
    fit_rr_scaler,
    load_checkpoint,
    predict_logits,
    save_checkpoint,
    to_device,
    train_cnn,
)

SIG = TOY_CONFIG.signal
MARGIN = SIG.shift_margin
CPU_CNN = TOY_CONFIG.cnn.model_copy(
    update={"device": "cpu", "max_epochs": 3, "patience": 2, "batch_size": 64}
)
CPU_CONFIG = TOY_CONFIG.model_copy(update={"cnn": CPU_CNN})


def toy_windows(features, seed=0):
    """Widened windows whose spike height and sign depend on the class (Q looks like N)."""
    rng = np.random.default_rng(seed)
    code = features["aami_class"].map({"N": 0, "S": 1, "V": 2, "F": 3, "Q": 0}).to_numpy()
    windows = rng.normal(scale=0.2, size=(len(features), 252 + 2 * MARGIN))
    peak = SIG.window_before + MARGIN
    windows[:, peak] += np.array([5.0, 3.0, -6.0, 1.0])[code]
    windows[:, peak + 20] += np.array([0.0, 2.0, 0.0, -3.0])[code]
    return windows.astype(np.float32)


def toy_beats(n=300, n_rr=3, seed=0):
    features = toy_features(seed).iloc[:n].copy()
    features["aami_class"] = features["aami_class"].replace("Q", "N")
    y = features["aami_class"].map({"N": 0, "S": 1, "V": 2, "F": 3}).to_numpy()
    rr = np.random.default_rng(seed).normal(size=(n, n_rr))
    return toy_windows(features, seed), rr, y


def test_cuda_requested_without_cuda_stops(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        check_environment("cuda")
    check_environment("cpu")  # nothing to check on CPU


def test_missing_cublas_workspace_config_stops(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="env.ps1"):
        check_environment("cuda")


def test_crop_at_shift_zero_is_the_central_window():
    windows = torch.as_tensor(np.random.default_rng(0).normal(size=(4, 262)))
    zero = torch.zeros(4, dtype=torch.long)
    expected = central_crop(windows.numpy(), MARGIN)
    np.testing.assert_array_equal(crop(windows, zero, MARGIN).numpy(), expected)
    shifted = crop(windows, torch.tensor([-5, 5, 0, 2]), MARGIN).numpy()
    np.testing.assert_array_equal(shifted[0], windows[0, 0:252].numpy())
    np.testing.assert_array_equal(shifted[1], windows[1, 10:262].numpy())


def test_augment_keeps_the_window_length_and_changes_the_beat():
    torch.manual_seed(0)
    windows = torch.as_tensor(toy_beats()[0][:50])
    out = augment(windows, CPU_CNN, SIG, MARGIN)
    assert out.shape == (50, 252)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out, crop(windows, torch.zeros(50, dtype=torch.long), MARGIN))


def test_evaluation_ignores_the_shift_margin():
    # At evaluation the model sees only the central 252 samples, so the look-ahead stays
    # 0.45 s: changing the margin samples must not change any prediction.
    windows, rr, y = toy_beats(n=40)
    model = train.BeatCNN(n_rr=3, dropout=0.3)
    mean, sd = fit_rr_scaler(rr)
    data = to_device(windows, rr, y, mean, sd, "cpu")
    changed = windows.copy()
    changed[:, :MARGIN] = 100.0
    changed[:, -MARGIN:] = -100.0
    data_changed = to_device(changed, rr, y, mean, sd, "cpu")
    np.testing.assert_array_equal(
        predict_logits(model, data, MARGIN), predict_logits(model, data_changed, MARGIN)
    )


def test_rr_scaler_uses_the_given_rows_only():
    rr = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, sd = fit_rr_scaler(rr)
    assert mean.tolist() == [2.0, 5.0]
    assert sd.tolist() == [1.0, 1.0]  # constant column gets SD 1, not 0


def make_data(windows, rr, y, rows):
    mean, sd = fit_rr_scaler(rr[rows])
    return to_device(windows[rows], rr[rows], y[rows], mean, sd, "cpu")


def test_training_learns_the_toy_classes_on_cpu():
    windows, rr, y = toy_beats(n=800)
    rows = np.arange(800)
    train_data = make_data(windows, rr, y, rows[:600])
    stop_data = make_data(windows, rr, y, rows[600:])
    # A toy set this small needs more steps per epoch than the real settings give.
    cnn = CPU_CNN.model_copy(
        update={"max_epochs": 10, "patience": 10, "batch_size": 32, "learning_rate": 0.003}
    )
    model, best_epoch, best_score = train_cnn(train_data, stop_data, cnn, SIG, seed=0)
    assert 1 <= best_epoch <= cnn.max_epochs
    assert best_score > 0.8


def test_same_seed_gives_identical_weights_on_cpu():
    windows, rr, y = toy_beats(n=300)
    rows = np.arange(300)
    a = make_data(windows, rr, y, rows[:200])
    b = make_data(windows, rr, y, rows[200:])
    m1, _, _ = train_cnn(a, b, CPU_CNN, SIG, seed=0)
    m2, _, _ = train_cnn(a, b, CPU_CNN, SIG, seed=0)
    for p1, p2 in zip(m1.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(p1, p2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_same_seed_gives_identical_weights_on_the_gpu():
    # The real CNN (MaxPool1d, weighted cross-entropy, augmentation) on the GPU, twice.
    check_environment("cuda")
    cnn = CPU_CNN.model_copy(update={"device": "cuda", "max_epochs": 3, "patience": 3})
    windows, rr, y = toy_beats(n=800, n_rr=6)
    rows = np.arange(800)

    def gpu_data(part):
        mean, sd = fit_rr_scaler(rr[part])
        return to_device(windows[part], rr[part], y[part], mean, sd, "cuda")

    a, b = gpu_data(rows[:600]), gpu_data(rows[600:])
    m1, e1, _ = train_cnn(a, b, cnn, SIG, seed=0)
    m2, e2, _ = train_cnn(a, b, cnn, SIG, seed=0)
    m3, _, _ = train_cnn(a, b, cnn, SIG, seed=1)
    assert e1 == e2
    for p1, p2 in zip(m1.state_dict().values(), m2.state_dict().values(), strict=True):
        assert torch.equal(p1, p2)
    assert any(
        not torch.equal(p1, p3)
        for p1, p3 in zip(m1.state_dict().values(), m3.state_dict().values(), strict=True)
    )


def test_checkpoint_round_trip_gives_the_same_logits(tmp_path):
    windows, rr, y = toy_beats(n=200)
    data = make_data(windows, rr, y, np.arange(200))
    model, best_epoch, _ = train_cnn(data, data, CPU_CNN, SIG, seed=0)
    mean, sd = fit_rr_scaler(rr)
    path = tmp_path / "fold0_seed0.pt"
    about = {"pipeline": "causal", "fold": 0, "seed": 0}
    save_checkpoint(path, model, ["a", "b", "c"], mean, sd, best_epoch, about)
    loaded, checkpoint = load_checkpoint(path)
    assert checkpoint["rr_columns"] == ["a", "b", "c"]
    assert checkpoint["provenance"] == about
    assert checkpoint["best_epoch"] == best_epoch
    np.testing.assert_array_equal(
        predict_logits(model, data, MARGIN), predict_logits(loaded, data, MARGIN)
    )


def test_cnn_goes_through_the_same_cross_validation(tmp_path):
    features = toy_features()
    features["rr_a"] = np.random.default_rng(1).normal(size=len(features))
    data = scored_beats(features)
    windows = toy_windows(data)
    fit_predict = cnn_fit_predict(data, windows, ["rr_a"], CPU_CONFIG, tmp_path)
    oof = cross_validate(features, CPU_CONFIG, 0, fit_predict)
    check_oof_complete(oof, features, n_seeds=1)
    np.testing.assert_allclose(oof[[c for c in oof if c.startswith("prob_")]].sum(axis=1), 1.0)
    assert {"best_epoch", "stop_macro_f1"} <= set(oof.columns)
    assert all(model_file(tmp_path, k, 0, ".pt").exists() for k in range(5))
    assert isinstance(oof, pd.DataFrame)


def test_cnn_fit_predict_needs_one_window_per_scored_beat():
    features = toy_features()
    features["rr_a"] = 0.0
    data = scored_beats(features)
    with pytest.raises(ValueError):
        cnn_fit_predict(data, toy_windows(data)[:-1], ["rr_a"], CPU_CONFIG)
