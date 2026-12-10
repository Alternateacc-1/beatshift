import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

import ecg.models.gbm as gbm
from ecg.config import load_config
from ecg.metrics import confusion_matrix, macro_f1
from ecg.models.gbm import (
    class_weights,
    encode,
    fold_macro_f1,
    gbm_params,
    predict_logits,
    predict_proba,
    train_gbm,
)

CONFIG = load_config()
FAST = CONFIG.gbm.model_copy(
    update={"max_rounds": 40, "stopping_rounds": 10, "min_child_samples": 5}
)


def toy_data(n=400, seed=0):
    """Two informative features, labels N/S/V/F with N the majority."""
    rng = np.random.default_rng(seed)
    y = rng.choice(4, size=n, p=[0.7, 0.1, 0.15, 0.05])
    X = pd.DataFrame(
        {"a": y + rng.normal(scale=0.6, size=n), "b": (y == 2) + rng.normal(scale=0.6, size=n)}
    )
    return X, y


def test_encode_rejects_q():
    assert encode(["N", "S", "V", "F"]).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="Q"):
        encode(["N", "Q"])


def test_class_weights_are_inverse_sqrt_frequency_with_mean_one():
    y = np.array([0] * 100 + [1] * 25 + [2] * 4)  # no F in this training set
    w = class_weights(y)
    assert w.mean() == pytest.approx(1.0)
    # 1/sqrt(100) : 1/sqrt(25) : 1/sqrt(4) = 1 : 2 : 5
    assert w[100] / w[0] == pytest.approx(2.0)
    assert w[-1] / w[0] == pytest.approx(5.0)


def test_fold_macro_f1_matches_metrics_module():
    y_true = np.array([0, 0, 1, 2, 2, 2])
    preds = np.eye(4)[[0, 1, 1, 2, 0, 2]]
    data = gbm.lgb.Dataset(np.zeros((6, 1)), label=y_true)
    name, value, higher_better = fold_macro_f1(preds, data)
    names = np.array(["N", "S", "V", "F"])
    expected = macro_f1(confusion_matrix(names[y_true], names[[0, 1, 1, 2, 0, 2]]))
    assert (name, higher_better) == ("fold_macro_f1", True)
    assert value == pytest.approx(expected)


def test_params_turn_off_the_built_in_metric():
    params = gbm_params(CONFIG.gbm, seed=1)
    assert params["metric"] == "None"
    assert params["seed"] == 1
    assert params["deterministic"] is True
    assert params["num_threads"] == CONFIG.gbm.num_threads


def test_only_the_training_set_is_weighted(monkeypatch):
    seen = []
    real_dataset = gbm.lgb.Dataset

    def recording_dataset(*args, **kwargs):
        seen.append(kwargs.get("weight"))
        return real_dataset(*args, **kwargs)

    monkeypatch.setattr(gbm.lgb, "Dataset", recording_dataset)
    X, y = toy_data()
    train_gbm(X[:300], y[:300], X[300:], y[300:], FAST, seed=0)
    assert seen[0] is not None and len(seen[0]) == 300  # training set
    assert seen[1] is None  # early-stopping set


def test_same_seed_same_model_different_seed_different_model():
    X, y = toy_data()
    p0 = predict_proba(train_gbm(X[:300], y[:300], X[300:], y[300:], FAST, seed=0), X)
    p0_again = predict_proba(train_gbm(X[:300], y[:300], X[300:], y[300:], FAST, seed=0), X)
    p1 = predict_proba(train_gbm(X[:300], y[:300], X[300:], y[300:], FAST, seed=1), X)
    np.testing.assert_array_equal(p0, p0_again)
    assert not np.array_equal(p0, p1)
    assert p0.shape == (400, 4)
    np.testing.assert_allclose(p0.sum(axis=1), 1.0)


def test_logits_softmax_to_the_probabilities_and_survive_saving(tmp_path):
    X, y = toy_data()
    booster = train_gbm(X[:300], y[:300], X[300:], y[300:], FAST, seed=0)
    logits = predict_logits(booster, X)
    assert logits.shape == (400, 4)
    np.testing.assert_allclose(softmax(logits, axis=1), predict_proba(booster, X), rtol=1e-12)

    path = tmp_path / "model.txt"
    booster.save_model(path, num_iteration=booster.best_iteration)
    loaded = gbm.lgb.Booster(model_file=path)
    np.testing.assert_array_equal(loaded.predict(X, raw_score=True), logits)
