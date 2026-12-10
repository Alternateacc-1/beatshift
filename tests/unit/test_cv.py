import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from toy import COLUMNS, CONFIG, toy_features

import ecg.cv as cv
from ecg.cv import (
    check_oof_complete,
    cross_validate,
    fold_roles,
    gbm_fit_predict,
    per_fold_scores,
    pooled_scores,
)


def gbm_cv(features, seed, model_dir=None):
    fit_predict = gbm_fit_predict(cv.scored_beats(features), COLUMNS, CONFIG, model_dir)
    return cross_validate(features, CONFIG, seed, fit_predict)


def test_fold_roles_rotate_and_never_overlap():
    for k in range(5):
        stop, train = fold_roles(k, 5)
        assert stop == (k + 1) % 5
        assert sorted([k, stop, *train]) == [0, 1, 2, 3, 4]
    assert fold_roles(4, 5) == (0, [1, 2, 3])


def test_oof_covers_every_non_q_beat_once_per_seed():
    features = toy_features()
    oof = pd.concat([gbm_cv(features, seed) for seed in (0, 1)])
    assert "Q" not in set(oof["aami_class"])
    check_oof_complete(oof, features, n_seeds=2)
    np.testing.assert_allclose(oof[cv.PROB_COLUMNS].sum(axis=1), 1.0)


def test_each_model_sees_only_its_own_folds(monkeypatch):
    features = toy_features()
    calls = []
    real_train = cv.train_gbm

    def recording_train(X_train, y_train, X_stop, y_stop, cfg, seed):
        calls.append((X_train.copy(), y_train.copy(), X_stop.copy(), y_stop.copy()))
        return real_train(X_train, y_train, X_stop, y_stop, cfg, seed)

    monkeypatch.setattr(cv, "train_gbm", recording_train)
    gbm_cv(features, seed=0)

    data = cv.scored_beats(features)
    for k, (X_train, y_train, X_stop, y_stop) in enumerate(calls):
        stop, train = fold_roles(k, 5)
        expected_train = data[data["fold"].isin(train)]
        expected_stop = data[data["fold"] == stop]
        # Class weights are computed from y_train inside train_gbm, so matching y_train
        # to the three training folds means the weights come from them alone.
        assert list(X_train.columns) == COLUMNS
        np.testing.assert_array_equal(X_train.to_numpy(), expected_train[COLUMNS].to_numpy())
        np.testing.assert_array_equal(y_train, cv.encode(expected_train["aami_class"]))
        np.testing.assert_array_equal(X_stop.to_numpy(), expected_stop[COLUMNS].to_numpy())
        assert len(y_stop) == len(expected_stop)


def test_unassigned_fold_raises():
    features = toy_features()
    features.loc[0, "fold"] = -1
    with pytest.raises(ValueError):
        gbm_cv(features, seed=0)


def test_pooled_and_per_fold_tables():
    features = toy_features()
    oof = pd.concat([gbm_cv(features, seed) for seed in (0, 1)])
    pooled = pooled_scores(oof)
    assert pooled.index.tolist() == ["0", "1", "mean", "sd"]
    assert pooled.loc["mean", "macro_f1"] == pytest.approx(
        pooled.loc[["0", "1"], "macro_f1"].mean()
    )
    folds = per_fold_scores(oof)
    assert len(folds) == 2 * 5 + 2
    assert not any(c.startswith("F_") for c in folds.columns)  # F only from pooled OOF


def test_check_oof_complete_catches_a_duplicate():
    features = toy_features()
    oof = gbm_cv(features, seed=0)
    with pytest.raises(ValueError):
        check_oof_complete(pd.concat([oof, oof.iloc[:1]]), features, n_seeds=1)


def test_fold_models_are_saved_and_reproduce_the_oof_logits(tmp_path):
    features = toy_features()
    oof = gbm_cv(features, seed=0, model_dir=tmp_path)
    data = cv.scored_beats(features)
    for k in range(5):
        booster = lgb.Booster(model_file=cv.model_file(tmp_path, k, 0, ".txt"))
        scored = data[data["fold"] == k]
        logits = booster.predict(scored[COLUMNS], raw_score=True)
        np.testing.assert_array_equal(logits, oof.loc[oof["fold"] == k, cv.LOGIT_COLUMNS])


def test_scored_windows_follow_scored_beats_with_q_rows_removed():
    features = toy_features()  # has Q beats in every record
    windows = np.arange(len(features), dtype=float)[:, None] * np.ones((1, 3))
    picked = cv.scored_windows(features, windows)
    original_rows = np.flatnonzero(features["aami_class"] != "Q")
    np.testing.assert_array_equal(picked[:, 0], original_rows)
    assert len(picked) == len(cv.scored_beats(features))
    with pytest.raises(ValueError):
        cv.scored_windows(features, windows[:-1])


def test_gbm_fold_models_carry_their_provenance(tmp_path):
    features = toy_features()
    about = {"pipeline": "offline", "feature_settings_hash": "abc"}
    fit_predict = gbm_fit_predict(cv.scored_beats(features), COLUMNS, CONFIG, tmp_path, about)
    cross_validate(features, CONFIG, 0, fit_predict)
    saved = json.loads(cv.model_file(tmp_path, 3, 0, ".json").read_text(encoding="utf-8"))
    assert saved == {**about, "fold": 3, "seed": 0, "columns": COLUMNS}
