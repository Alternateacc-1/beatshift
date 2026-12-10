import numpy as np
import pytest
from toy import COLUMNS, CONFIG, toy_features

import ecg.leaky as leaky
from ecg.leaky import leaky_split, run_leaky


def test_split_is_disjoint_complete_and_stratified():
    y = np.array([0] * 700 + [1] * 100 + [2] * 150 + [3] * 50)
    train, stop, test = leaky_split(y, seed=0, test_fraction=0.2, stop_fraction=0.1)
    all_rows = np.concatenate([train, stop, test])
    assert len(all_rows) == len(set(all_rows)) == len(y)
    assert len(test) == 200
    assert len(stop) == 80
    for part in (train, stop, test):
        shares = np.bincount(y[part], minlength=4) / len(part)
        np.testing.assert_allclose(shares, [0.7, 0.1, 0.15, 0.05], atol=0.015)


def test_split_depends_on_the_seed():
    y = np.array([0] * 70 + [1] * 30)
    a = leaky_split(y, 0, 0.2, 0.1)[2]
    assert np.array_equal(a, leaky_split(y, 0, 0.2, 0.1)[2])
    assert not np.array_equal(np.sort(a), np.sort(leaky_split(y, 1, 0.2, 0.1)[2]))


def test_records_appear_on_both_sides_which_is_the_leak():
    features = toy_features()
    data = leaky.scored_beats(features)
    train, _, test = leaky_split(leaky.encode(data["aami_class"]), 0, 0.2, 0.1)
    shared = set(data["record"].iloc[train]) & set(data["record"].iloc[test])
    assert shared == set(data["record"])


def test_run_leaky_excludes_q_and_reports_each_seed(monkeypatch):
    seen = []
    real_train = leaky.train_gbm

    def recording_train(X_train, y_train, X_stop, y_stop, cfg, seed):
        seen.append(np.concatenate([y_train, y_stop]))
        return real_train(X_train, y_train, X_stop, y_stop, cfg, seed)

    monkeypatch.setattr(leaky, "train_gbm", recording_train)
    features = toy_features()
    table = run_leaky(features, COLUMNS, CONFIG)
    n_non_q = (features["aami_class"] != "Q").sum()
    assert table.index.tolist() == ["0", "1", "mean", "sd"]
    assert table.loc["0", "n_beats"] == pytest.approx(round(0.2 * n_non_q), abs=1)
    for labels in seen:
        assert len(labels) == n_non_q - table.loc["0", "n_beats"]
