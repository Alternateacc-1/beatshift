import numpy as np
import pandas as pd
import torch
from test_train import CPU_CNN, SIG, make_data, toy_beats

from ecg.stage2.b1 import (
    WEIGHT_DECAY_B1,
    b1_settings,
    choose_b1,
    curve_outcomes,
    train_cnn_v2,
    v1_epoch,
)
from ecg.train import train_cnn


def toy_split(n=300):
    windows, rr, y = toy_beats(n=n)
    rows = np.arange(n)
    return make_data(windows, rr, y, rows[:200]), make_data(windows, rr, y, rows[200:])


def same_weights(a, b) -> bool:
    pairs = zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    return all(torch.equal(p, q) for p, q in pairs)


def test_with_v1_settings_it_trains_exactly_like_the_frozen_loop():
    train_data, stop_data = toy_split()
    frozen, frozen_epoch, frozen_score = train_cnn(train_data, stop_data, CPU_CNN, SIG, seed=0)
    copy, epoch, score = train_cnn_v2(train_data, stop_data, CPU_CNN, SIG, seed=0)
    assert same_weights(frozen, copy)
    assert (epoch, score) == (frozen_epoch, frozen_score)


def test_recording_every_epoch_does_not_change_training():
    train_data, stop_data = toy_split()
    cnn = CPU_CNN.model_copy(update={"patience": 1})
    plain, plain_epoch, _ = train_cnn_v2(train_data, stop_data, cnn, SIG, seed=0)
    history = []
    recorded, epoch, _ = train_cnn_v2(
        train_data, stop_data, cnn, SIG, seed=0, history=history, all_epochs=True
    )
    assert len(history) == cnn.max_epochs  # no early stop when every epoch is recorded
    assert epoch == plain_epoch
    assert same_weights(plain, recorded)
    expected = {"epoch", "learning_rate", "train_loss", "macro_f1", "macro_f1_nsv", "weighted_ce"}
    assert expected <= set(history[0]) and {"N_f1", "S_f1", "V_f1", "F_f1"} <= set(history[0])


def test_stopping_on_cross_entropy_keeps_its_lowest_epoch():
    train_data, stop_data = toy_split()
    history = []
    _, epoch, score = train_cnn_v2(
        train_data,
        stop_data,
        CPU_CNN,
        SIG,
        seed=0,
        stop_measure="weighted_ce",
        history=history,
        all_epochs=True,
    )
    lowest = min(history, key=lambda row: row["weighted_ce"])
    assert (epoch, score) == (lowest["epoch"], lowest["weighted_ce"])


def test_v1_epoch_follows_best_so_far_with_patience():
    assert v1_epoch(np.array([0.1, 0.5, 0.4, 0.3, 0.9]), patience=2) == 2
    assert v1_epoch(np.array([0.1, 0.5, 0.4, 0.6]), patience=3) == 4


def curve(macro, nsv, ce, loss):
    epochs = np.arange(1, len(macro) + 1)
    return pd.DataFrame(
        {
            "epoch": epochs,
            "macro_f1": macro,
            "macro_f1_nsv": nsv,
            "weighted_ce": ce,
            "train_loss": loss,
        }
    )


def test_each_pattern_is_recognised():
    n = 20
    flat = np.full(n, 0.5)
    falling_loss = np.linspace(1.0, 0.2, n)
    early = np.r_[0.6, np.full(n - 1, 0.4)]  # peaks at epoch 1, v1 keeps epoch 1

    rising_nsv = curve(early, np.linspace(0.5, 0.7, n), flat, falling_loss)
    assert curve_outcomes(rising_nsv, patience=6)["a_nsv_keeps_rising"]

    noisy = np.r_[0.6, np.tile([0.40, 0.45], (n - 1) // 2 + 1)[: n - 1]]
    better_ce = curve(noisy, np.full(n, 0.6), np.linspace(1.0, 0.5, n), falling_loss)
    outcome = curve_outcomes(better_ce, patience=6)
    assert outcome["b_ce_improves_and_noisy"] and not outcome["a_nsv_keeps_rising"]

    overfit = curve(early, early, np.r_[0.5, np.linspace(0.6, 1.0, n - 1)], falling_loss)
    outcome = curve_outcomes(overfit, patience=6)
    assert outcome["c_early_peaks_loss_falls"]
    assert not outcome["a_nsv_keeps_rising"] and not outcome["b_ce_improves_and_noisy"]


def test_the_choice_needs_a_majority_and_follows_the_rule_order():
    n = 20
    early = np.r_[0.6, np.full(n - 1, 0.4)]
    overfit = curve(early, early, np.r_[0.5, np.linspace(0.6, 1.0, n - 1)], np.linspace(1, 0.2, n))
    calm = curve(np.full(n, 0.5), np.full(n, 0.5), np.full(n, 1.0), np.full(n, 1.0))

    def history(n_overfit):
        parts = [
            (overfit if i < n_overfit else calm).assign(pipeline=p, scored_fold=f)
            for i, (p, f) in enumerate((p, f) for p in ("causal", "offline") for f in range(5))
        ]
        return pd.concat(parts)

    assert choose_b1(history(6), patience=6)[1] == "weight_decay"
    assert choose_b1(history(5), patience=6)[1] == "none"


def test_b1_settings_change_one_thing_each():
    cfg, measure = b1_settings("weight_decay", CPU_CNN)
    assert cfg.weight_decay == WEIGHT_DECAY_B1 and measure == "macro_f1"
    assert b1_settings("stop_on_weighted_ce", CPU_CNN) == (CPU_CNN, "weighted_ce")
    assert b1_settings("stop_on_macro_f1_nsv", CPU_CNN) == (CPU_CNN, "macro_f1_nsv")
