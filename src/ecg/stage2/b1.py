"""B1: why the CNN peaks early, and the one training change the evidence supports.

train_cnn_v2 is the frozen training loop of ecg.train.train_cnn, step for step (same seeding,
model, class-weighted loss, AdamW, cosine schedule, augmentation and order of random draws),
with two additions: it can stop on another stop-fold measure, and it can record every epoch.
Evaluating the stop fold draws no random numbers, so recording does not change training.

The curve run trains each fold for all 40 epochs (DS1, seed 0, both pipelines) and records,
per epoch, the training loss, the learning rate and the stop fold's weighted cross-entropy,
per-class F1, and 4-class and N, S, V macro-F1. The scored fold is never moved to the GPU.
choose_b1 then applies the rule written in the pre-registration's Deviations (2026-12-21,
point 4), made exact by the thresholds below, which were committed before the run.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch import nn

from ecg.config import CNNConfig, Config, SignalConfig
from ecg.cv import FitPredict, fold_roles, model_file
from ecg.data.labels import SCORED_CLASSES
from ecg.metrics import confusion_matrix, macro_f1, per_class_metrics
from ecg.models.cnn import BeatCNN
from ecg.models.gbm import CLASS_NAMES, encode, per_class_weights
from ecg.train import (
    BeatData,
    augment,
    check_environment,
    crop,
    fit_rr_scaler,
    predict_logits,
    save_checkpoint,
    seed_everything,
    to_device,
)

STOP_MEASURES = ("macro_f1", "macro_f1_nsv", "weighted_ce")

# The rule, made exact. Each curve is one (pipeline, scored fold) of the curve run; e1 is the
# epoch the v1 rule keeps (best stop-fold macro-F1, patience 6).
RISE = 0.01  # (a) N,S,V macro-F1 later beats its value at e1 by at least this
CE_DROP = 0.02  # (b) stop-fold cross-entropy later falls at least this fraction below e1's
NOISE = 0.02  # (b) mean absolute epoch-to-epoch change of 4-class macro-F1 at least this
EARLY = 10  # (c) every stop measure peaks at this epoch or before
LOSS_DROP = 0.10  # (c) training loss at the last epoch at least this fraction below e1's
MAJORITY = 6  # an outcome holds when at least this many of the 10 curves show it
WEIGHT_DECAY_B1 = 1e-2  # outcome (c): the one regularisation change


def stop_measures(model: nn.Module, data: BeatData, margin: int, loss_fn) -> dict:
    """Every stop-fold measure the curve run records, from one pass over the stop beats."""
    logits = predict_logits(model, data, margin)
    y = data.y.cpu().numpy()
    cm = confusion_matrix(CLASS_NAMES[y], CLASS_NAMES[logits.argmax(axis=1)])
    with torch.no_grad():
        logits_t = torch.as_tensor(logits, dtype=torch.float32, device=data.y.device)
        ce = float(loss_fn(logits_t, data.y))
    out = {
        "macro_f1": macro_f1(cm),
        "macro_f1_nsv": macro_f1(cm, classes=["N", "S", "V"]),
        "weighted_ce": ce,
    }
    f1 = per_class_metrics(cm)["f1"]
    for cls in SCORED_CLASSES:
        out[f"{cls}_f1"] = float(f1[cls])
    return out


def train_cnn_v2(
    train: BeatData,
    stop: BeatData,
    cfg: CNNConfig,
    sig: SignalConfig,
    seed: int,
    stop_measure: str = "macro_f1",
    history: list | None = None,
    all_epochs: bool = False,
) -> tuple[BeatCNN, int, float]:
    """ecg.train.train_cnn with a choice of stop measure and an optional per-epoch record.

    With stop_measure "macro_f1" and all_epochs False it trains exactly as v1.
    """
    if stop_measure not in STOP_MEASURES:
        raise ValueError(f"unknown stop measure {stop_measure}")
    seed_everything(seed)
    margin = sig.shift_margin
    model = BeatCNN(n_rr=train.rr.shape[1], dropout=cfg.dropout).to(train.windows.device)
    weights = per_class_weights(train.y.cpu().numpy())
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=train.windows.device)
    )
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg.max_epochs)
    zero = torch.zeros(len(train.windows), dtype=torch.long, device=train.windows.device)

    best_score, best_epoch, best_state = -np.inf, 0, None
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        learning_rate = optimiser.param_groups[0]["lr"]
        order = torch.randperm(len(train.y), device=train.windows.device)
        losses, sizes = [], []
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start : start + cfg.batch_size]
            if cfg.augment:
                windows = augment(train.windows[batch], cfg, sig, margin)
            else:
                windows = crop(train.windows[batch], zero[: len(batch)], margin)
            loss = loss_fn(model(windows[:, None, :], train.rr[batch]), train.y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.detach())
            sizes.append(len(batch))
        schedule.step()

        measures = stop_measures(model, stop, margin, loss_fn)
        # Lower cross-entropy is better; the macro-F1 measures are better when higher.
        sign = -1.0 if stop_measure == "weighted_ce" else 1.0
        score = sign * measures[stop_measure]
        if history is not None:
            train_loss = float(np.average(torch.stack(losses).cpu().numpy(), weights=sizes))
            history.append(
                {
                    "epoch": epoch,
                    "learning_rate": learning_rate,
                    "train_loss": train_loss,
                    **measures,
                }
            )
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience and not all_epochs:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, sign * best_score


def run_curves(config: Config, data: pd.DataFrame, windows: np.ndarray, rr_columns, seed=0):
    """Per-epoch stop-fold curves of every fold of one pipeline, trained for all epochs.

    data and windows are the scored (non-Q) DS1 beats, row-aligned.
    """
    cnn, sig = config.cnn, config.signal
    rr_all = data[rr_columns].to_numpy(dtype=np.float64)
    y_all = encode(data["aami_class"])
    rows = []
    for k in range(config.cv.n_folds):
        stop_fold, train_folds = fold_roles(k, config.cv.n_folds)
        is_train = data["fold"].isin(train_folds).to_numpy()
        is_stop = (data["fold"] == stop_fold).to_numpy()
        scaler = fit_rr_scaler(rr_all[is_train])
        train = to_device(windows[is_train], rr_all[is_train], y_all[is_train], *scaler, cnn.device)
        stop = to_device(windows[is_stop], rr_all[is_stop], y_all[is_stop], *scaler, cnn.device)
        history = []
        train_cnn_v2(train, stop, cnn, sig, seed, history=history, all_epochs=True)
        del train, stop
        torch.cuda.empty_cache()
        for row in history:
            rows.append({"scored_fold": k, "stop_fold": stop_fold, "seed": seed, **row})
        print(f"  scored fold {k}: {len(history)} epochs recorded")
    return pd.DataFrame(rows)


def v1_epoch(macro: np.ndarray, patience: int) -> int:
    """The epoch (1-based) the v1 rule keeps: best macro-F1 so far, stop after `patience`."""
    best, best_epoch = -np.inf, 0
    for epoch, value in enumerate(macro, start=1):
        if value > best:
            best, best_epoch = value, epoch
        elif epoch - best_epoch >= patience:
            break
    return best_epoch


def curve_outcomes(curve: pd.DataFrame, patience: int) -> dict:
    """Which of the rule's three patterns one training curve shows."""
    curve = curve.sort_values("epoch")
    macro = curve["macro_f1"].to_numpy()
    nsv = curve["macro_f1_nsv"].to_numpy()
    ce = curve["weighted_ce"].to_numpy()
    loss = curve["train_loss"].to_numpy()
    e1 = v1_epoch(macro, patience)
    later = slice(e1, None)  # epochs after e1 (arrays are 0-based)
    has_later = e1 < len(macro)
    rises = has_later and nsv[later].max() >= nsv[e1 - 1] + RISE
    ce_better = has_later and ce[later].min() <= ce[e1 - 1] * (1 - CE_DROP)
    noisy = np.abs(np.diff(macro)).mean() >= NOISE
    peaks = [int(np.argmax(macro)) + 1, int(np.argmax(nsv)) + 1, int(np.argmin(ce)) + 1]
    overfits = max(peaks) <= EARLY and loss[-1] <= loss[e1 - 1] * (1 - LOSS_DROP)
    return {
        "v1_epoch": e1,
        "peak_macro_f1": peaks[0],
        "peak_macro_f1_nsv": peaks[1],
        "min_weighted_ce": peaks[2],
        "mean_abs_change_macro_f1": float(np.abs(np.diff(macro)).mean()),
        "a_nsv_keeps_rising": bool(rises),
        "b_ce_improves_and_noisy": bool(ce_better and noisy),
        "c_early_peaks_loss_falls": bool(overfits),
    }


def choose_b1(history: pd.DataFrame, patience: int) -> tuple[pd.DataFrame, str]:
    """Apply the rule to every curve; return the per-curve table and the chosen change.

    The answer is "stop_on_macro_f1_nsv" (a), "stop_on_weighted_ce" (b), "weight_decay" (c),
    or "none" when no pattern reaches a majority, in which case no B1 model is built.
    """
    rows = []
    for (pipeline, fold), curve in history.groupby(["pipeline", "scored_fold"]):
        rows.append({"pipeline": pipeline, "scored_fold": fold, **curve_outcomes(curve, patience)})
    table = pd.DataFrame(rows)
    for column, answer in (
        ("a_nsv_keeps_rising", "stop_on_macro_f1_nsv"),
        ("b_ce_improves_and_noisy", "stop_on_weighted_ce"),
        ("c_early_peaks_loss_falls", "weight_decay"),
    ):
        if table[column].sum() >= MAJORITY:
            return table, answer
    return table, "none"


def b1_settings(choice: str, cfg: CNNConfig) -> tuple[CNNConfig, str]:
    """The training config and stop measure of the B1 model for a choice of choose_b1."""
    if choice == "stop_on_macro_f1_nsv":
        return cfg, "macro_f1_nsv"
    if choice == "stop_on_weighted_ce":
        return cfg, "weighted_ce"
    if choice == "weight_decay":
        return cfg.model_copy(update={"weight_decay": WEIGHT_DECAY_B1}), "macro_f1"
    raise ValueError("no B1 change was chosen")


def b1_fit_predict(
    data: pd.DataFrame,
    windows: np.ndarray,
    rr_columns: list[str],
    config: Config,
    stop_measure: str,
    model_dir: Path | None = None,
    provenance: dict | None = None,
) -> FitPredict:
    """ecg.train.cnn_fit_predict, training with train_cnn_v2 and the given stop measure."""
    cnn, sig = config.cnn, config.signal
    check_environment(cnn.device)
    if len(windows) != len(data):
        raise ValueError("need one window per scored beat")
    rr_all = data[rr_columns].to_numpy(dtype=np.float64)
    y_all = encode(data["aami_class"])

    def fit_predict(is_train, is_stop, is_scored, fold, seed):
        rr_mean, rr_sd = fit_rr_scaler(rr_all[is_train])

        def part(mask):
            return to_device(windows[mask], rr_all[mask], y_all[mask], rr_mean, rr_sd, cnn.device)

        model, best_epoch, best_score = train_cnn_v2(
            part(is_train), part(is_stop), cnn, sig, seed, stop_measure=stop_measure
        )
        logits = predict_logits(model, part(is_scored), sig.shift_margin)
        if model_dir is not None:
            path = model_file(model_dir, fold, seed, ".pt")
            about = {**(provenance or {}), "fold": fold, "seed": seed}
            save_checkpoint(path, model, rr_columns, rr_mean, rr_sd, best_epoch, about)
        extra = {"best_epoch": best_epoch, "stop_score": best_score}
        return logits, softmax(logits, axis=1), extra

    return fit_predict
