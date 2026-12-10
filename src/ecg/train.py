"""Training loop for the beat CNN, one fold at a time.

The whole fold sits on the GPU as tensors, so there is no DataLoader. Training is seeded
and deterministic: the same fold and seed give identical weights. Early stopping watches
macro-F1 on the early-stopping fold (classes present there), never the loss and never the
scored fold, and the weights from the best epoch are kept.
"""

import copy
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch import nn

from ecg.config import CNNConfig, Config, SignalConfig
from ecg.cv import FitPredict, model_file
from ecg.metrics import confusion_matrix, macro_f1
from ecg.models.cnn import BeatCNN
from ecg.models.gbm import CLASS_NAMES, encode, per_class_weights

EVAL_BATCH = 4096


def check_environment(device: str) -> None:
    """Stop before training if CUDA is asked for but unusable, or not set up for determinism."""
    if device != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("config asks for CUDA but torch.cuda.is_available() is False")
    if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG is not set, so CUDA training is not deterministic; "
            "run . .\\scripts\\env.ps1 first"
        )


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch, and make torch use deterministic algorithms only."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


@dataclass
class BeatData:
    """One set of beats on the training device: widened windows, scaled RR, labels."""

    windows: torch.Tensor  # (n, 252 + 2 * margin)
    rr: torch.Tensor  # (n, n_rr)
    y: torch.Tensor  # (n,) class codes 0-3


def fit_rr_scaler(rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of each RR feature over the training beats (SD 1 if constant)."""
    mean = rr.mean(axis=0)
    sd = rr.std(axis=0)
    return mean, np.where(sd > 0, sd, 1.0)


def to_device(windows, rr, y, rr_mean, rr_sd, device: str) -> BeatData:
    """Move one set of beats to the device, standardising RR with the training scaler."""
    return BeatData(
        windows=torch.as_tensor(windows, dtype=torch.float32, device=device),
        rr=torch.as_tensor((rr - rr_mean) / rr_sd, dtype=torch.float32, device=device),
        y=torch.as_tensor(np.array(y), dtype=torch.long, device=device),
    )


def crop(windows: torch.Tensor, shifts: torch.Tensor, margin: int) -> torch.Tensor:
    """Cut the 252-sample window out of each widened window, moved by `shifts` samples."""
    length = windows.shape[1] - 2 * margin
    index = (margin + shifts)[:, None] + torch.arange(length, device=windows.device)
    return torch.gather(windows, 1, index)


def augment(windows: torch.Tensor, cfg: CNNConfig, sig: SignalConfig, margin: int) -> torch.Tensor:
    """Random shift, amplitude scaling, baseline sinusoid and Gaussian noise (training only)."""
    n, device = len(windows), windows.device

    def uniform(low, high, shape=(n, 1)):
        return torch.empty(shape, device=device).uniform_(low, high)

    shifts = torch.randint(-margin, margin + 1, (n,), device=device)
    x = crop(windows, shifts, margin) * uniform(*cfg.amplitude_range)

    t = torch.arange(x.shape[1], device=device) / sig.fs
    peak_to_peak = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
    amplitude = uniform(0.0, cfg.wander_max_fraction) * peak_to_peak
    phase = uniform(0.0, 2 * np.pi)
    x = x + amplitude * torch.sin(2 * np.pi * uniform(*cfg.wander_hz_range) * t + phase)

    power = (x * x).mean(dim=1, keepdim=True)
    noise_sd = torch.sqrt(power / 10 ** (uniform(*cfg.snr_db_range) / 10))
    return x + noise_sd * torch.randn_like(x)


def predict_logits(model: nn.Module, data: BeatData, margin: int) -> np.ndarray:
    """Logits for every beat, from the central window (shift 0)."""
    model.eval()
    zero = torch.zeros(len(data.windows), dtype=torch.long, device=data.windows.device)
    windows = crop(data.windows, zero, margin)
    parts = []
    with torch.no_grad():
        for start in range(0, len(windows), EVAL_BATCH):
            batch = slice(start, start + EVAL_BATCH)
            parts.append(model(windows[batch, None, :], data.rr[batch]).cpu())
    return torch.cat(parts).numpy().astype(np.float64)


def stop_fold_macro_f1(model: nn.Module, data: BeatData, margin: int) -> float:
    """Macro-F1 on the early-stopping beats, over the classes present there."""
    pred = predict_logits(model, data, margin).argmax(axis=1)
    y = data.y.cpu().numpy()
    return macro_f1(confusion_matrix(CLASS_NAMES[y], CLASS_NAMES[pred]))


def train_cnn(
    train: BeatData,
    stop: BeatData,
    cfg: CNNConfig,
    sig: SignalConfig,
    seed: int,
) -> tuple[BeatCNN, int, float]:
    """Train on `train`, early-stop on `stop`; return the best model, its epoch and score."""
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

    best_score, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = torch.randperm(len(train.y), device=train.windows.device)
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
        schedule.step()

        score = stop_fold_macro_f1(model, stop, margin)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, best_score


def save_checkpoint(
    path: Path,
    model: BeatCNN,
    rr_columns: list[str],
    rr_mean,
    rr_sd,
    best_epoch: int,
    provenance: dict | None = None,
) -> None:
    """Save the weights with everything needed to use them again (RR scaler, inputs).

    provenance says what the model was trained on (pipeline, feature settings, fold, seed),
    so a later evaluation can refuse a model built from different settings.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "rr_columns": list(rr_columns),
            "rr_mean": rr_mean.tolist(),
            "rr_sd": rr_sd.tolist(),
            "dropout": model.head[0].p,
            "best_epoch": best_epoch,
            "provenance": provenance or {},
        },
        path,
    )


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[BeatCNN, dict]:
    """Load a saved model (in eval mode) and its checkpoint dictionary."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = BeatCNN(n_rr=len(checkpoint["rr_columns"]), dropout=checkpoint["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def cnn_fit_predict(
    data: pd.DataFrame,
    windows: np.ndarray,
    rr_columns: list[str],
    config: Config,
    model_dir: Path | None = None,
    provenance: dict | None = None,
) -> FitPredict:
    """Fit/predict function for the CNN, for ecg.cv.cross_validate.

    `windows` are the widened windows of the scored beats, row-aligned with `data`.
    The RR scaler is fitted on the training beats of each fold only.
    """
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

        model, best_epoch, best_score = train_cnn(part(is_train), part(is_stop), cnn, sig, seed)
        logits = predict_logits(model, part(is_scored), sig.shift_margin)
        if model_dir is not None:
            path = model_file(model_dir, fold, seed, ".pt")
            about = {**(provenance or {}), "fold": fold, "seed": seed}
            save_checkpoint(path, model, rr_columns, rr_mean, rr_sd, best_epoch, about)
        extra = {"best_epoch": best_epoch, "stop_macro_f1": best_score}
        return logits, softmax(logits, axis=1), extra

    return fit_predict
