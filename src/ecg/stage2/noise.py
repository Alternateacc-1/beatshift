"""Noise study (docs/NOISE_STUDY.md): v1 out-of-fold scores on DS1 with NSTDB noise added.

The SNR follows PhysioNet's nst: signal power is (mean QRS peak-to-peak)^2 / 8 over the first
300 normal beats, noise power the squared mean RMS of the first 300 one-second noise chunks,
both after dropping the largest and smallest 5 %. Noise covers the whole record, from a
seeded start offset per record. Everything after the signal is the unchanged v1 pipeline.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ecg.config import Config
from ecg.cv import pooled_scores, scored_beats, scored_windows
from ecg.data.records import Record, read_record
from ecg.features import record_features
from ecg.final_eval import cnn_member_logits, gbm_member_logits
from ecg.models.gbm import CLASS_NAMES
from ecg.ood import beat_signals, out_of_range
from ecg.preprocess import central_crop

NOISE_TYPES = ("bw", "em", "ma")
LEVELS_DB = (24, 18, 12, 6, 0)
NOISE_CHANNEL = "noise1"
OFFSET_SEED = 0
N_BEATS = 300  # nst: first 300 normal QRS complexes
N_CHUNKS = 300  # nst: first 300 one-second noise chunks
TRIM = 0.05
QRS_HALF_MS = 50


def trimmed_mean(values: np.ndarray, share: float = TRIM) -> float:
    """Mean after dropping the largest and smallest `share` of the values."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    cut = int(len(values) * share)
    return float(values[cut : len(values) - cut].mean())


def signal_power(signal: np.ndarray, samples: np.ndarray, is_normal: np.ndarray, fs: int) -> float:
    """nst signal power: (trimmed mean QRS peak-to-peak of the first 300 N beats)^2 / 8."""
    half = round(QRS_HALF_MS * fs / 1000)
    peaks = samples[is_normal]
    peaks = peaks[(peaks >= half) & (peaks + half < len(signal))][:N_BEATS]
    if len(peaks) == 0:
        raise ValueError("no normal beats to measure the signal amplitude")
    p2p = [np.ptp(signal[p - half : p + half + 1]) for p in peaks]
    return trimmed_mean(p2p) ** 2 / 8


def noise_power(noise: np.ndarray, fs: int) -> float:
    """nst noise power: squared trimmed mean RMS of the first 300 one-second chunks."""
    chunks = noise[: N_CHUNKS * fs].reshape(N_CHUNKS, fs)
    rms = np.sqrt(((chunks - chunks.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
    return trimmed_mean(rms) ** 2


def noise_gain(s_power: float, n_power: float, snr_db: float) -> float:
    """Gain a on the noise so that 10 log10(S / (a^2 N)) equals snr_db."""
    return float(np.sqrt(s_power / (n_power * 10 ** (snr_db / 10))))


def noise_segment(noise: np.ndarray, start: int, length: int) -> np.ndarray:
    """`length` noise samples from `start`, wrapping around the end of the noise record."""
    return noise[(start + np.arange(length)) % len(noise)]


def record_offsets(records: list[str], noise_length: int) -> dict[str, int]:
    """One start offset per record, drawn once with OFFSET_SEED, in the given record order."""
    rng = np.random.default_rng(OFFSET_SEED)
    starts = rng.integers(0, noise_length, size=len(records))
    return {r: int(s) for r, s in zip(records, starts, strict=True)}


def read_noise(raw_dir: Path, kind: str, fs: int) -> np.ndarray:
    """The noise1 channel of one NSTDB noise record, in mV, picked by name."""
    rec = wfdb.rdrecord(str(raw_dir / "nstdb" / kind), channel_names=[NOISE_CHANNEL])
    if rec.sig_name != [NOISE_CHANNEL] or int(round(rec.fs)) != fs:
        raise ValueError(f"nstdb/{kind}: expected {NOISE_CHANNEL} at {fs} Hz")
    return rec.p_signal[:, 0]


def noisy_record(rec: Record, noise: np.ndarray, start: int, gain: float) -> Record:
    """The record with gain x noise added over its whole length."""
    added = gain * noise_segment(noise, start, len(rec.signal))
    return replace(rec, signal=rec.signal + added)


MODELS = [("gbm", "offline"), ("gbm", "causal"), ("cnn", "offline"), ("cnn", "causal")]
SITE_RECORDS = ("101", "119", "209")  # the site's live strips


def build_features(records: dict[str, Record], beats: pd.DataFrame, config: Config):
    """v1 features and windows of every record (as given, clean or noisy), concatenated."""
    frames, windows = [], {"offline": [], "causal": []}
    for record_id, rec in records.items():
        record_beats = beats[beats["record"] == record_id].reset_index(drop=True)
        table, record_windows = record_features(record_beats, rec, config)
        frames.append(table)
        for pipeline in windows:
            windows[pipeline].append(record_windows[pipeline])
    return pd.concat(frames, ignore_index=True), {k: np.concatenate(v) for k, v in windows.items()}


def member_path(models_dir: Path, model: str, pipeline: str, fold: int, seed: int) -> Path:
    suffix = ".txt" if model == "gbm" else ".pt"
    return models_dir / "cv" / f"{model}_{pipeline}" / f"fold{fold}_seed{seed}{suffix}"


def out_of_fold(features, windows, model, pipeline, config, models_dir) -> pd.DataFrame:
    """Out-of-fold logits and predictions of one v1 pipeline: each beat by its fold's members."""
    data = scored_beats(features)
    wins = scored_windows(features, windows[pipeline])
    parts = []
    for fold in range(config.cv.n_folds):
        rows = (data["fold"] == fold).to_numpy()
        for seed in config.cv.seeds:
            path = member_path(models_dir, model, pipeline, fold, seed)
            if model == "gbm":
                logits = gbm_member_logits(path, pipeline, data[rows], config)
            else:
                logits = cnn_member_logits(path, pipeline, data[rows], wins[rows], config)
            out = data.loc[rows, ["record", "sample", "fold", "aami_class"]].copy()
            out[[f"logit_{c}" for c in CLASS_NAMES]] = logits
            out["pred"] = CLASS_NAMES[np.argmax(logits, axis=1)]
            out["seed"] = seed
            parts.append(out)
    return pd.concat(parts, ignore_index=True)


def out_of_range_share(features, windows, config, bands: pd.DataFrame) -> float:
    """Share of scored beats outside the v1 OOD bands (causal windows)."""
    sig = config.signal
    keep = (features["aami_class"] != "Q").to_numpy()
    central = central_crop(windows["causal"][keep], sig.shift_margin)
    half_width = round(config.morphology.qrs_half_width_ms * sig.fs / 1000)
    signals = beat_signals(features[keep], central, sig.window_before, half_width)
    return float(out_of_range(signals, bands).mean())


def condition_rows(features, windows, config, models_dir, bands, kind, level) -> list[dict]:
    """One score row per v1 pipeline for one noise type and level."""
    rows = []
    for model, pipeline in MODELS:
        oof = out_of_fold(features, windows, model, pipeline, config, models_dir)
        pooled = pooled_scores(oof)
        row = {"model": model, "pipeline": pipeline, "noise": kind, "snr_db": level}
        for measure in ("macro_f1_nsv", "macro_f1", "S_f1", "V_f1"):
            row[f"{measure}_mean"] = pooled.loc["mean", measure]
            row[f"{measure}_sd"] = pooled.loc["sd", measure]
        if (model, pipeline) == ("cnn", "causal"):
            row["share_out_of_range"] = out_of_range_share(features, windows, config, bands)
        rows.append(row)
    return rows


def site_windows(features, windows) -> dict[str, np.ndarray]:
    """Causal windows and RR inputs of the site's strip records, for the noise dial."""
    keep = features["record"].isin(SITE_RECORDS).to_numpy()
    part = features.loc[keep]
    return {
        "record": part["record"].to_numpy().astype(str),
        "sample": part["sample"].to_numpy(),
        "windows": windows["causal"][keep],
        "rr": part[["causal_rr_prev", "causal_rr_prev_local", "causal_rr_prev_rec"]].to_numpy(),
    }


def read_clean_records(record_ids, raw_dir: Path, config: Config) -> dict[str, Record]:
    return {r: read_record("mitdb", r, raw_dir, config.signal.fs) for r in record_ids}


def noisy_records(clean: dict[str, Record], beats: pd.DataFrame, noise, offsets, level):
    """Every record with this noise added at this SNR (nst definition, per record)."""
    fs = next(iter(clean.values())).fs
    n_power = noise_power(noise, fs)
    out = {}
    for record_id, rec in clean.items():
        record_beats = beats[beats["record"] == record_id]
        is_normal = record_beats["aami_class"].to_numpy() == "N"
        s_power = signal_power(rec.signal, record_beats["sample"].to_numpy(), is_normal, fs)
        gain = noise_gain(s_power, n_power, level)
        out[record_id] = noisy_record(rec, noise, offsets[record_id], gain)
    return out
