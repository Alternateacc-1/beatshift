"""From an uploaded ECG strip to per-beat labels, with the training code's own functions.

Steps: read the upload and pick one lead, check it, resample to 360 Hz (records.resample),
find R peaks with XQRS (rpeaks.detect_peaks), build features and windows
(eval_features.beat_features, the function the final evaluation used for detected peaks),
run the ONNX ensemble, then add the marginal conformal set, the low-confidence flag and the
out-of-range share. This module runs without torch, lightgbm, mlflow or pyarrow, which the
Docker image does not have (pandas still loads pyarrow when it happens to be installed).
"""

import io
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import wfdb

from ecg.config import MODELS_DIR, Config, load_config
from ecg.data.download import sha256_of
from ecg.data.records import resample
from ecg.eval_features import beat_features
from ecg.features import feature_settings_hash
from ecg.ood import beat_signals, out_of_range
from ecg.preprocess import central_crop
from ecg.rpeaks import detect_peaks

MODEL_DIR = MODELS_DIR / "ecg_cnn_causal_v1"

# Input limits. They live here, not in configs/default.yaml, so the frozen config hash stays.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_FS, MAX_FS = 100, 1000
MAX_SECONDS = 30 * 60
# Peak-to-peak below 10 microvolts (two ADC steps of MIT-BIH) over the whole strip cannot
# hold a heartbeat, so the upload is treated as a flat line (for example, leads off).
FLAT_PEAK_TO_PEAK_MV = 0.01
# Lead names tried, in order, when a WFDB upload does not name one (mitdb, then incartdb).
DEFAULT_LEADS = ("MLII", "II")
# The out-of-range limit X was fitted on 30-minute records; below this many beats a share
# is too noisy to compare with it, so it is reported without a warning.
MIN_OUT_OF_RANGE_BEATS = 100
# XQRS and the feature filters fail on signals of a few hundred samples or less. A strip
# under 1 s has no beat after the 7 s warm-up anyway, so it is not analysed.
MIN_DETECT_SECONDS = 1

DISCLAIMER = "Research demo. Not a medical device. Not for diagnosis."
WARMUP_NOTE = (
    "No beats are classified in the first 7 s of a strip (the causal filter needs 5 s to "
    "settle and the amplitude scale 2 s of settled history), and the first and last detected "
    "beats are skipped."
)
NO_BEATS_NOTE = "No beats could be classified in this strip."


class InputError(ValueError):
    """An upload the service cannot analyse; status is the HTTP code to answer with."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Strip:
    """One lead of an uploaded recording, in mV."""

    signal: np.ndarray
    fs: int
    lead: str | None


@dataclass(frozen=True)
class ServedModel:
    """The ONNX session plus everything from metadata.json the analysis needs."""

    session: ort.InferenceSession
    metadata: dict
    config: Config

    @property
    def q(self) -> float:
        return self.metadata["conformal"]["q"]

    @property
    def bands(self) -> pd.DataFrame:
        return pd.DataFrame(self.metadata["ood"]["bands"]).T

    @property
    def limit(self) -> float:
        return self.metadata["ood"]["record_threshold_x"]


def load_model(model_dir: Path = MODEL_DIR, config: Config | None = None) -> ServedModel:
    """Load the ONNX model; refuse if its hash or the feature settings differ from metadata."""
    config = config or load_config()
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    onnx_path = model_dir / metadata["onnx_file"]
    if sha256_of(onnx_path) != metadata["onnx_sha256"]:
        raise RuntimeError(f"{onnx_path.name} does not match the SHA-256 in metadata.json")
    if feature_settings_hash(config) != metadata["feature_settings_hash"]:
        raise RuntimeError("feature settings differ from the ones the model was trained on")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return ServedModel(session, metadata, config)


def marginal_set(proba: np.ndarray, q: float) -> np.ndarray:
    """Boolean (beats, classes): class c is in the set when 1 - p(c) <= q.

    The same rule as conformal.prediction_sets with one q for every class. With q < 0.5 a
    set is either empty or holds one class.
    """
    return (1.0 - proba) <= q


def low_confidence(sets: np.ndarray) -> np.ndarray:
    """True unless the set holds exactly one class (as conformal.low_confidence)."""
    return sets.sum(axis=1) != 1


def whole_hz(fs: float) -> int:
    """The sampling rate as an integer, refusing rates outside the limits or with fractions."""
    if not np.isfinite(fs) or fs != round(fs):
        raise InputError(f"fs must be a whole number of Hz, got {fs}")
    if not MIN_FS <= fs <= MAX_FS:
        raise InputError(f"fs must be between {MIN_FS} and {MAX_FS} Hz, got {fs:g}")
    return int(round(fs))


def read_array(name: str, content: bytes) -> np.ndarray:
    """A one-channel signal from a .npy file or a one-column CSV (optional header line)."""
    try:
        if name.endswith(".npy"):
            values = np.load(io.BytesIO(content), allow_pickle=False)
            if values.dtype.kind not in "iuf":
                raise InputError(f"{name} must hold real numbers, got dtype {values.dtype}")
        else:
            lines = content.decode("utf-8-sig").strip().splitlines()
            if lines and not _is_number(lines[0].split(",")[0]):
                lines = lines[1:]
            values = np.loadtxt(lines, delimiter=",", ndmin=2)
    except InputError:
        raise
    except (ValueError, UnicodeDecodeError, OSError, EOFError) as error:
        raise InputError(f"could not read {name}: {error}") from error
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise InputError(f"{name} must hold one channel, got shape {values.shape}")
    return values


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def read_wfdb(files: dict[str, bytes], lead: str | None) -> Strip:
    """One lead, picked by name, from an uploaded .hea and its .dat file."""
    heas = [n for n in files if n.endswith(".hea")]
    if len(heas) != 1:
        raise InputError("a WFDB upload needs exactly one .hea file")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        path = folder / "upload"
        (folder / "upload.hea").write_bytes(files[heas[0]])
        try:
            header = wfdb.read_header(path)
        except Exception as error:  # wfdb raises many types for a malformed header
            raise InputError(f"could not read the .hea file: {error}") from error
        if isinstance(header, wfdb.MultiSegmentHeader):
            raise InputError("multi-segment WFDB records are not supported")
        names = [s.name for s in header.signals]
        chosen = _pick_lead(names, lead)
        signal_header = header.signals[names.index(chosen)]
        _write_dat(folder, signal_header.file_name, files)
        units = signal_header.units or "mV"
        if units != "mV":
            raise InputError(f"lead {chosen} is in {units}; only mV is accepted")
        try:
            record = wfdb.read_record(
                path, layout="uniform", channel_names=[chosen], missing_channels="error"
            ).to_legacy_record()
        except Exception as error:
            raise InputError(f"could not read the signal: {error}") from error
    return Strip(record.p_signal[:, 0].astype(np.float64), whole_hz(record.fs), chosen)


def _pick_lead(names: list[str], lead: str | None) -> str:
    if lead is not None:
        if lead not in names:
            raise InputError(f"lead {lead!r} is not in the record; its leads are {names}")
        return lead
    for name in DEFAULT_LEADS:
        if name in names:
            return name
    raise InputError(f"no MLII or II lead; name one with the lead field. Leads: {names}")


def _write_dat(folder: Path, file_name: str, files: dict[str, bytes]) -> None:
    """Save the uploaded .dat under the name the header gives, after checking that name."""
    if Path(file_name).name != file_name or not file_name.endswith(".dat"):
        raise InputError(f"the header points to an unsupported signal file: {file_name!r}")
    dats = [n for n in files if n.endswith(".dat")]
    if len(dats) != 1:
        raise InputError("a WFDB upload needs exactly one .dat file")
    # Checking the name stops a .dat that holds another lead from being read as this one.
    if Path(dats[0]).name != file_name:
        raise InputError(f"the header reads this lead from {file_name}; got {dats[0]}")
    (folder / file_name).write_bytes(files[dats[0]])


def read_upload(
    files: dict[str, bytes], fs: float | None, units: str | None, lead: str | None
) -> Strip:
    """The strip from the uploaded files: WFDB (.hea + .dat), or .npy / .csv with fs and units."""
    names = list(files)
    if any(n.endswith(".hea") for n in names):
        if len(names) != 2:
            raise InputError("a WFDB upload is exactly one .hea and one .dat file")
        return read_wfdb(files, lead)
    if len(names) != 1 or not names[0].endswith((".npy", ".csv")):
        raise InputError("upload one .npy or .csv file, or one .hea plus one .dat file")
    if fs is None:
        raise InputError("fs is required for .npy and .csv uploads")
    if units != "mV":
        raise InputError('units is required for .npy and .csv uploads and must be "mV"')
    rate = whole_hz(fs)
    return Strip(read_array(names[0], files[names[0]]), rate, lead)


def check_strip(strip: Strip) -> None:
    """Refuse a strip that is too long, holds a non-finite value or is flat everywhere."""
    signal = strip.signal
    if len(signal) / strip.fs > MAX_SECONDS:
        raise InputError(f"the strip is longer than {MAX_SECONDS // 60} minutes")
    if len(signal) == 0:
        raise InputError("the strip is empty")
    if not np.isfinite(signal).all():
        raise InputError("the strip holds NaN or infinite values")
    if np.ptp(signal) < FLAT_PEAK_TO_PEAK_MV:
        raise InputError("the strip is a flat line (peak-to-peak below 0.01 mV)")


def analyze(strip: Strip, model: ServedModel) -> dict:
    """Per-beat labels and probabilities, record counts, out-of-range share and notes."""
    check_strip(strip)
    config = model.config
    sig = config.signal
    notes = [WARMUP_NOTE]
    if strip.lead is not None:
        notes.append(f"Lead used: {strip.lead}.")
    signal = strip.signal
    if strip.fs != sig.fs:
        signal, _ = resample(signal, np.empty(0, dtype=np.int64), strip.fs, sig.fs)
        notes.append(f"Resampled from {strip.fs} Hz to {sig.fs} Hz.")

    if len(signal) < MIN_DETECT_SECONDS * sig.fs:
        peaks = np.empty(0, dtype=np.int64)
        table = pd.DataFrame({"sample": peaks})
        central = np.empty((0, 0))
    else:
        peaks = detect_peaks(signal, sig.fs)
        table, windows, _ = beat_features(pd.DataFrame({"sample": peaks}), signal, config)
        central = central_crop(windows["causal"], sig.shift_margin)
    class_names = model.metadata["class_names"]
    if len(table):
        rr = table[model.metadata["rr_columns"]].to_numpy(dtype=np.float32)
        feeds = {"window": central[:, None, :].astype(np.float32), "rr": rr}
        proba = model.session.run(["proba"], feeds)[0].astype(np.float64)
    else:
        proba = np.empty((0, len(class_names)))
        notes.append(NO_BEATS_NOTE)
    sets = marginal_set(proba, model.q)
    flags = low_confidence(sets)
    labels = np.asarray(class_names)[proba.argmax(axis=1)] if len(proba) else np.array([])

    outside = beat_out_of_range(table, central, model)
    out_of_range_part = _out_of_range(outside, model, notes)
    if flags.any():
        notes.append(
            f"{int(flags.sum())} beats are marked low_confidence: the model's top calibrated "
            f"probability for them is below {1 - model.q:.3f} (threshold fitted on DS1 "
            "training data; coverage was measured on reference beat positions). Treat their "
            "labels as uncertain and review them."
        )
    beats = [
        {
            "sample": int(round(sample * strip.fs / sig.fs)),
            "time_s": float(sample / sig.fs),
            "label": str(label),
            "probabilities": dict(zip(class_names, map(float, p), strict=True)),
            "confidence": float(p.max()),
            "prediction_set": [c for c, inside in zip(class_names, s, strict=True) if inside],
            "low_confidence": bool(flag),
            "out_of_range": bool(out),
        }
        for sample, label, p, s, flag, out in zip(
            table["sample"].to_numpy(), labels, proba, sets, flags, outside, strict=True
        )
    ]
    return {
        "model_version": f"{model.metadata['model']}+{model.metadata['onnx_sha256'][:12]}",
        "fs_input": strip.fs,
        "duration_s": len(strip.signal) / strip.fs,
        "lead": strip.lead,
        "n_detected": len(peaks),
        "n_beats": len(beats),
        "counts": {c: int((labels == c).sum()) for c in class_names},
        "n_low_confidence": int(flags.sum()),
        "beats": beats,
        "out_of_range": out_of_range_part,
        "notes": notes,
        "disclaimer": DISCLAIMER,
    }


def beat_out_of_range(table: pd.DataFrame, central: np.ndarray, model: ServedModel) -> np.ndarray:
    """True for beats with an RR interval, amplitude or noise value outside the DS1 bands."""
    if not len(table):
        return np.zeros(0, dtype=bool)
    sig = model.config.signal
    half_width = round(model.config.morphology.qrs_half_width_ms * sig.fs / 1000)
    signals = beat_signals(table, central, sig.window_before, half_width)
    return out_of_range(signals, model.bands)


def _out_of_range(outside: np.ndarray, model: ServedModel, notes: list):
    """Share of beats outside the DS1 bands; a warning only above the minimum beat count."""
    limit = model.limit
    n = len(outside)
    share = float(outside.mean()) if n else None
    warning = False
    if n < MIN_OUT_OF_RANGE_BEATS:
        notes.append(
            f"Too few beats ({n}) to judge the out-of-range share; the limit was fitted on "
            "30-minute recordings."
        )
    elif share > limit:
        warning = True
        notes.append(
            f"{share:.0%} of beats have RR interval, amplitude or noise values outside the "
            f"range seen in the training data (limit {limit:.1%}, fitted on 30-minute "
            "recordings with reference beat positions). Results for this recording may be "
            "less reliable."
        )
    return {
        "share": share,
        "n_beats_checked": n,
        "limit": limit,
        "min_beats": MIN_OUT_OF_RANGE_BEATS,
        "warning": warning,
    }
