"""One-time evaluation of the frozen models on DS2 and INCART: python -m ecg final-eval.

Steps, in this order (pre-registration, Deviations, points 7 and 8):
1. checks: no earlier real run, the config and data hashes, the pre-registration text, every
   frozen model file, the temperatures, the DS1-fitted json files and, for the real run,
   the git state;
2. features for every test record (reference beats, plus XQRS detections on DS2);
3. predictions of all 60 frozen models, saved to disk;
4. scores, computed in memory from the saved predictions;
5. publish: only here is anything about performance printed, logged to MLflow or written.

--dry-run runs the same steps with DS1 records standing in for DS2 and INCART (in-sample,
so its numbers mean nothing) and checks that the frozen models reproduce their stored
out-of-fold logits. --preflight builds the test-set features without any model and reports
label-free counts only.
"""

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from ecg.bootstrap import resample_counts
from ecg.calibrate import ece, reliability_table
from ecg.config import (
    MODELS_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    Config,
    config_hash,
    load_config,
    resolve_data_dir,
)
from ecg.cv import LOGIT_COLUMNS
from ecg.data.download import sha256_of
from ecg.data.records import read_record
from ecg.data.splits import DS1, DS2
from ecg.eval_features import DROP_REASONS, beat_features
from ecg.evaluate import (
    VARIANTS,
    detected_frame,
    detected_outcomes,
    detected_table,
    drop_table,
    ensemble_predictions,
    extras_table,
    h1_row,
    h2_row,
    leave_one_out,
    per_record_table,
    q_table,
    set_scores,
)
from ecg.features import RR_SETS, feature_settings_hash, pipeline_columns
from ecg.models.gbm import encode
from ecg.ood import beat_signals
from ecg.preprocess import PIPELINES, central_crop
from ecg.rpeaks import detect_peaks
from ecg.tracking import check_manifest, git_commit, start_run

MODES = ("final", "dry-run", "preflight")

# What the pre-registration froze (commit 0b98ae1, "Frozen models" and "Frozen artifacts").
FROZEN_PREREG_COMMIT = "0b98ae1a9d486e1eaf74c8e4b9e8f2a5a5f5b522"
FROZEN_MODEL_COMMIT = "42fafd7be16c227ba1167b624670e93e5b3752b6"
FROZEN_MODULES = [
    "configs",
    "src/ecg/preprocess.py",
    "src/ecg/features.py",
    "src/ecg/calibrate.py",
    "src/ecg/train.py",
    "src/ecg/cv.py",
    "src/ecg/ood.py",
    "src/ecg/metrics.py",
    "src/ecg/models",
    "src/ecg/data",
]
FROZEN_CONFIG_HASH = "d642f99a147c"
FROZEN_FEATURE_HASH = "568269de019a"
PREREG_PATH = REPO_ROOT / "docs" / "PREREGISTRATION.md"
FITTED_FILES = ("conformal_thresholds.json", "ood_bands.json")
INCART_RECORDS, INCART_PATIENTS = 75, 32

# Bootstrap seeds: the configured seed for the DS2 rows, the next one for INCART, so the
# two terms of H2 are drawn independently (Deviations, point 4).
INCART_SEED_OFFSET = 1
# Sensitivity rows: each drops one record. In the dry run, DS1 records with the same role
# stand in: 201 (same subject as 202), 209 (most S beats) and 208 (most F beats).
LEAVE_OUT = {"ds2_no202": "202", "ds2_no232": "232", "ds2_no213": "213"}
DRY_RUN_LEAVE_OUT = {"ds2_no202": "201", "ds2_no232": "209", "ds2_no213": "208"}

OUTPUTS = (
    "scores.csv",
    "h1.csv",
    "h2.csv",
    "per_record.csv",
    "loro.csv",
    "reliability.csv",
    "q_beats.csv",
    "drops.csv",
    "detected_peaks.csv",
    "detected_extras.csv",
    "run.json",
)
DONE = ".done"
# Written just before the first metric is computed. From then on the run counts as done,
# even if it stops before publishing (Deviations, point 8).
SCORING_STARTED = "scoring_started.json"
# cuDNN convolutions on the GPU round differently when a beat sits in a different batch,
# so the dry run (all of DS1 at once) cannot match the out-of-fold logits (one fold at a
# time) bit for bit. Same batches gave a difference of exactly 0; all-DS1 batches about 1e-3.
CNN_LOGIT_LIMIT = 1e-2
GIT_CODE_PATHS = [
    "src",
    "configs",
    "tests",
    "pyproject.toml",
    "uv.lock",
    "docs/PREREGISTRATION.md",
]
ID_COLUMNS = ["db", "record", "subject", "sample", "symbol", "aami_class", "split", "fold"]
DETECTED_ID_COLUMNS = ["db", "record", "subject", "sample", "split", "fold"]


@dataclass(frozen=True)
class EvalSet:
    """One test database: its records, the bootstrap resampling unit and seed."""

    name: str
    db: str
    records: tuple[str, ...]
    group: str  # column resampled by the bootstrap: record, subject (patient) or fold
    seed: int
    detect: bool  # also evaluated with XQRS-detected R peaks


@dataclass
class BeatSet:
    """The kept beats of one test set, their widened windows, and every beat's drop reason."""

    table: pd.DataFrame
    windows: dict[str, np.ndarray]
    reasons: pd.DataFrame


@dataclass(frozen=True)
class Registered:
    """Values read from the registered part of the pre-registration."""

    model_hashes: dict[str, str]
    temperatures: dict[str, float]
    fitted_hashes: dict[str, str]


def output_dir(mode: str) -> Path:
    """Where a mode writes its tables (the dry run and the pre-flight under results/tmp/)."""
    if mode == "final":
        return RESULTS_DIR / "final"
    return RESULTS_DIR / "tmp" / ("final_dryrun" if mode == "dry-run" else "preflight")


def predictions_dir(config: Config, mode: str) -> Path:
    """Where the per-beat features, windows and member logits are saved (git-ignored data)."""
    name = "holdout" if mode == "final" else "holdout_dryrun"
    return resolve_data_dir(config) / "processed" / name


def refuse_rerun(out_dir: Path, mode: str, force: bool) -> None:
    """The real run happens once: any file in results/final blocks it unless --force.

    An empty folder (a run that stopped before its first metric) does not count as a run.
    """
    if mode == "final" and not force and out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(
            f"{out_dir} already holds a run; the final evaluation runs once. Use --force only "
            "after a bug fix, and report both runs under Deviations"
        )


def prepare_output_dirs(out_dir: Path, pred_dir: Path, mode: str) -> None:
    """Start from empty folders; a forced real run first moves the earlier run to *_run1."""
    if mode != "final":
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        return
    if out_dir.exists() and any(out_dir.iterdir()):
        for folder in (out_dir, pred_dir):
            archive = folder.with_name(folder.name + "_run1")
            if archive.exists():
                raise RuntimeError(f"{archive} exists: the evaluation may be re-run only once")
        for folder in (out_dir, pred_dir):
            if folder.exists():
                folder.rename(folder.with_name(folder.name + "_run1"))
    out_dir.mkdir(parents=True, exist_ok=True)


def check_config(config: Config) -> str:
    """Refuse a config or data that differ from the frozen ones; return the manifest hash."""
    if config_hash(config) != FROZEN_CONFIG_HASH:
        raise RuntimeError(f"config hash {config_hash(config)} is not the frozen one")
    if feature_settings_hash(config) != FROZEN_FEATURE_HASH:
        raise RuntimeError("feature settings differ from the frozen ones")
    return check_manifest(config)


def frozen_prereg_text() -> str:
    """The pre-registration as committed at the freeze."""
    return subprocess.run(
        ["git", "show", f"{FROZEN_PREREG_COMMIT}:docs/PREREGISTRATION.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout


def registered_part(text: str) -> str:
    """Everything above the Deviations section, which must never change."""
    return text.split("\n## Deviations", 1)[0]


def check_prereg(text: str, frozen_text: str) -> None:
    """Refuse if the registered part of the pre-registration differs from the frozen commit."""
    if registered_part(text) != registered_part(frozen_text):
        raise RuntimeError("PREREGISTRATION.md differs from the frozen text above Deviations")


MODEL_ROW = re.compile(
    r"^\| (?:GBM|CNN) \| (?:offline|causal) \| \d \| \d \| "
    r"`(models/cv/[\w/.]+)` \| `([0-9a-f]{64})` \|$",
    re.MULTILINE,
)
TEMPERATURE_ROW = re.compile(r"^\| (GBM|CNN) \| (offline|causal) \| (\d+\.\d+) \|$", re.MULTILINE)
FITTED_HASH = re.compile(r"`results/([\w.]+\.json)` \(SHA-256 `([0-9a-f]{64})`\)")


def registered_values(text: str, n_models: int = 60) -> Registered:
    """Model hashes, temperatures and DS1-fitted file hashes from the registered text."""
    part = registered_part(text)
    models = dict(MODEL_ROW.findall(part))
    temperatures = {f"{m.lower()}_{p}": float(t) for m, p, t in TEMPERATURE_ROW.findall(part)}
    fitted = dict(FITTED_HASH.findall(part))
    if len(models) != n_models or len(temperatures) != len(VARIANTS):
        raise RuntimeError(
            f"read {len(models)} model hashes and {len(temperatures)} temperatures "
            "from the pre-registration"
        )
    if set(fitted) != set(FITTED_FILES):
        raise RuntimeError(f"expected hashes for {FITTED_FILES}, read {sorted(fitted)}")
    return Registered(models, temperatures, fitted)


def check_files(expected: dict[str, Path], hashes: dict[str, str]) -> None:
    """Refuse if any file is missing or its SHA-256 differs from the registered one."""
    problems = []
    for name, sha in hashes.items():
        path = expected[name]
        if not path.exists():
            problems.append(f"missing: {name}")
        elif sha256_of(path) != sha:
            problems.append(f"SHA-256 differs: {name}")
    if problems:
        raise RuntimeError(
            "frozen files do not match the pre-registration:\n" + "\n".join(problems)
        )


def model_path(relative: str) -> Path:
    """A registered path such as models/cv/gbm_offline/fold0_seed0.txt, under MODELS_DIR."""
    return MODELS_DIR / Path(relative).relative_to("models")


def check_frozen_files(registered: Registered) -> dict[str, float]:
    """Check the 60 model files, the DS1-fitted json files and the temperatures; return the T."""
    check_files({r: model_path(r) for r in registered.model_hashes}, registered.model_hashes)
    check_files({f: RESULTS_DIR / f for f in FITTED_FILES}, registered.fitted_hashes)
    path = RESULTS_DIR / "temperatures.json"
    if not path.exists():
        raise RuntimeError("results/temperatures.json is missing")
    temperatures = json.loads(path.read_text(encoding="utf-8"))
    if temperatures != registered.temperatures:
        raise RuntimeError(
            f"temperatures {temperatures} differ from the registered {registered.temperatures}"
        )
    return temperatures


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def check_git_state() -> None:
    """The real run starts only on main, with clean code, at a commit already pushed.

    The frozen pre-registration must be in its history, and the frozen modules must be
    unchanged since the frozen-model commit.
    """
    if _git("symbolic-ref", "-q", "HEAD").stdout.strip() != "refs/heads/main":
        raise RuntimeError("the final evaluation runs on the main branch only")
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *GIT_CODE_PATHS)
    if status.returncode != 0 or status.stdout.strip():
        raise RuntimeError(f"code is not clean:\n{status.stdout}")
    if _git("merge-base", "--is-ancestor", "HEAD", "refs/remotes/origin/main").returncode != 0:
        raise RuntimeError("HEAD is not on origin/main yet: push the evaluation code first")
    if _git("merge-base", "--is-ancestor", FROZEN_PREREG_COMMIT, "HEAD").returncode != 0:
        raise RuntimeError("the frozen pre-registration commit is not in this history")
    if _git("diff", "--quiet", FROZEN_MODEL_COMMIT, "HEAD", "--", *FROZEN_MODULES).returncode:
        raise RuntimeError("frozen modules changed since the frozen-model commit")


def eval_sets(mode: str, beats: pd.DataFrame, config: Config) -> list[EvalSet]:
    """The test sets of a mode. The dry run uses DS1 records only."""
    seed = config.evaluation.bootstrap_seed
    incart_seed = seed + INCART_SEED_OFFSET
    if mode == "dry-run":
        early = beats[beats["record"].isin(DS1) & (beats["fold"] <= 2)]
        stand_in = tuple(sorted(early["record"].unique()))
        return [
            EvalSet("ds2", "mitdb", DS1, "record", seed, detect=True),
            EvalSet("incart", "mitdb", stand_in, "fold", incart_seed, detect=False),
        ]
    incart_beats = beats[beats["db"] == "incartdb"]
    incart = tuple(sorted(incart_beats["record"].unique()))
    n_patients = incart_beats["subject"].nunique()
    if len(incart) != INCART_RECORDS or n_patients != INCART_PATIENTS:
        raise RuntimeError(f"INCART has {len(incart)} records and {n_patients} patients")
    return [
        EvalSet("ds2", "mitdb", DS2, "record", seed, detect=True),
        EvalSet("incart", "incartdb", incart, "subject", incart_seed, detect=False),
    ]


def _record_part(beats: pd.DataFrame, signal: np.ndarray, config: Config):
    table, windows, reasons = beat_features(beats, signal, config)
    return table, windows, beats.assign(reason=reasons)


def _combine(parts) -> BeatSet:
    tables = [table for table, _, _ in parts if len(table)]
    windows = {p: np.concatenate([w[p] for _, w, _ in parts]) for p in PIPELINES}
    reasons = pd.concat([r for _, _, r in parts], ignore_index=True)
    return BeatSet(pd.concat(tables, ignore_index=True), windows, reasons)


def add_noise_index(beat_set: BeatSet, config: Config) -> None:
    """Add the OOD noise index of every kept beat (label-free; used in phase 7)."""
    sig = config.signal
    central = central_crop(beat_set.windows["causal"], sig.shift_margin)
    half_width = round(config.morphology.qrs_half_width_ms * sig.fs / 1000)
    signals = beat_signals(beat_set.table, central, sig.window_before, half_width)
    beat_set.table["noise_index"] = signals["noise_index"].to_numpy()


def build_beat_sets(
    eval_set: EvalSet, beats: pd.DataFrame, raw_dir: Path, config: Config
) -> dict[str, BeatSet]:
    """Features for every record of a test set; on DS2 also for the XQRS detections."""
    reference, detected = [], []
    for record_id in eval_set.records:
        print(f"{eval_set.name}: features for {eval_set.db}/{record_id}", flush=True)
        rec = read_record(eval_set.db, record_id, raw_dir, config.signal.fs)
        mine = (beats["db"] == eval_set.db) & (beats["record"] == record_id)
        record_beats = beats.loc[mine, ID_COLUMNS].reset_index(drop=True)
        if not np.array_equal(record_beats["sample"].to_numpy(), rec.beat_samples):
            raise ValueError(f"beat table does not match record {record_id}")
        reference.append(_record_part(record_beats, rec.signal, config))
        if eval_set.detect:
            first = record_beats.iloc[0]
            peaks = detect_peaks(rec.signal, rec.fs)
            ids = {c: first[c] for c in DETECTED_ID_COLUMNS if c != "sample"}
            detections = pd.DataFrame({**ids, "sample": peaks})[DETECTED_ID_COLUMNS]
            detected.append(_record_part(detections, rec.signal, config))
    sets = {eval_set.name: _combine(reference)}
    add_noise_index(sets[eval_set.name], config)
    if eval_set.detect:
        sets[f"{eval_set.name}_detected"] = _combine(detected)
    return sets


def member_paths(model: str, pipeline: str, config: Config) -> list[tuple[int, int, Path]]:
    """(fold, seed, file) of the 15 members of one ensemble, in a fixed order."""
    suffix = ".txt" if model == "gbm" else ".pt"
    folder = MODELS_DIR / "cv" / f"{model}_{pipeline}"
    return [
        (fold, seed, folder / f"fold{fold}_seed{seed}{suffix}")
        for fold in range(config.cv.n_folds)
        for seed in config.cv.seeds
    ]


def check_provenance(about: dict, pipeline: str, path: Path) -> None:
    """Refuse a model trained for another pipeline or on other feature settings."""
    if about.get("pipeline") != pipeline or about.get("feature_settings_hash") != (
        FROZEN_FEATURE_HASH
    ):
        raise RuntimeError(f"{path.name} was not trained on the frozen {pipeline} features")


def gbm_member_logits(path: Path, pipeline: str, table: pd.DataFrame, config: Config):
    """Raw class scores of one frozen GBM (the saved model holds only its best rounds)."""
    about = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    check_provenance(about, pipeline, path)
    columns = pipeline_columns(pipeline, config.morphology)
    booster = lgb.Booster(model_file=str(path))
    if about.get("columns") != columns or booster.feature_name() != columns:
        raise RuntimeError(f"{path.name} expects other input columns")
    return booster.predict(table[columns], raw_score=True)


def cnn_member_logits(
    path: Path, pipeline: str, table: pd.DataFrame, windows: np.ndarray, config: Config
):
    """Logits of one frozen CNN, from the central window and its own RR scaler."""
    from ecg.train import load_checkpoint, predict_logits, to_device

    model, checkpoint = load_checkpoint(path, config.cnn.device)
    check_provenance(checkpoint["provenance"], pipeline, path)
    rr_columns = RR_SETS[pipeline]
    if checkpoint["rr_columns"] != rr_columns:
        raise RuntimeError(f"{path.name} expects other RR inputs")
    rr = table[rr_columns].to_numpy(dtype=np.float64)
    data = to_device(
        windows,
        rr,
        np.zeros(len(table), dtype=np.int64),
        np.asarray(checkpoint["rr_mean"]),
        np.asarray(checkpoint["rr_sd"]),
        config.cnn.device,
    )
    return predict_logits(model, data, config.signal.shift_margin)


def variant_logits(model: str, pipeline: str, beat_set: BeatSet, config: Config) -> np.ndarray:
    """Logits of all 15 members of one ensemble: (members, beats, 4)."""
    parts = []
    for _, _, path in member_paths(model, pipeline, config):
        if model == "gbm":
            parts.append(gbm_member_logits(path, pipeline, beat_set.table, config))
        else:
            windows = beat_set.windows[pipeline]
            parts.append(cnn_member_logits(path, pipeline, beat_set.table, windows, config))
    return np.stack(parts)


def predict_and_save(
    beat_sets: dict[str, BeatSet], config: Config, pred_dir: Path
) -> dict[str, str]:
    """Predict every beat with every member and save it all; return each file's SHA-256."""
    if any(model == "cnn" for model, _ in VARIANTS):
        from ecg.train import check_environment

        check_environment(config.cnn.device)
    pred_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, beat_set in beat_sets.items():
        print(f"{name}: predicting {len(beat_set.table)} beats with 60 models", flush=True)
        logits = {f"{m}_{p}": variant_logits(m, p, beat_set, config) for m, p in VARIANTS}
        beat_set.table.to_parquet(pred_dir / f"{name}_beats.parquet", index=False)
        beat_set.reasons.to_parquet(pred_dir / f"{name}_reasons.parquet", index=False)
        np.save(pred_dir / f"{name}_causal_windows.npy", beat_set.windows["causal"])
        np.savez(pred_dir / f"{name}_logits.npz", **logits)
        for suffix in ("beats.parquet", "reasons.parquet", "causal_windows.npy", "logits.npz"):
            file_name = f"{name}_{suffix}"
            hashes[file_name] = sha256_of(pred_dir / file_name)
    return hashes


def load_saved(pred_dir: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The saved beat table, drop reasons and member logits of one test set."""
    table = pd.read_parquet(pred_dir / f"{name}_beats.parquet")
    reasons = pd.read_parquet(pred_dir / f"{name}_reasons.parquet")
    with np.load(pred_dir / f"{name}_logits.npz") as saved:
        logits = {key: saved[key] for key in saved.files}
    return table, reasons, logits


def check_reproduces_ds1(beat_set: BeatSet, pred_dir: Path, config: Config) -> dict:
    """Dry run only: the DS1 features, windows and out-of-fold logits must come out again.

    The feature table and windows must be identical to the ones the models were trained
    on. Each member's logits on the records of the fold it scored must equal the stored
    out-of-fold logits: exactly for the GBM, within CNN_LOGIT_LIMIT for the CNN. Returns the
    largest absolute logit difference and the number of changed classes per ensemble.
    """
    processed = resolve_data_dir(config) / "processed"
    stored = pd.read_parquet(processed / "features_ds1.parquet")
    if not beat_set.table.drop(columns="noise_index").equals(stored):
        raise RuntimeError("DS1 features built by final-eval differ from features_ds1.parquet")
    for pipeline in PIPELINES:
        stored_windows = np.load(processed / f"windows_ds1_{pipeline}.npy")
        if not np.array_equal(beat_set.windows[pipeline], stored_windows):
            raise RuntimeError(f"DS1 {pipeline} windows differ from the stored ones")

    _, _, logits = load_saved(pred_dir, "ds2")
    position = pd.Series(
        np.arange(len(beat_set.table)),
        index=pd.MultiIndex.from_frame(beat_set.table[["record", "sample"]]),
    )
    differences = {}
    for model, pipeline in VARIANTS:
        name = f"{model}_{pipeline}"
        oof = pd.read_parquet(processed / "oof" / f"{name}.parquet")
        largest, changed = 0.0, 0
        for member, (fold, seed, _) in enumerate(member_paths(model, pipeline, config)):
            part = oof[(oof["fold"] == fold) & (oof["seed"] == seed)]
            rows = position.loc[pd.MultiIndex.from_frame(part[["record", "sample"]])].to_numpy()
            got = logits[name][member][rows]
            want = part[LOGIT_COLUMNS].to_numpy()
            largest = max(largest, float(np.abs(got - want).max()))
            changed += int((got.argmax(axis=1) != want.argmax(axis=1)).sum())
        limit = 0.0 if model == "gbm" else CNN_LOGIT_LIMIT
        if largest > limit:
            raise RuntimeError(f"{name}: logits differ from the stored OOF by up to {largest:g}")
        differences[name] = {"max_logit_difference": largest, "changed_classes": changed}
    return differences


def _scored(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["aami_class"] != "Q"].reset_index(drop=True)


def _variant_rows(name, frame, group, counts, level, extra=None, with_missed=False):
    rows = []
    for model, pipeline in VARIANTS:
        pred = frame[f"{model}_{pipeline}"].to_numpy()
        row = {"set": name, "model": model, "pipeline": pipeline, "group_unit": group}
        row |= extra or {}
        row |= set_scores(frame["aami_class"], pred, frame[group], counts, level, with_missed)
        rows.append(row)
    return rows


def score_all(
    pred_dir: Path, sets: list[EvalSet], config: Config, temperatures: dict, mode: str
) -> dict[str, pd.DataFrame]:
    """Every registered table, computed in memory from the saved predictions; nothing is written."""
    ev = config.evaluation
    level, n_resamples = ev.interval_level, ev.bootstrap_resamples
    leave_out = DRY_RUN_LEAVE_OUT if mode == "dry-run" else LEAVE_OUT
    by_name = {s.name: s for s in sets}

    predicted, probabilities, reasons = {}, {}, {}
    for name in [s.name for s in sets] + ["ds2_detected"]:
        table, reasons[name], logits = load_saved(pred_dir, name)
        id_columns = ID_COLUMNS if name != "ds2_detected" else DETECTED_ID_COLUMNS
        frame = table[id_columns].copy()
        for model, pipeline in VARIANTS:
            key = f"{model}_{pipeline}"
            probabilities[(name, key)], frame[key] = ensemble_predictions(
                logits[key], temperatures[key]
            )
        predicted[name] = frame

    def counts_for(frame, group, seed):
        return resample_counts(frame[group].nunique(), n_resamples, seed)

    ds2_set, incart_set = by_name["ds2"], by_name["incart"]
    ds2 = _scored(predicted["ds2"])
    incart = _scored(predicted["incart"])
    ds2_counts = counts_for(ds2, "record", ds2_set.seed)
    incart_counts = counts_for(incart, incart_set.group, incart_set.seed)

    rows = _variant_rows("ds2", ds2, "record", ds2_counts, level)
    for name, record in leave_out.items():
        subset = ds2[ds2["record"] != record].reset_index(drop=True)
        counts = counts_for(subset, "record", ds2_set.seed)
        rows += _variant_rows(name, subset, "record", counts, level, {"left_out": record})

    ref_outcomes, det_outcomes = detected_outcomes(
        reasons["ds2"], reasons["ds2_detected"], config.signal.fs
    )
    detected = detected_frame(ref_outcomes, predicted["ds2_detected"])
    rows += _variant_rows("ds2_detected", detected, "record", ds2_counts, level, with_missed=True)
    rows += _variant_rows("incart", incart, incart_set.group, incart_counts, level)
    scores = pd.DataFrame(rows)

    bins = ev.ece_bins
    reliability, ece_values = [], {}
    for name, frame in (("ds2", predicted["ds2"]), ("incart", predicted["incart"])):
        is_scored = (frame["aami_class"] != "Q").to_numpy()
        y = encode(frame.loc[is_scored, "aami_class"])
        for model, pipeline in VARIANTS:
            proba = probabilities[(name, f"{model}_{pipeline}")][is_scored]
            ece_values[(name, model, pipeline)] = ece(proba, y, bins)
            table = pd.DataFrame(reliability_table(proba, y, bins))
            table.insert(0, "bin", np.arange(bins))
            reliability.append(table.assign(set=name, model=model, pipeline=pipeline))
    scores["ece"] = [
        ece_values.get((s, m, p), np.nan)
        for s, m, p in zip(scores["set"], scores["model"], scores["pipeline"], strict=True)
    ]

    h1 = []
    for model in ("gbm", "cnn"):
        row = h1_row(
            ds2["aami_class"],
            ds2[f"{model}_offline"],
            ds2[f"{model}_causal"],
            ds2["record"],
            ds2_counts,
            level,
        )
        h1.append({"model": model, "set": "ds2", **row})

    def h2_part(frame, group, counts):
        return {
            "y_true": frame["aami_class"],
            "gbm": frame["gbm_offline"],
            "cnn": frame["cnn_offline"],
            "groups": frame[group],
            "counts": counts,
        }

    h2 = h2_row(
        h2_part(ds2, "record", ds2_counts),
        h2_part(incart, incart_set.group, incart_counts),
        level,
    )
    h2 = {
        "first": "ds2",
        "second": "incart",
        **h2,
        "decision": "descriptive (pre-registered power check)",
        "seed_first": ds2_set.seed,
        "seed_second": incart_set.seed,
    }

    per_record, loro = [], []
    for model, pipeline in VARIANTS:
        pred = ds2[f"{model}_{pipeline}"]
        labels = {"model": model, "pipeline": pipeline}
        per_record.append(per_record_table(ds2["aami_class"], pred, ds2["record"]).assign(**labels))
        loro.append(leave_one_out(ds2["aami_class"], pred, ds2["record"]).assign(**labels))

    return {
        "scores.csv": scores,
        "h1.csv": pd.DataFrame(h1),
        "h2.csv": pd.DataFrame([h2]),
        "per_record.csv": pd.concat(per_record, ignore_index=True),
        "loro.csv": pd.concat(loro, ignore_index=True),
        "reliability.csv": pd.concat(reliability, ignore_index=True),
        "q_beats.csv": q_table(predicted, ["ds2", "incart"]),
        "drops.csv": drop_table(reasons, ["ds2", "incart"]),
        "detected_peaks.csv": detected_table(ref_outcomes, det_outcomes),
        "detected_extras.csv": extras_table(det_outcomes, predicted["ds2_detected"]),
    }


HEADLINE_PRINT = ["set", "model", "pipeline", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"]


def publish(
    scores: dict[str, pd.DataFrame], info: dict, out_dir: Path, mode: str, config: Config
) -> None:
    """The only step that prints, logs or writes anything about performance."""
    tag = "final-holdout" if mode == "final" else "final-dryrun"
    with start_run(config, "final_eval" if mode == "final" else "final_eval_dryrun") as run:
        mlflow.set_tag("evaluation", tag)
        mlflow.log_params({"mode": mode, "n_model_files_checked": info["n_model_files_checked"]})
        info = {**info, "mlflow_run_id": run.info.run_id, "mlflow_tag": tag}
        for name, table in scores.items():
            table = table.assign(mlflow_run_id=run.info.run_id)
            table.to_csv(out_dir / name, index=False, lineterminator="\n")
            mlflow.log_artifact(str(out_dir / name))
        main_rows = scores["scores.csv"]
        for row in main_rows.itertuples():
            mlflow.log_metric(f"{row.set}_{row.model}_{row.pipeline}_macro_f1", row.macro_f1)
        info["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
        text = json.dumps(info, indent=1, default=str) + "\n"
        (out_dir / "run.json").write_text(text, encoding="utf-8", newline="\n")
        mlflow.log_artifact(str(out_dir / "run.json"))
    print(main_rows[HEADLINE_PRINT].round(4).to_string(index=False))
    print(f"final-eval ({mode}): MLflow run {run.info.run_id}, tables in {out_dir}")
    (out_dir / DONE).write_text(info["finished"] + "\n", encoding="utf-8", newline="\n")


def publish_preflight(beat_sets: dict[str, BeatSet], out_dir: Path) -> None:
    """Label-free counts only: drops per record and reason, non-finite feature values."""
    drops = []
    for name, beat_set in beat_sets.items():
        if name.endswith("_detected"):
            continue
        counts = pd.crosstab(beat_set.reasons["record"], beat_set.reasons["reason"])
        counts = counts.reindex(columns=DROP_REASONS, fill_value=0)
        drops.append(counts.reset_index().assign(set=name))
    drops = pd.concat(drops, ignore_index=True)
    drops.columns.name = None

    nonfinite = []
    for name, beat_set in beat_sets.items():
        numeric = beat_set.table.select_dtypes("number")
        bad = (~np.isfinite(numeric.to_numpy(dtype=float))).sum(axis=0)
        for column, n in zip(numeric.columns, bad, strict=True):
            if n:
                nonfinite.append({"set": name, "column": column, "n_nonfinite": int(n)})
    nonfinite = pd.DataFrame(nonfinite, columns=["set", "column", "n_nonfinite"])

    drops.to_csv(out_dir / "preflight_drops.csv", index=False, lineterminator="\n")
    nonfinite.to_csv(out_dir / "preflight_nonfinite.csv", index=False, lineterminator="\n")
    print(drops.groupby("set")[DROP_REASONS].sum().to_string())
    print(nonfinite.to_string(index=False) if len(nonfinite) else "no non-finite feature values")
    print(f"pre-flight: no model loaded; tables in {out_dir}")


def run_final_eval(mode: str = "final", force: bool = False, config: Config | None = None) -> None:
    """Run the final evaluation, its dry run on DS1, or the model-free pre-flight."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    config = config or load_config()
    out_dir = output_dir(mode)
    refuse_rerun(out_dir, mode, force)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    commit = git_commit()

    manifest = check_config(config)
    text = PREREG_PATH.read_text(encoding="utf-8")
    check_prereg(text, frozen_prereg_text())
    registered = registered_values(text)
    if mode != "preflight":
        temperatures = check_frozen_files(registered)
    if mode == "final":
        check_git_state()
    pred_dir = predictions_dir(config, mode)
    prepare_output_dirs(out_dir, pred_dir, mode)

    data_dir = resolve_data_dir(config)
    beats = pd.read_parquet(data_dir / "processed" / "beats.parquet")
    sets = eval_sets(mode, beats, config)
    beat_sets = {}
    for eval_set in sets:
        beat_sets |= build_beat_sets(eval_set, beats, data_dir / "raw", config)
    if mode == "preflight":
        publish_preflight(beat_sets, out_dir)
        return

    prediction_hashes = predict_and_save(beat_sets, config, pred_dir)
    reproduction = None
    if mode == "dry-run":
        reproduction = check_reproduces_ds1(beat_sets["ds2"], pred_dir, config)

    marker = {"started": datetime.now(UTC).isoformat(timespec="seconds"), **prediction_hashes}
    text = json.dumps(marker, indent=1) + "\n"
    (out_dir / SCORING_STARTED).write_text(text, encoding="utf-8", newline="\n")
    scores = score_all(pred_dir, sets, config, temperatures, mode)
    info = {
        "mode": mode,
        "started": started,
        "git_commit": commit,
        "config_hash": config_hash(config),
        "feature_settings_hash": feature_settings_hash(config),
        "manifest_hash": manifest,
        "frozen_prereg_commit": FROZEN_PREREG_COMMIT,
        "n_model_files_checked": len(registered.model_hashes),
        "temperatures": temperatures,
        "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        "bootstrap_seeds": {s.name: s.seed for s in sets},
        "records": {s.name: list(s.records) for s in sets},
        "n_kept_beats": {name: len(b.table) for name, b in beat_sets.items()},
        "prediction_files": {name: {"sha256": sha} for name, sha in prediction_hashes.items()},
        "prediction_dir": str(pred_dir),
        "dry_run_reproduction": reproduction,
    }
    publish(scores, info, out_dir, mode, config)
