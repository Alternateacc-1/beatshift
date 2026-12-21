"""The one SVDB test of Stage 2 (docs/PREREGISTRATION_STAGE2.md).

Order: refuse a second run; check the plan text, the v1 and v2 model files, the temperatures
and the SVDB files against their registered hashes; build features for every SVDB record
(ECG1 by name, 128 Hz resampled to 360 Hz, reference beats and XQRS detections); predict every
beat with every member and save it all with its SHA-256; only then score.

The dry run (--dry-run) runs the same code on three DS1 records and checks that each member
reproduces its own saved out-of-fold logits on the records of the fold it scored. It writes
to results/stage2/svdb_dryrun/ and may be repeated.
"""

import json
import re
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import wfdb

from ecg.bootstrap import paired_differences, resample_counts
from ecg.config import MODELS_DIR, REPO_ROOT, RESULTS_DIR, Config, resolve_data_dir
from ecg.cv import LOGIT_COLUMNS
from ecg.data.download import sha256_of
from ecg.data.labels import beat_mask, to_aami
from ecg.data.records import Record, read_record, resample
from ecg.eval_features import beat_features
from ecg.evaluate import (
    MISSED,
    detected_outcomes,
    ensemble_predictions,
    group_matrices,
    headline_f1,
    interval,
    per_record_table,
    set_scores,
)
from ecg.final_eval import (
    check_frozen_files,
    cnn_member_logits,
    frozen_prereg_text,
    gbm_member_logits,
    registered_values,
)
from ecg.rpeaks import MATCHED, detect_peaks
from ecg.stage2.b2 import REC_COLUMN, rr2_column
from ecg.stage2.download import MANIFEST_NAME, stage2_manifest_entries
from ecg.stage2.freeze import V2_ENSEMBLES
from ecg.stage2.svdb import SVDB_FS, SVDB_LEAD, svdb_records

PLAN_PATH = REPO_ROOT / "docs" / "PREREGISTRATION_STAGE2.md"
# The commit that froze the Stage 2 plan; the SVDB run refuses to start if the plan differs from it.
FROZEN_PLAN_COMMIT = "ff13b8c8428dbad830fb23bb45881d63432f6157"
V1_ENSEMBLES = {
    "gbm_offline": ("gbm", "offline"),
    "gbm_causal": ("gbm", "causal"),
    "cnn_offline": ("cnn", "offline"),
    "cnn_causal": ("cnn", "causal"),
}
ENSEMBLES = {**V1_ENSEMBLES, **V2_ENSEMBLES}
H4 = ("gbm_causal_rr2", "gbm_causal")
# Descriptive comparisons of each v2 ensemble with the v1 ensemble it changes.
COMPARISONS = [
    H4,
    ("gbm_offline_rr2", "gbm_offline"),
    ("cnn_causal_rr2", "cnn_causal"),
    ("cnn_causal_train2", "cnn_causal"),
    ("cnn_causal_train2_rr2", "cnn_causal"),
]
H4_MAX_WIDTH = 0.10
DRY_RUN_RECORDS = ("101", "201", "215")
CNN_LOGIT_LIMIT = 1e-2
DONE = ".done"
ID_COLUMNS = ["db", "record", "subject", "sample", "symbol", "aami_class", "split", "fold"]
DETECTED_ID_COLUMNS = ["db", "record", "subject", "sample", "split", "fold"]
REGISTERED_HASH = re.compile(r"`([\w./-]+)` \(SHA-256 `([0-9a-f]{64})`\)")


def output_dir(dry_run: bool) -> Path:
    return RESULTS_DIR / "stage2" / ("svdb_dryrun" if dry_run else "svdb")


def read_svdb_record(raw_dir: Path, record_id: str, target_fs: int) -> Record:
    """ECG1 of one SVDB record, picked by name and resampled to target_fs, with its beats."""
    path = raw_dir / "svdb" / record_id
    rec = wfdb.rdrecord(str(path), channel_names=[SVDB_LEAD])
    if rec.sig_name != [SVDB_LEAD] or int(round(rec.fs)) != SVDB_FS:
        raise ValueError(f"svdb/{record_id}: expected {SVDB_LEAD} at {SVDB_FS} Hz")
    ann = wfdb.rdann(str(path), "atr")
    symbols = np.asarray(ann.symbol)
    samples = np.asarray(ann.sample)
    keep = beat_mask(symbols) & (samples >= 0) & (samples < rec.sig_len)
    signal, beat_samples = resample(rec.p_signal[:, 0], samples[keep], SVDB_FS, target_fs)
    return Record("svdb", record_id, target_fs, signal, beat_samples, symbols[keep])


def beat_table(rec: Record, split: str, fold: int) -> pd.DataFrame:
    """Every reference beat of one record, with the ID columns the beat features carry over."""
    return pd.DataFrame(
        {
            "db": rec.db,
            "record": rec.record_id,
            "subject": rec.record_id,
            "sample": rec.beat_samples,
            "symbol": rec.beat_symbols,
            "aami_class": [to_aami(s) for s in rec.beat_symbols],
            "split": split,
            "fold": fold,
        }
    )


def build_sets(records: list[Record], beats: list[pd.DataFrame], config: Config) -> dict:
    """Features, windows and drop reasons for reference beats and XQRS detections."""
    reference, detected = [], []
    for rec, record_beats in zip(records, beats, strict=True):
        print(f"features for {rec.db}/{rec.record_id}", flush=True)
        table, windows, reasons = beat_features(record_beats, rec.signal, config)
        reference.append((table, windows, record_beats.assign(reason=reasons), record_beats))
        first = record_beats.iloc[0]
        ids = {c: first[c] for c in DETECTED_ID_COLUMNS if c != "sample"}
        peaks = detect_peaks(rec.signal, rec.fs)
        detections = pd.DataFrame({**ids, "sample": peaks})[DETECTED_ID_COLUMNS]
        table, windows, reasons = beat_features(detections, rec.signal, config)
        detected.append((table, windows, detections.assign(reason=reasons), detections))
    return {"reference": combine(reference), "detected": combine(detected)}


def combine(parts) -> dict:
    return {
        "table": pd.concat([p[0] for p in parts if len(p[0])], ignore_index=True),
        "windows": {
            pipeline: np.concatenate([p[1][pipeline] for p in parts])
            for pipeline in ("offline", "causal")
        },
        "reasons": pd.concat([p[2] for p in parts], ignore_index=True),
        "all_beats": pd.concat([p[3][["record", "sample"]] for p in parts], ignore_index=True),
    }


def member_paths(name: str, config: Config) -> list[tuple[int, int, Path]]:
    """(fold, seed, file) of the 15 members of one v1 or v2 ensemble, in a fixed order."""
    model, _ = ENSEMBLES[name]
    folder = MODELS_DIR / ("cv" if name in V1_ENSEMBLES else "stage2") / name
    suffix = ".txt" if model == "gbm" else ".pt"
    return [
        (fold, seed, folder / f"fold{fold}_seed{seed}{suffix}")
        for fold in range(config.cv.n_folds)
        for seed in config.cv.seeds
    ]


def ensemble_logits(name: str, beat_set: dict, config: Config, cutoffs: dict) -> np.ndarray:
    """Logits of every member of one ensemble on every beat: (members, beats, 4).

    A v2 member's record RR reference is rebuilt with its own cut-off, from every beat (or
    detection) of each record, as in training.
    """
    model, pipeline = ENSEMBLES[name]
    table, windows = beat_set["table"], beat_set["windows"][pipeline]
    rr2_cache = {}
    parts = []
    for _, _, path in member_paths(name, config):
        member_table = table
        if name in V2_ENSEMBLES and cutoffs[name][path.stem] is not None:
            cutoff = cutoffs[name][path.stem]
            if cutoff not in rr2_cache:
                rr2_cache[cutoff] = rr2_column(
                    table, beat_set["all_beats"], config, cutoff, pipeline
                )
            member_table = table.copy()
            member_table[REC_COLUMN[pipeline]] = rr2_cache[cutoff]
        if model == "gbm":
            parts.append(gbm_member_logits(path, pipeline, member_table, config))
        else:
            parts.append(cnn_member_logits(path, pipeline, member_table, windows, config))
    return np.stack(parts)


def registered_hashes(plan_text: str) -> dict[str, str]:
    """Every `path` (SHA-256 `...`) pair written in the Stage 2 plan."""
    return dict(REGISTERED_HASH.findall(plan_text))


def check_stage2_inputs(config: Config, plan_text: str | None) -> tuple[dict, dict]:
    """Check v1 files and temperatures, the v2 freeze record and its members, and (unless
    plan_text is None, in the dry run) the plan's hashes and the SVDB files; return all
    temperatures and the v2 cut-offs."""
    temperatures = check_frozen_files(registered_values(frozen_prereg_text()))
    frozen_path = RESULTS_DIR / "stage2" / "frozen_v2.json"
    if plan_text is not None:
        hashes = registered_hashes(plan_text)
        data_dir = resolve_data_dir(config)
        for relative, path in (
            ("results/stage2/frozen_v2.json", frozen_path),
            (f"data/{MANIFEST_NAME}", data_dir / MANIFEST_NAME),
        ):
            if hashes.get(relative) != sha256_of(path):
                raise RuntimeError(f"{relative} differs from the Stage 2 plan")
        stage2_manifest_entries(data_dir, "svdb")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))["ensembles"]
    cutoffs = {}
    for name, about in frozen.items():
        folder = MODELS_DIR / "stage2" / name
        for file_name, sha in about["sha256"].items():
            if sha256_of(folder / file_name) != sha:
                raise RuntimeError(f"{name}/{file_name} differs from frozen_v2.json")
        temperatures[name] = about["temperature"]
        cutoffs[name] = about["rr_cutoffs"]
    return temperatures, cutoffs


def check_plan_frozen() -> str:
    """The Stage 2 plan text, refused unless it is the frozen one."""
    if FROZEN_PLAN_COMMIT is None:
        raise RuntimeError("the Stage 2 plan is not frozen yet; the SVDB run cannot start")
    frozen = subprocess.run(
        ["git", "show", f"{FROZEN_PLAN_COMMIT}:docs/PREREGISTRATION_STAGE2.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    text = PLAN_PATH.read_text(encoding="utf-8")
    if text.split("\n## Deviations", 1)[0] != frozen.split("\n## Deviations", 1)[0]:
        raise RuntimeError("PREREGISTRATION_STAGE2.md differs from the frozen plan")
    return text


def predict_and_save(sets: dict, config: Config, cutoffs: dict, out_dir: Path) -> dict:
    """Member logits of every ensemble on both beat sets, saved; return the files' SHA-256."""
    hashes = {}
    for set_name, beat_set in sets.items():
        logits = {}
        for name in ENSEMBLES:
            print(f"{set_name}: {name}", flush=True)
            logits[name] = ensemble_logits(name, beat_set, config, cutoffs)
        beat_set["table"].to_parquet(out_dir / f"{set_name}_beats.parquet", index=False)
        beat_set["reasons"].to_parquet(out_dir / f"{set_name}_reasons.parquet", index=False)
        np.savez(out_dir / f"{set_name}_logits.npz", **logits)
        for suffix in ("beats.parquet", "reasons.parquet", "logits.npz"):
            file_name = f"{set_name}_{suffix}"
            hashes[file_name] = sha256_of(out_dir / file_name)
    return hashes


def predicted_frames(out_dir: Path, temperatures: dict, fs: int):
    """Reference beats (non-Q) and detection-matched beats with every ensemble's class."""
    frames = {}
    for set_name, id_columns in (("reference", ID_COLUMNS), ("detected", DETECTED_ID_COLUMNS)):
        table = pd.read_parquet(out_dir / f"{set_name}_beats.parquet")
        frame = table[id_columns].copy()
        with np.load(out_dir / f"{set_name}_logits.npz") as saved:
            for name in ENSEMBLES:
                frame[name] = ensemble_predictions(saved[name], temperatures[name])[1]
        frames[set_name] = frame
    reasons = pd.read_parquet(out_dir / "reference_reasons.parquet")
    detected_reasons = pd.read_parquet(out_dir / "detected_reasons.parquet")
    ref_outcomes, _ = detected_outcomes(reasons, detected_reasons, fs)
    matched = detected_frame_all(ref_outcomes, frames["detected"])
    reference = frames["reference"]
    return reference[reference["aami_class"] != "Q"].reset_index(drop=True), matched


def detected_frame_all(ref_outcomes: pd.DataFrame, det: pd.DataFrame) -> pd.DataFrame:
    """As evaluate.detected_frame, for every ensemble: each scored reference beat gets the
    class of its matched kept detection, or "missed"."""
    scored = ref_outcomes[ref_outcomes["status"] != ""].reset_index(drop=True)
    frame = scored[["record", "sample", "aami_class", "status"]].copy()
    keys = det.set_index(["record", "sample"])
    matched = (scored["status"] == MATCHED).to_numpy()
    index = pd.MultiIndex.from_frame(
        scored.loc[matched, ["record", "detection_sample"]].set_axis(["record", "sample"], axis=1)
    )
    for name in ENSEMBLES:
        pred = np.full(len(scored), MISSED, dtype=object)
        pred[matched] = keys.loc[index, name].to_numpy()
        frame[name] = pred
    return frame


def nsv_macro_f1(cm: np.ndarray) -> float:
    return headline_f1(cm)[1]


def h4_rows(reference: pd.DataFrame, counts: np.ndarray, level: float) -> list[dict]:
    """Paired record-bootstrap differences in N, S, V macro-F1; H4 judged, the rest described."""
    rows = []
    for new, old in COMPARISONS:
        _, new_m = group_matrices(reference["aami_class"], reference[new], reference["record"])
        _, old_m = group_matrices(reference["aami_class"], reference[old], reference["record"])
        point = nsv_macro_f1(new_m.sum(axis=0)) - nsv_macro_f1(old_m.sum(axis=0))
        deltas = paired_differences(new_m, old_m, counts, nsv_macro_f1)
        low, high, undefined = interval(deltas, level)
        row = {
            "new": new,
            "old": old,
            "delta_macro_f1_nsv": point,
            "ci_low": low,
            "ci_high": high,
            "width": high - low,
            "n_undefined": undefined,
        }
        if (new, old) == H4:
            row["decision"] = h4_decision(low, high)
        else:
            row["decision"] = "descriptive"
        rows.append(row)
    return rows


def h4_decision(low: float, high: float) -> str:
    """Supported above zero, contradicted below zero, else inconclusive; too wide: descriptive."""
    if high - low > H4_MAX_WIDTH:
        return "descriptive (interval wider than 0.10)"
    if low > 0:
        return "supported"
    if high < 0:
        return "contradicted"
    return "inconclusive"


def score(out_dir: Path, temperatures: dict, config: Config) -> dict[str, pd.DataFrame]:
    """Every registered table, from the saved predictions only."""
    ev = config.evaluation
    reference, matched = predicted_frames(out_dir, temperatures, config.signal.fs)
    n_records = reference["record"].nunique()
    counts = resample_counts(n_records, ev.bootstrap_resamples, ev.bootstrap_seed)
    rows, per_record = [], []
    for name, (model, pipeline) in ENSEMBLES.items():
        labels = {"ensemble": name, "model": model, "pipeline": pipeline}
        rows.append(
            {
                "set": "reference",
                **labels,
                **set_scores(
                    reference["aami_class"], reference[name], reference["record"], counts,
                    ev.interval_level,
                ),
            }
        )  # fmt: skip
        rows.append(
            {
                "set": "detected",
                **labels,
                **set_scores(
                    matched["aami_class"], matched[name], matched["record"], counts,
                    ev.interval_level, with_missed=True,
                ),
            }
        )  # fmt: skip
        table = per_record_table(reference["aami_class"], reference[name], reference["record"])
        per_record.append(table.assign(**labels))
    return {
        "scores.csv": pd.DataFrame(rows),
        "h4.csv": pd.DataFrame(h4_rows(reference, counts, ev.interval_level)),
        "per_record.csv": pd.concat(per_record, ignore_index=True),
    }


def check_dry_run(sets: dict, out_dir: Path, config: Config) -> dict:
    """Each member reproduces its saved out-of-fold logits on its scored fold's records."""
    table = sets["reference"]["table"]
    position = pd.Series(
        np.arange(len(table)), index=pd.MultiIndex.from_frame(table[["record", "sample"]])
    )
    oof_dir = resolve_data_dir(config) / "processed" / "oof"
    largest = {}
    with np.load(out_dir / "reference_logits.npz") as saved:
        for name in ENSEMBLES:
            model, _ = ENSEMBLES[name]
            oof = pd.read_parquet(oof_dir / f"{name}.parquet")
            oof = oof[oof["record"].isin(table["record"].unique())]
            gap = 0.0
            for member, (fold, seed, _) in enumerate(member_paths(name, config)):
                part = oof[(oof["fold"] == fold) & (oof["seed"] == seed)]
                if not len(part):
                    continue
                rows = position.loc[pd.MultiIndex.from_frame(part[["record", "sample"]])]
                got = saved[name][member][rows.to_numpy()]
                gap = max(gap, float(np.abs(got - part[LOGIT_COLUMNS].to_numpy()).max()))
            limit = 1e-9 if model == "gbm" else CNN_LOGIT_LIMIT
            if gap > limit:
                raise RuntimeError(f"{name}: logits differ from its saved OOF by up to {gap:g}")
            largest[name] = gap
    return largest


def load_records(config: Config, dry_run: bool) -> tuple[list[Record], list[pd.DataFrame]]:
    """SVDB records (ECG1) or, for the dry run, three DS1 records (MLII) with their beats."""
    raw_dir = resolve_data_dir(config) / "raw"
    if not dry_run:
        records = [read_svdb_record(raw_dir, r, config.signal.fs) for r in svdb_records(raw_dir)]
        return records, [beat_table(rec, "SVDB", -1) for rec in records]
    beats = pd.read_parquet(resolve_data_dir(config) / "processed" / "beats.parquet")
    records, tables = [], []
    for record_id in DRY_RUN_RECORDS:
        rec = read_record("mitdb", record_id, raw_dir, config.signal.fs)
        mine = beats[(beats["db"] == "mitdb") & (beats["record"] == record_id)]
        if mine["split"].iloc[0] != "DS1":
            raise RuntimeError("the dry run uses DS1 records only")
        records.append(rec)
        tables.append(mine[ID_COLUMNS].reset_index(drop=True))
    return records, tables


def run_svdb_eval(config: Config, dry_run: bool = False) -> None:
    """The SVDB test (once) or its DS1 dry run; see the module docstring for the order."""
    from ecg.tracking import git_commit, start_run
    from ecg.train import check_environment

    out_dir = output_dir(dry_run)
    if not dry_run and out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"{out_dir} is not empty; the SVDB test runs once")
    plan_text = None if dry_run else check_plan_frozen()
    temperatures, cutoffs = check_stage2_inputs(config, plan_text)
    check_environment(config.cnn.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    with start_run(config, "svdb_dryrun" if dry_run else "svdb_eval") as run:
        records, beats = load_records(config, dry_run)
        sets = build_sets(records, beats, config)
        hashes = predict_and_save(sets, config, cutoffs, out_dir)
        about = {
            "git_commit": git_commit(),
            "frozen_plan_commit": FROZEN_PLAN_COMMIT,
            "mlflow_run_id": run.info.run_id,
            "prediction_sha256": hashes,
        }
        if dry_run:
            about["largest_oof_logit_gap"] = check_dry_run(sets, out_dir, config)
        # Written before any score, so the saved predictions are fixed first.
        run_path = out_dir / "run.json"
        run_path.write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8", newline="\n")
        tables = score(out_dir, temperatures, config)
        for file_name, table in tables.items():
            table = table.assign(mlflow_run_id=run.info.run_id)
            path = out_dir / file_name
            table.to_csv(path, index=False, float_format="%.4f", lineterminator="\n")
        for path in sorted(out_dir.glob("*.csv")) + [run_path]:
            mlflow.log_artifact(str(path))
        if not dry_run:
            (out_dir / DONE).write_text(run.info.run_id + "\n", encoding="utf-8")
    print(tables["h4.csv"].to_string(index=False))
    print(f"MLflow run {run.info.run_id}; outputs in {out_dir}")
