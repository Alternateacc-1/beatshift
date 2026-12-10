"""Command-line entry point: python -m ecg <stage>."""

import argparse
import json
import math
from numbers import Real

import mlflow
import numpy as np
import pandas as pd

from ecg.config import RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.cv import check_oof_complete, headline, run_seeds
from ecg.data.beats import assign_folds, class_counts, per_record_counts, record_beats
from ecg.data.download import VERSIONS, download_database, update_manifest
from ecg.data.records import read_record, record_length
from ecg.data.splits import DS1, DS2, parse_incart_patients, split_of, subject_of
from ecg.features import feature_columns, feature_settings_hash, record_features
from ecg.leaky import LABEL as LEAKY_LABEL
from ecg.leaky import run_leaky
from ecg.preprocess import (
    PIPELINES,
    bandpass,
    edge_drop_counts,
    edge_drop_reasons,
    snap_peaks,
    snap_radius,
    snap_shift_summary,
)
from ecg.tracking import check_manifest, start_run


def run_download(db: str) -> None:
    """Download and verify one PhysioNet database."""
    data_dir = resolve_data_dir(load_config())
    verified = download_database(db, data_dir / "raw")
    manifest_hash = update_manifest(verified, data_dir / "manifest.json")
    print(f"{db}: {len(verified)} files verified, manifest hash {manifest_hash}")


def run_build_beats() -> None:
    """Build the beat table, the DS1 folds and the class-count tables."""
    config = load_config()
    data_dir = resolve_data_dir(config)
    raw_dir = data_dir / "raw"
    fs = config.signal.fs

    frames = [
        record_beats(read_record("mitdb", r, raw_dir, fs), subject_of(r), split_of(r))
        for r in DS1 + DS2
    ]
    patients_file = raw_dir / "incartdb" / "files-patients-diagnoses.txt"
    incart_patients = parse_incart_patients(patients_file.read_text(encoding="utf-8"))
    for record_id, patient in sorted(incart_patients.items()):
        rec = read_record("incartdb", record_id, raw_dir, fs)
        frames.append(record_beats(rec, patient, "INCART"))
    table = pd.concat(frames, ignore_index=True)
    table, folds = assign_folds(table, config.cv.n_folds, config.cv.fold_seed)

    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    table.to_parquet(processed / "beats.parquet", index=False)

    counts = class_counts(table)
    RESULTS_DIR.mkdir(exist_ok=True)
    folds_text = json.dumps(folds, indent=1) + "\n"
    (RESULTS_DIR / "folds.json").write_text(folds_text, encoding="utf-8", newline="\n")
    counts.to_csv(RESULTS_DIR / "class_counts.csv", lineterminator="\n")
    per_record_counts(table).to_csv(RESULTS_DIR / "class_counts_by_record.csv", lineterminator="\n")
    print(counts)


def load_beats(data_dir) -> pd.DataFrame:
    """Read the beat table built by build-beats."""
    return pd.read_parquet(data_dir / "processed" / "beats.parquet")


def run_preprocess_report() -> None:
    """Write edge-drop counts (all splits, labels and lengths only) and DS1 snap shifts."""
    config = load_config()
    cfg = config.signal
    data_dir = resolve_data_dir(config)
    raw_dir = data_dir / "raw"
    table = load_beats(data_dir)

    with start_run(config, "preprocess_report") as run:
        # Record lengths come from the headers, so no DS2 or INCART signal is read.
        keys = table[["db", "record"]].drop_duplicates().itertuples(index=False)
        lengths = {(db, rec): record_length(db, rec, raw_dir, cfg.fs) for db, rec in keys}
        drops = edge_drop_counts(table, lengths, cfg, config.causal)
        drops.to_csv(RESULTS_DIR / "edge_drops.csv", lineterminator="\n")
        mlflow.log_artifact(str(RESULTS_DIR / "edge_drops.csv"))
        print(drops)

        shifts = []
        for record_id in DS1:
            rec = read_record("mitdb", record_id, raw_dir, cfg.fs)
            beats = table[(table["db"] == "mitdb") & (table["record"] == record_id)]
            if not np.array_equal(beats["sample"].to_numpy(), rec.beat_samples):
                raise ValueError(f"beat table is out of date for record {record_id}")
            reasons = edge_drop_reasons(rec.beat_samples, len(rec.signal), cfg, config.causal)
            keep = reasons == "kept"
            for pipeline in PIPELINES:
                filtered = bandpass(rec.signal, cfg, pipeline)
                snapped, on_boundary = snap_peaks(
                    filtered, rec.beat_samples[keep], snap_radius(cfg)
                )
                shifts.append(
                    pd.DataFrame(
                        {
                            "pipeline": pipeline,
                            "aami_class": beats["aami_class"].to_numpy()[keep],
                            "shift": snapped - rec.beat_samples[keep],
                            "on_boundary": on_boundary,
                        }
                    )
                )
        summary = snap_shift_summary(pd.concat(shifts, ignore_index=True), cfg.fs)
        summary.to_csv(RESULTS_DIR / "snap_shifts_ds1.csv", lineterminator="\n")
        mlflow.log_artifact(str(RESULTS_DIR / "snap_shifts_ds1.csv"))
    print(summary)
    print(f"preprocess_report: MLflow run {run.info.run_id}")


def features_paths(config: Config):
    """The DS1 feature table and the JSON file recording what it was built from."""
    processed = resolve_data_dir(config) / "processed"
    return processed / "features_ds1.parquet", processed / "features_ds1.json"


def windows_path(config: Config, pipeline: str):
    """The DS1 beat windows of one pipeline, row-aligned with the feature table."""
    return resolve_data_dir(config) / "processed" / f"windows_ds1_{pipeline}.npy"


def feature_provenance(config: Config) -> dict:
    """Data manifest hash and feature-settings hash for the current data and config."""
    return {
        "manifest_hash": check_manifest(config),
        "feature_settings_hash": feature_settings_hash(config),
    }


def run_features() -> None:
    """Build RR and morphology features for DS1 beats only (DS2 and INCART stay untouched)."""
    config = load_config()
    provenance = feature_provenance(config)
    data_dir = resolve_data_dir(config)
    raw_dir = data_dir / "raw"
    table = load_beats(data_dir)

    frames = []
    windows = {pipeline: [] for pipeline in PIPELINES}
    for record_id in DS1:
        # Every beat of the record, Q included, so RR sees the true neighbours.
        beats = table[(table["db"] == "mitdb") & (table["record"] == record_id)]
        rec = read_record("mitdb", record_id, raw_dir, config.signal.fs)
        record_table, record_windows = record_features(beats.reset_index(drop=True), rec, config)
        frames.append(record_table)
        for pipeline in PIPELINES:
            windows[pipeline].append(record_windows[pipeline])
    features = pd.concat(frames, ignore_index=True)
    if (features["split"] != "DS1").any():
        raise ValueError("feature table must contain DS1 beats only")

    path, provenance_path = features_paths(config)
    features.to_parquet(path, index=False)
    for pipeline in PIPELINES:
        np.save(windows_path(config, pipeline), np.concatenate(windows[pipeline]))
    provenance_text = json.dumps({**provenance, "n_beats": len(features)}, indent=1) + "\n"
    provenance_path.write_text(provenance_text, encoding="utf-8", newline="\n")
    print(f"{len(features)} DS1 beats, {features.shape[1]} columns -> {path}, plus windows")
    print(features["aami_class"].value_counts().reindex(["N", "S", "V", "F", "Q"]))


def load_features(config: Config) -> pd.DataFrame:
    """Read the DS1 feature table, refusing it if the data or feature settings have changed."""
    path, provenance_path = features_paths(config)
    built_with = json.loads(provenance_path.read_text(encoding="utf-8"))
    current = feature_provenance(config)
    for key, value in current.items():
        if built_with.get(key) != value:
            raise ValueError(
                f"features were built with {key} {built_with.get(key)}, current is {value}; "
                "rerun: python -m ecg features"
            )
    features = pd.read_parquet(path)
    if len(features) != built_with["n_beats"] or set(features["split"]) != {"DS1"}:
        raise ValueError("feature table must contain DS1 beats only")
    return features


def load_windows(config: Config, features: pd.DataFrame, pipeline: str) -> np.ndarray:
    """Read one pipeline's DS1 windows, checking they match the loaded feature table."""
    windows = np.load(windows_path(config, pipeline))
    if len(windows) != len(features):
        raise ValueError("windows do not match the feature table; rerun: python -m ecg features")
    return windows


def log_mean_and_sd(scores: pd.DataFrame) -> None:
    """Log the mean and SD rows of a score table as MLflow metrics."""
    metrics = {}
    for row in ("mean", "sd"):
        for column, value in scores.loc[row].items():
            # Label columns are strings; undefined scores are NaN. Neither is logged.
            if isinstance(value, Real) and math.isfinite(value):
                metrics[f"{column}_{row}"] = float(value)
    mlflow.log_metrics(metrics)


def labelled(table: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """Copy of a score table with label columns in front."""
    table = table.copy()
    for i, (key, value) in enumerate(labels.items()):
        table.insert(i, key, value)
    return table


def save_table(table: pd.DataFrame, name: str) -> None:
    """Write a table to results/ and log it to the active MLflow run."""
    path = RESULTS_DIR / name
    table.to_csv(path, float_format="%.4f", lineterminator="\n")
    mlflow.log_artifact(str(path))


def gbm_cv_run(
    config: Config,
    features: pd.DataFrame,
    rr_set: str,
    run_name: str,
    labels: dict,
    results_name: str | None,
) -> pd.DataFrame:
    """Grouped CV of the GBM with one RR set, in one MLflow run; returns the pooled table.

    If results_name is given, the pooled and per-fold tables are written to results/.
    """
    columns = feature_columns(rr_set, config.morphology)
    with start_run(config, run_name) as run:
        mlflow.log_params(
            {
                "model": "gbm",
                "rr_set": rr_set,
                "feature_settings_hash": feature_settings_hash(config),
                "n_features": len(columns),
                "seeds": config.cv.seeds,
                **{f"gbm_{k}": v for k, v in config.gbm.model_dump().items()},
            }
        )
        oof, pooled, folds = run_seeds(features, columns, config)
        check_oof_complete(oof, features, len(config.cv.seeds))
        log_mean_and_sd(pooled)
        mlflow.log_metric("best_iteration_median", float(oof["best_iteration"].median()))

        oof_dir = resolve_data_dir(config) / "processed" / "oof"
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / f"gbm_{rr_set}.parquet"
        oof.to_parquet(oof_path, index=False)
        mlflow.log_artifact(str(oof_path))

        labels = {**labels, "n_features": len(columns), "mlflow_run_id": run.info.run_id}
        pooled = labelled(pooled, labels)
        if results_name:
            save_table(pooled, f"{results_name}.csv")
            save_table(labelled(folds, labels), f"{results_name}_folds.csv")
    print(f"{run_name}: {len(columns)} features, MLflow run {run.info.run_id}")
    print(headline(pooled))
    return pooled


def run_cv(model: str) -> None:
    """DS1 grouped CV for the headline GBM (offline RR set)."""
    config = load_config()
    labels = {
        "evaluation": "DS1 5-fold grouped CV, pooled out-of-fold",
        "model": model,
        "rr_features": "offline",
    }
    pooled = gbm_cv_run(config, load_features(config), "offline", "cv_gbm", labels, "cv_gbm")
    print(
        pooled.loc[["mean", "sd"], ["macro_f1", "macro_f1_nsv", "S_se", "S_ppv", "V_se", "V_ppv"]]
    )


def run_leaky_stage(model: str) -> None:
    """The deliberately wrong random beat-level split of DS1, for contrast with grouped CV."""
    config = load_config()
    columns = feature_columns("offline", config.morphology)
    with start_run(config, "leaky_gbm") as run:
        mlflow.log_params(
            {
                "model": model,
                "rr_set": "offline",
                "feature_settings_hash": feature_settings_hash(config),
                "n_features": len(columns),
                "seeds": config.cv.seeds,
                "evaluation": LEAKY_LABEL,
                **{f"leaky_{k}": v for k, v in config.leaky.model_dump().items()},
                **{f"gbm_{k}": v for k, v in config.gbm.model_dump().items()},
            }
        )
        table = run_leaky(load_features(config), columns, config)
        log_mean_and_sd(table)
        labels = {
            "evaluation": LEAKY_LABEL,
            "model": model,
            "rr_features": "offline",
            "n_features": len(columns),
            "mlflow_run_id": run.info.run_id,
        }
        save_table(labelled(table, labels), "leaky.csv")
    print(f"leaky_gbm: MLflow run {run.info.run_id}")
    print(table.loc[["mean", "sd"], ["macro_f1", "macro_f1_nsv", "S_se", "S_ppv", "V_se", "F_f1"]])


ABLATION_LABEL = "RR-only ablation (morphology fixed, offline windows)"


def run_rr_ablation(model: str) -> None:
    """DS1 grouped CV with no RR, offline RR and causal RR features; exploration, not a claim."""
    config = load_config()
    features = load_features(config)
    tables = []
    for rr_set in ("none", "offline", "causal"):
        labels = {"evaluation": ABLATION_LABEL, "model": model, "rr_features": rr_set}
        tables.append(gbm_cv_run(config, features, rr_set, f"rr_ablation_{rr_set}", labels, None))
    table = pd.concat(tables)
    with start_run(config, "rr_ablation_summary"):
        run_ids = table.loc["mean"].set_index("rr_features")["mlflow_run_id"]
        mlflow.log_params({f"run_{rr_set}": run_id for rr_set, run_id in run_ids.items()})
        save_table(table, "rr_ablation.csv")
    summary = table.loc[["mean", "sd"]].set_index("rr_features", append=True)
    print(summary[["mlflow_run_id", "macro_f1", "macro_f1_nsv", "S_se", "S_ppv", "V_se", "V_ppv"]])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ecg")
    stages = parser.add_subparsers(dest="stage", required=True)
    download = stages.add_parser("download", help="download and verify a PhysioNet database")
    download.add_argument("db", choices=sorted(VERSIONS))
    stages.add_parser("build-beats", help="build the beat table, folds and class counts")
    stages.add_parser(
        "preprocess-report", help="count edge-dropped beats and summarise DS1 peak snapping"
    )
    stages.add_parser("features", help="build RR and morphology features for DS1")
    cv = stages.add_parser("cv", help="DS1 5-fold grouped cross-validation")
    cv.add_argument("--model", choices=["gbm"], required=True)
    leaky = stages.add_parser("leaky", help="deliberately wrong random beat split of DS1")
    leaky.add_argument("--model", choices=["gbm"], required=True)
    ablation = stages.add_parser("rr-ablation", help="DS1 CV with no, offline and causal RR")
    ablation.add_argument("--model", choices=["gbm"], required=True)
    args = parser.parse_args(argv)

    if args.stage == "download":
        run_download(args.db)
    elif args.stage == "build-beats":
        run_build_beats()
    elif args.stage == "preprocess-report":
        run_preprocess_report()
    elif args.stage == "features":
        run_features()
    elif args.stage == "cv":
        run_cv(args.model)
    elif args.stage == "leaky":
        run_leaky_stage(args.model)
    elif args.stage == "rr-ablation":
        run_rr_ablation(args.model)


if __name__ == "__main__":
    main()
