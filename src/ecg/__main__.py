"""Command-line entry point: python -m ecg <stage>."""

import argparse
import json
import math
from numbers import Real
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from ecg.config import MODELS_DIR, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.cv import check_oof_complete, gbm_fit_predict, headline, run_seeds
from ecg.data.beats import assign_folds, class_counts, per_record_counts, record_beats
from ecg.data.download import VERSIONS, download_database, update_manifest
from ecg.data.records import read_record, record_length
from ecg.data.splits import DS1, DS2, parse_incart_patients, split_of, subject_of
from ecg.features import RR_SETS, feature_columns, feature_settings_hash, record_features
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


def cv_run(
    config: Config,
    features: pd.DataFrame,
    make_fit_predict,
    run_name: str,
    params: dict,
    labels: dict,
    oof_name: str,
    results_name: str | None = None,
) -> pd.DataFrame:
    """Grouped CV of one model in one MLflow run; returns the pooled table.

    Saves the OOF predictions; if results_name is given, also writes the pooled and
    per-fold tables to results/.
    """
    with start_run(config, run_name) as run:
        mlflow.log_params(
            {"feature_settings_hash": feature_settings_hash(config), "seeds": config.cv.seeds}
        )
        mlflow.log_params(params)
        oof, pooled, folds = run_seeds(features, config, make_fit_predict)
        check_oof_complete(oof, features, len(config.cv.seeds))
        log_mean_and_sd(pooled)
        for column in ("best_iteration", "best_epoch"):
            if column in oof:
                mlflow.log_metric(f"{column}_median", float(oof[column].median()))

        oof_dir = resolve_data_dir(config) / "processed" / "oof"
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / f"{oof_name}.parquet"
        oof.to_parquet(oof_path, index=False)
        mlflow.log_artifact(str(oof_path))

        labels = {**labels, "mlflow_run_id": run.info.run_id}
        pooled = labelled(pooled, labels)
        if results_name:
            save_table(pooled, f"{results_name}.csv")
            save_table(labelled(folds, labels), f"{results_name}_folds.csv")
    print(f"{run_name}: MLflow run {run.info.run_id}")
    print(headline(pooled))
    return pooled


def model_dir_param(model_dir: Path | None) -> dict:
    """The fold-model folder as an MLflow parameter (relative to the repo)."""
    if model_dir is None:
        return {}
    return {"model_dir": model_dir.relative_to(MODELS_DIR.parent).as_posix()}


def gbm_cv_run(
    config: Config,
    features: pd.DataFrame,
    rr_set: str,
    pipeline: str,
    run_name: str,
    labels: dict,
    oof_name: str,
    results_name: str | None = None,
    model_dir: Path | None = None,
) -> pd.DataFrame:
    """Grouped CV of the GBM on one RR set plus one pipeline's morphology."""
    columns = feature_columns(rr_set, config.morphology, pipeline)
    params = {
        "model": "gbm",
        "rr_set": rr_set,
        "morphology_pipeline": pipeline,
        "n_features": len(columns),
        **{f"gbm_{k}": v for k, v in config.gbm.model_dump().items()},
        **model_dir_param(model_dir),
    }

    def make_fit_predict(data):
        return gbm_fit_predict(data, columns, config, model_dir)

    labels = {**labels, "n_features": len(columns)}
    return cv_run(
        config, features, make_fit_predict, run_name, params, labels, oof_name, results_name
    )


def cnn_cv_run(
    config: Config,
    features: pd.DataFrame,
    pipeline: str,
    run_name: str,
    labels: dict,
    oof_name: str,
    results_name: str,
    model_dir: Path | None = None,
) -> pd.DataFrame:
    """Grouped CV of the CNN on one pipeline's windows and RR features."""
    # torch is imported here so the data and GBM stages start without it.
    from ecg.models.cnn import BeatCNN, parameter_count
    from ecg.train import cnn_fit_predict

    rr_columns = RR_SETS[pipeline]
    windows = load_windows(config, features, pipeline)
    scored_windows = windows[(features["aami_class"] != "Q").to_numpy()]
    n_params = parameter_count(BeatCNN(len(rr_columns), config.cnn.dropout))
    params = {
        "model": "cnn",
        "pipeline": pipeline,
        "n_params": n_params,
        **{f"cnn_{k}": v for k, v in config.cnn.model_dump().items()},
        **model_dir_param(model_dir),
    }

    def make_fit_predict(data):
        return cnn_fit_predict(data, scored_windows, rr_columns, config, model_dir)

    labels = {**labels, "n_params": n_params}
    return cv_run(
        config, features, make_fit_predict, run_name, params, labels, oof_name, results_name
    )


CV_LABEL = "DS1 5-fold grouped CV, pooled out-of-fold"
SUMMARY_COLUMNS = ["macro_f1", "macro_f1_nsv", "S_se", "S_ppv", "V_se", "V_ppv"]


def run_cv(model: str, pipeline: str, augment: bool = True) -> None:
    """DS1 grouped CV for one model and pipeline; saves the OOF predictions and fold models.

    --no-augment (CNN only) is the augmentation ablation: its fold models are not saved.
    """
    config = load_config()
    name = f"{model}_{pipeline}"
    labels = {"evaluation": CV_LABEL, "model": model, "pipeline": pipeline}
    features = load_features(config)
    if model == "gbm":
        if not augment:
            raise ValueError("--no-augment applies to the CNN only")
        pooled = gbm_cv_run(
            config,
            features,
            rr_set=pipeline,
            pipeline=pipeline,
            run_name=f"cv_{name}",
            labels=labels,
            oof_name=name,
            results_name=f"cv_{name}",
            model_dir=MODELS_DIR / "cv" / name,
        )
    else:
        model_dir = MODELS_DIR / "cv" / name
        if not augment:
            config = config.model_copy(
                update={"cnn": config.cnn.model_copy(update={"augment": False})}
            )
            name, model_dir = f"{name}_noaug", None
        labels["augment"] = config.cnn.augment
        pooled = cnn_cv_run(
            config,
            features,
            pipeline,
            run_name=f"cv_{name}",
            labels=labels,
            oof_name=name,
            results_name=f"cv_{name}",
            model_dir=model_dir,
        )
    print(pooled.loc[["mean", "sd"], SUMMARY_COLUMNS])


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
        run_name = f"rr_ablation_{rr_set}"
        oof_name = f"gbm_rr_{rr_set}"
        tables.append(gbm_cv_run(config, features, rr_set, "offline", run_name, labels, oof_name))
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
    cv.add_argument("--model", choices=["gbm", "cnn"], required=True)
    cv.add_argument("--pipeline", choices=PIPELINES, required=True)
    cv.add_argument(
        "--no-augment", action="store_true", help="CNN augmentation ablation (offline, DS1)"
    )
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
        run_cv(args.model, args.pipeline, augment=not args.no_augment)
    elif args.stage == "leaky":
        run_leaky_stage(args.model)
    elif args.stage == "rr-ablation":
        run_rr_ablation(args.model)


if __name__ == "__main__":
    main()
