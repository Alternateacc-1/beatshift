"""Command-line entry point: python -m ecg <stage>."""

import argparse
import json
import math
from numbers import Real
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from scipy.special import softmax

from ecg import uncertainty
from ecg.bootstrap import group_confusions, paired_differences, percentile_interval, resample_counts
from ecg.calibrate import (
    BEAT_KEYS,
    ece,
    fit_temperature,
    nll,
    reliability_table,
    seed_averaged_predictions,
)
from ecg.config import (
    MODELS_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    Config,
    config_hash,
    load_config,
    resolve_data_dir,
)
from ecg.conformal import (
    class_index,
    class_thresholds,
    marginal_threshold,
    prediction_sets,
    set_summary,
)
from ecg.cv import (
    LOGIT_COLUMNS,
    PROB_COLUMNS,
    check_oof_complete,
    gbm_fit_predict,
    headline,
    run_seeds,
    scored_beats,
    scored_windows,
)
from ecg.data.beats import assign_folds, class_counts, per_record_counts, record_beats
from ecg.data.download import VERSIONS, download_database, sha256_of, update_manifest
from ecg.data.records import read_record, record_length
from ecg.data.splits import DS1, DS2, parse_incart_patients, split_of, subject_of
from ecg.eval_features import beat_features
from ecg.features import RR_SETS, feature_columns, feature_settings_hash, record_features
from ecg.final_eval import run_final_eval
from ecg.final_report import run_final_report
from ecg.leaky import LABEL as LEAKY_LABEL
from ecg.leaky import run_leaky
from ecg.metrics import confusion_matrix, macro_f1
from ecg.models.gbm import CLASS_NAMES, encode
from ecg.ood import (
    beat_signals,
    fit_bands,
    leave_one_record_out_shares,
    record_shares,
    record_threshold,
)
from ecg.ood_windows import loro_out_of_range, run_shares, summarise
from ecg.plots import reliability_figure
from ecg.preprocess import (
    PIPELINES,
    bandpass,
    central_crop,
    edge_drop_counts,
    edge_drop_reasons,
    snap_peaks,
    snap_radius,
    snap_shift_summary,
)
from ecg.rpeaks import detect_peaks
from ecg.tracking import check_manifest, git_commit, start_run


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
    counts.to_csv(results_path("dataset/class_counts.csv"), lineterminator="\n")
    by_record = per_record_counts(table)
    by_record.to_csv(results_path("dataset/class_counts_by_record.csv"), lineterminator="\n")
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
        drops_path = results_path("dataset/edge_drops.csv")
        drops.to_csv(drops_path, lineterminator="\n")
        mlflow.log_artifact(str(drops_path))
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
        shifts_path = results_path("dataset/snap_shifts_ds1.csv")
        summary.to_csv(shifts_path, lineterminator="\n")
        mlflow.log_artifact(str(shifts_path))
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
        provenance[f"windows_{pipeline}_sha256"] = sha256_of(windows_path(config, pipeline))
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
    path = windows_path(config, pipeline)
    _, provenance_path = features_paths(config)
    built_with = json.loads(provenance_path.read_text(encoding="utf-8"))
    if sha256_of(path) != built_with.get(f"windows_{pipeline}_sha256"):
        raise ValueError(f"{path.name} is not the file built with the features; rerun features")
    windows = np.load(path)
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


def results_path(name: str) -> Path:
    """Path of a file under results/ (name may include a subfolder), creating the folder."""
    path = RESULTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_table(table: pd.DataFrame, name: str) -> None:
    """Write a table to results/ and log it to the active MLflow run."""
    path = results_path(name)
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
            save_table(pooled, f"cv/{results_name}.csv")
            save_table(labelled(folds, labels), f"cv/{results_name}_folds.csv")
    print(f"{run_name}: MLflow run {run.info.run_id}")
    print(headline(pooled))
    return pooled


def model_provenance(config: Config, pipeline: str) -> dict:
    """What a saved fold model was trained on, stored with it."""
    return {
        "pipeline": pipeline,
        "feature_settings_hash": feature_settings_hash(config),
        "config_hash": config_hash(config),
        "git_commit": git_commit(),
    }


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

    provenance = model_provenance(config, pipeline)

    def make_fit_predict(data):
        return gbm_fit_predict(data, columns, config, model_dir, provenance)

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
    windows = scored_windows(features, windows)
    provenance = model_provenance(config, pipeline)
    n_params = parameter_count(BeatCNN(len(rr_columns), config.cnn.dropout))
    params = {
        "model": "cnn",
        "pipeline": pipeline,
        "n_params": n_params,
        **{f"cnn_{k}": v for k, v in config.cnn.model_dump().items()},
        **model_dir_param(model_dir),
    }

    def make_fit_predict(data):
        return cnn_fit_predict(data, windows, rr_columns, config, model_dir, provenance)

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
        save_table(labelled(table, labels), "development/leaky.csv")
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
        save_table(table, "development/rr_ablation.csv")
    summary = table.loc[["mean", "sd"]].set_index("rr_features", append=True)
    print(summary[["mlflow_run_id", "macro_f1", "macro_f1_nsv", "S_se", "S_ppv", "V_se", "V_ppv"]])


VARIANTS = [("gbm", "offline"), ("gbm", "causal"), ("cnn", "offline"), ("cnn", "causal")]
CALIBRATION_LABEL = "DS1 out-of-fold, in-sample (T fitted on these same predictions)"
TEMPERATURES_PATH = RESULTS_DIR / "temperatures.json"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"


def load_oof(config: Config, name: str) -> pd.DataFrame:
    """Out-of-fold predictions saved by a cv run (one row per beat and seed)."""
    return pd.read_parquet(resolve_data_dir(config) / "processed" / "oof" / f"{name}.parquet")


def run_calibrate(config: Config | None = None) -> None:
    """Fit one temperature per model and pipeline on the pooled single-model DS1 OOF logits."""
    config = config or load_config()
    bins = config.evaluation.ece_bins
    rows, panels, temperatures = [], {}, {}
    with start_run(config, "calibrate") as run:
        mlflow.log_params({"ece_bins": bins, "evaluation": CALIBRATION_LABEL})
        for model, pipeline in VARIANTS:
            name = f"{model}_{pipeline}"
            oof = load_oof(config, name)
            logits = oof[LOGIT_COLUMNS].to_numpy()
            y = encode(oof["aami_class"])
            temperature = fit_temperature(logits, y)
            before = softmax(logits, axis=1)
            after = softmax(logits / temperature, axis=1)
            temperatures[name] = temperature
            rows.append(
                {
                    "model": model,
                    "pipeline": pipeline,
                    "evaluation": CALIBRATION_LABEL,
                    "n_predictions": len(oof),
                    "temperature": temperature,
                    "nll_before": nll(logits, y),
                    "nll_after": nll(logits, y, temperature),
                    "ece_before": ece(before, y, bins),
                    "ece_after": ece(after, y, bins),
                }
            )
            panels[f"{model}, {pipeline}"] = {
                "before (T = 1)": reliability_table(before, y, bins),
                f"after (T = {temperature:.2f})": reliability_table(after, y, bins),
            }
        table = pd.DataFrame(rows).set_index(["model", "pipeline"])
        table["mlflow_run_id"] = run.info.run_id
        save_table(table, "development/calibration.csv")
        # Full precision: these are the temperatures the frozen ensembles use.
        text = json.dumps(temperatures, indent=1) + "\n"
        TEMPERATURES_PATH.write_text(text, encoding="utf-8", newline="\n")
        mlflow.log_artifact(str(TEMPERATURES_PATH))
        mlflow.log_metrics({f"temperature_{k}": v for k, v in temperatures.items()})

        figure = FIGURES_DIR / "reliability_ds1.png"
        title = f"Reliability, {CALIBRATION_LABEL}; {bins} confidence bins"
        reliability_figure(panels, title, figure)
        mlflow.log_artifact(str(figure))
    print(table.drop(columns=["evaluation", "mlflow_run_id"]).round(4))
    print(f"calibrate: MLflow run {run.info.run_id}")


CONFORMAL_LABEL = "DS1 out-of-fold, in-sample (thresholds fitted on these same predictions)"
CONFORMAL_METHODS = {"mondrian": class_thresholds, "marginal": marginal_threshold}


def run_conformal(config: Config | None = None) -> None:
    """Fit LAC conformal thresholds for the CNN ensembles on DS1 OOF and describe their sets."""
    config = config or load_config()
    alpha = config.conformal.alpha
    temperatures = json.loads(TEMPERATURES_PATH.read_text(encoding="utf-8"))
    rows, thresholds = [], {}
    with start_run(config, "conformal") as run:
        mlflow.log_params({"alpha": alpha, "evaluation": CONFORMAL_LABEL})
        for pipeline in ("causal", "offline"):
            name = f"cnn_{pipeline}"
            scaled = seed_averaged_predictions(load_oof(config, name), temperatures[name])
            proba = scaled[PROB_COLUMNS].to_numpy()
            y = class_index(scaled["aami_class"])
            thresholds[name] = {}
            for method, fit in CONFORMAL_METHODS.items():
                q = fit(proba, y, alpha)
                thresholds[name][method] = dict(zip(CLASS_NAMES, q.tolist(), strict=True))
                row = {"model": "cnn", "pipeline": pipeline, "method": method, "alpha": alpha}
                row |= {f"threshold_{c}": v for c, v in zip(CLASS_NAMES, q, strict=True)}
                row |= set_summary(prediction_sets(proba, q), y)
                row["evaluation"] = CONFORMAL_LABEL
                rows.append(row)
        table = pd.DataFrame(rows).set_index(["model", "pipeline", "method"])
        table["mlflow_run_id"] = run.info.run_id
        save_table(table, "conformal_ds1.csv")
        path = RESULTS_DIR / "conformal_thresholds.json"
        path.write_text(json.dumps(thresholds, indent=1) + "\n", encoding="utf-8", newline="\n")
        mlflow.log_artifact(str(path))
    print(table.drop(columns=["evaluation", "mlflow_run_id"]).T.round(4))
    print(f"conformal: MLflow run {run.info.run_id}")


def run_ood(config: Config | None = None) -> None:
    """Fit the OOD bands on all DS1 beats and X from leave-one-record-out shares."""
    config = config or load_config()
    ood, sig = config.ood, config.signal
    features = load_features(config)
    central = central_crop(load_windows(config, features, "causal"), sig.shift_margin)
    # Same rounding as the morphology features' QRS search range.
    half_width = round(config.morphology.qrs_half_width_ms * sig.fs / 1000)
    signals = beat_signals(features, central, sig.window_before, half_width)
    records = features["record"].astype(str)
    with start_run(config, "ood") as run:
        mlflow.log_params({**ood.model_dump(), "qrs_half_width_samples": half_width})
        bands = fit_bands(signals, ood.lower_percentile, ood.upper_percentile)
        loro = leave_one_record_out_shares(
            signals, records, ood.lower_percentile, ood.upper_percentile
        )
        x = record_threshold(loro, ood.record_percentile)
        table = pd.DataFrame(
            {
                "n_beats": records.value_counts().sort_index(),
                "share_out_of_range_loro": loro,
                "flagged": loro > x,
                "share_out_of_range_in_sample": record_shares(signals, records, bands),
            }
        )
        table.index.name = "record"
        table["mlflow_run_id"] = run.info.run_id
        save_table(table, "ood_ds1_records.csv")
        fitted = {
            "evaluation": "DS1 only: bands from all DS1 beats, X from leave-one-record-out shares",
            "bands": bands.to_dict(orient="index"),
            "record_threshold_x": x,
            "n_records": len(loro),
            "n_beats": len(signals),
        }
        path = RESULTS_DIR / "ood_bands.json"
        path.write_text(json.dumps(fitted, indent=1) + "\n", encoding="utf-8", newline="\n")
        mlflow.log_artifact(str(path))
        mlflow.log_metrics({"record_threshold_x": x, "ds1_flag_rate": float((loro > x).mean())})
    print(bands)
    print(table.drop(columns="mlflow_run_id").round(4))
    flagged = int((loro > x).sum())
    print(f"X = {x:.4f}; DS1 records flagged (leave-one-record-out): {flagged} of {len(loro)}")
    print(f"ood: MLflow run {run.info.run_id}")


DS1_CHECK_COLUMNS = [
    "n_beats",
    "coverage",
    "coverage_N",
    "coverage_S",
    "coverage_V",
    "coverage_F",
    "mean_set_size",
    "share_empty",
    "share_singleton",
    "share_multi",
]


def run_uncertainty_ds1_check(config: Config | None = None) -> None:
    """Run the phase 7 table functions on DS1 and compare them with the frozen DS1 files."""
    config = config or load_config()
    ev, ood, sig = config.evaluation, config.ood, config.signal
    temperatures = json.loads(TEMPERATURES_PATH.read_text(encoding="utf-8"))
    thresholds = json.loads((RESULTS_DIR / "conformal_thresholds.json").read_text(encoding="utf-8"))
    frozen_sets = pd.read_csv(RESULTS_DIR / "conformal_ds1.csv", dtype=str)
    checks = []

    def check(what: str, frozen, reproduced) -> None:
        checks.append({"quantity": what, "frozen": frozen, "reproduced": reproduced})

    for pipeline in ("causal", "offline"):
        name = f"cnn_{pipeline}"
        scaled = seed_averaged_predictions(load_oof(config, name), temperatures[name])
        proba = scaled[PROB_COLUMNS].to_numpy()
        y = class_index(scaled["aami_class"])
        for method, fit in CONFORMAL_METHODS.items():
            refit = dict(
                zip(CLASS_NAMES, fit(proba, y, config.conformal.alpha).tolist(), strict=True)
            )
            check(f"{name} {method} thresholds", thresholds[name][method], refit)
        groups = scaled["record"].to_numpy()
        counts = resample_counts(len(np.unique(groups)), 10, ev.bootstrap_seed)
        rows, _ = uncertainty.conformal_rows(
            proba, y, groups, counts, thresholds[name], ev.interval_level
        )
        for row in rows:
            frozen = frozen_sets[
                (frozen_sets["pipeline"] == pipeline) & (frozen_sets["method"] == row["method"])
            ].iloc[0]
            for column in DS1_CHECK_COLUMNS:
                value = row[column]
                text = str(int(value)) if column == "n_beats" else f"{value:.4f}"
                check(f"{name} {row['method']} {column}", frozen[column], text)
            q = np.array([thresholds[name][row["method"]][c] for c in CLASS_NAMES])
            old = set_summary(prediction_sets(proba, q), y)
            gap = max(abs(old[c] - row[c]) for c in DS1_CHECK_COLUMNS)
            check(f"{name} {row['method']} largest gap to set_summary", "<= 1e-12", gap <= 1e-12)

    features = load_features(config)
    central = central_crop(load_windows(config, features, "causal"), sig.shift_margin)
    half_width = round(config.morphology.qrs_half_width_ms * sig.fs / 1000)
    signals = beat_signals(features, central, sig.window_before, half_width)
    fitted = json.loads((RESULTS_DIR / "ood_bands.json").read_text(encoding="utf-8"))
    bands, x = uncertainty.bands_and_threshold(fitted)
    refit = fit_bands(signals, ood.lower_percentile, ood.upper_percentile)
    check("ood bands", fitted["bands"], refit.to_dict(orient="index"))
    records = features["record"].astype(str)
    loro = leave_one_record_out_shares(signals, records, ood.lower_percentile, ood.upper_percentile)
    check("ood record threshold x", x, record_threshold(loro, ood.record_percentile))
    table = pd.concat(
        [features[["record", "subject"]].astype(str).reset_index(drop=True), signals], axis=1
    )
    reproduced = uncertainty.ood_records(table, bands, x).set_index("record")
    frozen_records = pd.read_csv(RESULTS_DIR / "ood_ds1_records.csv", dtype=str).set_index("record")
    for record, row in frozen_records.iterrows():
        share = reproduced.loc[record, "share_out_of_range"]
        check(
            f"ood record {record} in-sample share",
            row["share_out_of_range_in_sample"],
            f"{share:.4f}",
        )
        check(f"ood record {record} flagged", row["flagged"], str(bool(loro[record] > x)))

    result = pd.DataFrame(checks)
    result["match"] = [
        (f == r) if not isinstance(r, bool) else r
        for f, r in zip(result["frozen"], result["reproduced"], strict=True)
    ]
    uncertainty.OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = uncertainty.OUT_DIR / "ds1_check.csv"
    with start_run(config, "uncertainty-ds1-check") as run:
        mlflow.set_tag("evaluation", "DS1 only")
        result.assign(mlflow_run_id=run.info.run_id).to_csv(path, index=False, lineterminator="\n")
        mlflow.log_artifact(str(path))
        mlflow.log_metric("n_mismatches", int((~result["match"]).sum()))
    print(result[~result["match"]].to_string() if not result["match"].all() else "all match")
    print(
        f"{int(result['match'].sum())} of {len(result)} checks match; MLflow run {run.info.run_id}"
    )
    if not result["match"].all():
        raise SystemExit("the DS1 check does not reproduce the frozen DS1 tables")


OOD_WINDOW_LABEL = (
    "DS1 only: runs of 100 consecutive beats, each beat against leave-one-record-out bands"
)


def ds1_detected_signals(config: Config) -> tuple[pd.DataFrame, pd.Series]:
    """OOD signals of the beats XQRS finds in every DS1 record, built as the API builds them."""
    sig = config.signal
    raw_dir = resolve_data_dir(config) / "raw"
    half_width = round(config.morphology.qrs_half_width_ms * sig.fs / 1000)
    parts, records = [], []
    for record_id in DS1:
        rec = read_record("mitdb", record_id, raw_dir, sig.fs)
        peaks = detect_peaks(rec.signal, sig.fs)
        table, windows, _ = beat_features(pd.DataFrame({"sample": peaks}), rec.signal, config)
        central = central_crop(windows["causal"], sig.shift_margin)
        parts.append(beat_signals(table, central, sig.window_before, half_width))
        records.extend([record_id] * len(table))
    return pd.concat(parts, ignore_index=True), pd.Series(records)


def run_ood_window_check(config: Config | None = None) -> None:
    """How often a 100-beat run of a DS1 record is flagged, on reference and XQRS beats."""
    # Imported here so the other stages start without onnxruntime.
    from ecg.api.inference import MIN_OUT_OF_RANGE_BEATS

    config = config or load_config()
    ood, sig = config.ood, config.signal
    limit = json.loads((RESULTS_DIR / "ood_bands.json").read_text(encoding="utf-8"))[
        "record_threshold_x"
    ]
    features = load_features(config)
    central = central_crop(load_windows(config, features, "causal"), sig.shift_margin)
    half_width = round(config.morphology.qrs_half_width_ms * sig.fs / 1000)
    reference = beat_signals(features, central, sig.window_before, half_width)
    ref_records = features["record"].astype(str).reset_index(drop=True)
    detected, det_records = ds1_detected_signals(config)
    bounds = (ood.lower_percentile, ood.upper_percentile)

    rows, per_record = [], []
    with start_run(config, "ood-window-check") as run:
        mlflow.log_params({"run_beats": MIN_OUT_OF_RANGE_BEATS, "evaluation": OOD_WINDOW_LABEL})
        for beats, signals, records in (
            ("reference", reference, ref_records),
            ("detected", detected, det_records),
        ):
            flags = loro_out_of_range(reference, ref_records, signals, records, *bounds)
            shares = pd.Series(flags).groupby(records.to_numpy()).mean()
            runs = run_shares(flags, records, MIN_OUT_OF_RANGE_BEATS)
            summary = summarise(runs, shares, limit)
            rows.append({"beats": beats, "n_beats": len(signals), **summary})
            flagged = (runs["share"] > limit).groupby(runs["record"]).agg(["size", "sum"])
            per_record.append(
                pd.DataFrame(
                    {
                        "beats": beats,
                        "n_beats": records.value_counts().sort_index(),
                        "share_out_of_range_loro": shares,
                        "record_flagged": shares > limit,
                        "n_runs": flagged["size"],
                        "n_runs_flagged": flagged["sum"],
                    }
                )
            )
            mlflow.log_metrics(
                {
                    f"{beats}_run_flag_rate": summary["run_flag_rate"],
                    f"{beats}_record_flag_rate": summary["record_flag_rate"],
                }
            )
        table = pd.DataFrame(rows).set_index("beats")
        table["record_threshold_x"] = limit
        table["evaluation"] = OOD_WINDOW_LABEL
        table["mlflow_run_id"] = run.info.run_id
        save_table(table, "development/ood_window_check.csv")
        records_table = pd.concat(per_record)
        records_table.index.name = "record"
        records_table["mlflow_run_id"] = run.info.run_id
        save_table(records_table, "development/ood_window_check_records.csv")
    print(table.drop(columns=["evaluation", "mlflow_run_id"]).T)
    print(f"ood-window-check: MLflow run {run.info.run_id}")


def run_power_check(config: Config | None = None) -> None:
    """H2 power check on DS1 OOF: width of the paired record-bootstrap CI of GBM - CNN macro-F1."""
    config = config or load_config()
    ev = config.evaluation
    temperatures = json.loads(TEMPERATURES_PATH.read_text(encoding="utf-8"))
    gbm = seed_averaged_predictions(load_oof(config, "gbm_offline"), temperatures["gbm_offline"])
    cnn = seed_averaged_predictions(load_oof(config, "cnn_offline"), temperatures["cnn_offline"])
    if not gbm[BEAT_KEYS].equals(cnn[BEAT_KEYS]):
        raise ValueError("GBM and CNN out-of-fold predictions are not on the same beats")

    names, cm_gbm = group_confusions(gbm["aami_class"], gbm["pred"], gbm["record"])
    _, cm_cnn = group_confusions(cnn["aami_class"], cnn["pred"], cnn["record"])
    counts = resample_counts(len(names), ev.bootstrap_resamples, ev.bootstrap_seed)
    diffs = paired_differences(cm_gbm, cm_cnn, counts, macro_f1)
    low, high = percentile_interval(diffs, ev.interval_level)
    wp = high - low
    h2_width = np.sqrt(2) * wp
    gbm_f1 = macro_f1(confusion_matrix(gbm["aami_class"], gbm["pred"]))
    cnn_f1 = macro_f1(confusion_matrix(cnn["aami_class"], cnn["pred"]))
    result = {
        "evaluation": "DS1 out-of-fold, seed-averaged T-scaled probabilities, offline models",
        "n_records": len(names),
        "n_beats": len(gbm),
        "gbm_macro_f1": gbm_f1,
        "cnn_macro_f1": cnn_f1,
        "difference_gbm_minus_cnn": gbm_f1 - cnn_f1,
        "ci_low": low,
        "ci_high": high,
        "wp": wp,
        "sqrt2_wp": h2_width,
        "max_width": ev.h2_max_width,
        "h2_decision": "judged" if h2_width <= ev.h2_max_width else "descriptive",
        "n_undefined_resamples": int((~np.isfinite(diffs)).sum()),
        "bootstrap_resamples": ev.bootstrap_resamples,
        "bootstrap_seed": ev.bootstrap_seed,
    }
    with start_run(config, "h2_power_check") as run:
        mlflow.log_params({k: v for k, v in result.items() if isinstance(v, str | int)})
        mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, float)})
        table = pd.DataFrame([{**result, "mlflow_run_id": run.info.run_id}])
        table.to_csv(RESULTS_DIR / "h2_power.csv", index=False, float_format="%.4f")
        mlflow.log_artifact(str(RESULTS_DIR / "h2_power.csv"))
    print(pd.Series(result))
    print(f"h2_power_check: MLflow run {run.info.run_id}")


B1_CHOICE = "stage2/b1_choice.json"


def run_b1_curves() -> None:
    """B1 training curves: per-epoch stop-fold curves of the CNN on DS1, then the pre-fixed rule."""
    from ecg.stage2.b1 import choose_b1, run_curves

    config = load_config()
    features = load_features(config)
    data = scored_beats(features)
    seed = config.cv.seeds[0]
    parts = []
    with start_run(config, "b1_curves") as run:
        mlflow.log_params({"seed": seed, "all_epochs": True, "max_epochs": config.cnn.max_epochs})
        for pipeline in ("causal", "offline"):
            print(f"{pipeline}:")
            windows = scored_windows(features, load_windows(config, features, pipeline))
            history = run_curves(config, data, windows, RR_SETS[pipeline], seed)
            parts.append(history.assign(pipeline=pipeline))
            for row in history.itertuples():
                prefix = f"{pipeline}_fold{row.scored_fold}"
                measures = ("train_loss", "macro_f1", "macro_f1_nsv", "weighted_ce")
                metrics = {f"{prefix}_{m}": float(getattr(row, m)) for m in measures}
                mlflow.log_metrics(metrics, step=int(row.epoch))
        history = pd.concat(parts, ignore_index=True)
        table, choice = choose_b1(history, config.cnn.patience)
        mlflow.log_param("b1_choice", choice)
        save_table(history, "stage2/b1_curves_epochs.csv")
        save_table(table, "stage2/b1_curves_rule.csv")
        about = {"choice": choice, "mlflow_run_id": run.info.run_id, "seed": seed}
        text = json.dumps(about, indent=1) + "\n"
        results_path(B1_CHOICE).write_text(text, encoding="utf-8", newline="\n")
    print(table.to_string())
    print(f"B1 choice: {choice}; MLflow run {run.info.run_id}")


def run_b1_cv() -> None:
    """DS1 CV of the causal CNN trained with the B1 change chosen from the training curves."""
    from ecg.stage2.b1 import b1_fit_predict, b1_settings

    choice = json.loads(results_path(B1_CHOICE).read_text(encoding="utf-8"))["choice"]
    config = load_config()
    cnn, stop_measure = b1_settings(choice, config.cnn)
    config = config.model_copy(update={"cnn": cnn})
    features = load_features(config)
    pipeline, name = "causal", "cnn_causal_train2"
    rr_columns = RR_SETS[pipeline]
    windows = scored_windows(features, load_windows(config, features, pipeline))
    model_dir = MODELS_DIR / "stage2" / name
    provenance = {**model_provenance(config, pipeline), "b1": choice, "stop_measure": stop_measure}
    params = {
        "model": "cnn",
        "pipeline": pipeline,
        "b1": choice,
        "stop_measure": stop_measure,
        **{f"cnn_{k}": v for k, v in cnn.model_dump().items()},
        **model_dir_param(model_dir),
    }

    def make_fit_predict(data):
        return b1_fit_predict(
            data, windows, rr_columns, config, stop_measure, model_dir, provenance
        )

    labels = {"evaluation": CV_LABEL, "model": "cnn", "pipeline": pipeline, "b1": choice}
    pooled = cv_run(
        config, features, make_fit_predict, f"cv_{name}", params, labels, name, f"stage2/cv_{name}"
    )
    print(pooled.loc[["mean", "sd"], SUMMARY_COLUMNS])


def run_b2_cv(model: str, pipeline: str, with_b1: bool = False) -> None:
    """DS1 CV with the B2 RR reference, its cut-off fitted on each round's training folds."""
    from ecg.stage2.b2 import LOCAL_COLUMN, fold_cutoffs, rr2_column, rr2_fit_predict, youden_cutoff

    config = load_config()
    features = load_features(config)
    beats = load_beats(resolve_data_dir(config))
    beats = beats.loc[beats["record"].isin(set(features["record"])), ["record", "sample"]]
    name = f"{model}_{pipeline}{'_train2' if with_b1 else ''}_rr2"
    model_dir = MODELS_DIR / "stage2" / name
    provenance = model_provenance(config, pipeline)
    params = {
        "model": model,
        "pipeline": pipeline,
        "rr_reference": "b2",
        **model_dir_param(model_dir),
    }
    labels = {"evaluation": CV_LABEL, "model": model, "pipeline": pipeline, "rr_reference": "b2"}

    if model == "gbm":
        if with_b1:
            raise ValueError("--b1 applies to the CNN only")
        columns = feature_columns(pipeline, config.morphology, pipeline)
        params.update({f"gbm_{k}": v for k, v in config.gbm.model_dump().items()})

        def make_inner(changed, about):
            return gbm_fit_predict(changed, columns, config, model_dir, {**provenance, **about})

    else:
        from ecg.stage2.b1 import b1_fit_predict, b1_settings
        from ecg.train import cnn_fit_predict

        if pipeline != "causal":
            raise ValueError("the v2 CNN is causal only")
        rr_columns = RR_SETS[pipeline]
        windows = scored_windows(features, load_windows(config, features, pipeline))
        if with_b1:
            choice = json.loads(results_path(B1_CHOICE).read_text(encoding="utf-8"))["choice"]
            cnn, stop_measure = b1_settings(choice, config.cnn)
            config = config.model_copy(update={"cnn": cnn})
            provenance = {**model_provenance(config, pipeline), "b1": choice}
            params.update({"b1": choice, "stop_measure": stop_measure})
            labels["b1"] = choice

            def make_inner(changed, about):
                about = {**provenance, **about, "stop_measure": stop_measure}
                return b1_fit_predict(
                    changed, windows, rr_columns, config, stop_measure, model_dir, about
                )

        else:

            def make_inner(changed, about):
                return cnn_fit_predict(
                    changed, windows, rr_columns, config, model_dir, {**provenance, **about}
                )

        params.update({f"cnn_{k}": v for k, v in config.cnn.model_dump().items()})

    data = scored_beats(features)
    cutoffs = fold_cutoffs(data, config.cv.n_folds)
    n_and_s = data[data["aami_class"].isin(["N", "S"])]
    all_ds1 = youden_cutoff(
        n_and_s[LOCAL_COLUMN].to_numpy(), (n_and_s["aami_class"] == "S").to_numpy()
    )
    params.update({f"rr_cutoff_fold{k}": c for k, c in cutoffs.items()})
    params["rr_cutoff_all_ds1_descriptive"] = all_ds1
    rows = [{"scored_fold": k, "cutoff": c, "used": True} for k, c in cutoffs.items()]
    rows.append({"scored_fold": "all DS1", "cutoff": all_ds1, "used": False})
    table = pd.DataFrame(rows)
    table.to_csv(results_path("stage2/b2_cutoffs.csv"), index=False, lineterminator="\n")
    print(table.to_string(index=False))

    def make_fit_predict(scored):
        def rr2_for_cutoff(cutoff):
            return rr2_column(scored, beats, config, cutoff, pipeline)

        return rr2_fit_predict(scored, rr2_for_cutoff, pipeline, cutoffs, make_inner)

    pooled = cv_run(
        config, features, make_fit_predict, f"cv_{name}", params, labels, name, f"stage2/cv_{name}"
    )
    print(pooled.loc[["mean", "sd"], SUMMARY_COLUMNS])


def run_download_stage2(db: str) -> None:
    """Download and verify a Stage 2 database into its own manifest."""
    from ecg.stage2.download import download_stage2, write_stage2_manifest

    data_dir = resolve_data_dir(load_config())
    verified = download_stage2(db, data_dir / "raw")
    manifest_hash = write_stage2_manifest(verified, data_dir)
    print(f"{db}: {len(verified)} files verified, Stage 2 manifest hash {manifest_hash}")


def run_noise_study() -> None:
    """Noise study (docs/NOISE_STUDY.md): v1 out-of-fold DS1 scores with NSTDB noise added."""
    import matplotlib.pyplot as plt

    from ecg.stage2.download import stage2_manifest_entries
    from ecg.stage2.noise import (
        LEVELS_DB,
        MODELS,
        NOISE_TYPES,
        build_features,
        condition_rows,
        noisy_records,
        out_of_fold,
        read_clean_records,
        read_noise,
        record_offsets,
        site_windows,
    )
    from ecg.uncertainty import bands_and_threshold

    scores_path = results_path("stage2/noise_scores.csv")
    if scores_path.exists():
        raise RuntimeError(f"{scores_path} exists; the noise study runs once")
    config = load_config()
    data_dir = resolve_data_dir(config)
    raw_dir = data_dir / "raw"
    stage2_manifest_entries(data_dir, "nstdb")
    bands, _ = bands_and_threshold(json.loads((RESULTS_DIR / "ood_bands.json").read_text("utf-8")))
    beats = load_beats(data_dir)
    beats = beats[(beats["db"] == "mitdb") & beats["record"].isin(DS1)]
    clean = read_clean_records(DS1, raw_dir, config)
    site_dir = data_dir / "processed" / "noise"
    site_dir.mkdir(parents=True, exist_ok=True)

    # The clean level must reproduce the v1 features and out-of-fold logits first.
    features, windows = build_features(clean, beats, config)
    saved = load_features(config)
    pd.testing.assert_frame_equal(features, saved)
    for pipeline in PIPELINES:
        if not np.array_equal(windows[pipeline], load_windows(config, saved, pipeline)):
            raise RuntimeError(f"clean {pipeline} windows differ from the saved ones")
    oof_dir = data_dir / "processed" / "oof"
    for model, pipeline in MODELS:
        ours = out_of_fold(features, windows, model, pipeline, config, MODELS_DIR)
        keys = ["seed", "record", "sample"]
        ours = ours.sort_values(keys).reset_index(drop=True)
        v1 = pd.read_parquet(oof_dir / f"{model}_{pipeline}.parquet")
        v1 = v1.sort_values(keys).reset_index(drop=True)
        tolerance = 1e-9 if model == "gbm" else 1e-5
        gap = np.abs(ours[LOGIT_COLUMNS].to_numpy() - v1[LOGIT_COLUMNS].to_numpy()).max()
        if not ours[keys].equals(v1[keys]) or gap > tolerance:
            raise RuntimeError(f"clean {model} {pipeline} does not reproduce v1 (gap {gap})")
        print(f"clean {model} {pipeline}: reproduces v1, largest logit gap {gap:.2e}")

    with start_run(config, "noise_study") as run:
        mlflow.log_params({"noise_types": NOISE_TYPES, "levels_db": LEVELS_DB})
        rows = condition_rows(features, windows, config, MODELS_DIR, bands, "clean", np.nan)
        np.savez(site_dir / "site_clean.npz", **site_windows(features, windows))
        for kind in NOISE_TYPES:
            noise = read_noise(raw_dir, kind, config.signal.fs)
            offsets = record_offsets(list(DS1), len(noise))
            for level in LEVELS_DB:
                records = noisy_records(clean, beats, noise, offsets, level)
                features, windows = build_features(records, beats, config)
                rows += condition_rows(features, windows, config, MODELS_DIR, bands, kind, level)
                np.savez(site_dir / f"site_{kind}_{level}.npz", **site_windows(features, windows))
                print(f"{kind} {level} dB done")
        table = pd.DataFrame(rows).assign(mlflow_run_id=run.info.run_id)
        # Full precision, so a published mean ± SD is rounded once, from the true value.
        table.to_csv(scores_path, index=False, lineterminator="\n")
        mlflow.log_artifact(str(scores_path))

        figure, axes = plt.subplots(1, len(NOISE_TYPES), figsize=(11, 3.4), sharey=True)
        names = {"bw": "baseline wander", "em": "electrode motion", "ma": "muscle artifact"}
        for ax, kind in zip(axes, NOISE_TYPES, strict=True):
            for model, pipeline in MODELS:
                mine = table[(table["model"] == model) & (table["pipeline"] == pipeline)]
                curve = mine[mine["noise"] == kind].sort_values("snr_db", ascending=False)
                clean_value = mine.loc[mine["noise"] == "clean", "macro_f1_nsv_mean"].iloc[0]
                x = [30, *curve["snr_db"]]
                y = [clean_value, *curve["macro_f1_nsv_mean"]]
                ax.plot(x, y, marker="o", label=f"{model.upper()}, {pipeline}")
            ax.set_xticks([30, *LEVELS_DB], ["clean", *[str(v) for v in LEVELS_DB]])
            ax.invert_xaxis()
            ax.set_title(names[kind])
            ax.set_xlabel("SNR (dB)")
        axes[0].set_ylabel("N,S,V macro-F1 (DS1 out-of-fold)")
        axes[-1].legend(fontsize=8)
        figure.tight_layout()
        figure_path = results_path("stage2/noise_curve.png")
        figure.savefig(figure_path, dpi=150)
        mlflow.log_artifact(str(figure_path))
    print(table.to_string())
    print(f"noise_study: MLflow run {run.info.run_id}")


def run_svdb_labels() -> None:
    """SVDB headers and reference label counts only: no signal, no model."""
    from ecg.stage2.download import stage2_manifest_entries
    from ecg.stage2.svdb import label_table

    config = load_config()
    data_dir = resolve_data_dir(config)
    entries = stage2_manifest_entries(data_dir, "svdb")
    table = label_table(data_dir / "raw", config)
    if not table["has_ecg1"].all():
        raise RuntimeError("an SVDB record has no ECG1 lead")
    total = table.drop(columns=["record", "leads", "has_ecg1", "fs", "minutes"]).sum()
    table.to_csv(results_path("stage2/svdb_label_counts.csv"), index=False, lineterminator="\n")
    print(f"{len(table)} records, {len(entries)} files checked against the Stage 2 manifest")
    print(total.to_string())


def run_svdb_followup() -> None:
    """Descriptive tables explaining the H4 result, from the saved SVDB outputs (no model run)."""
    import mlflow

    from ecg.stage2.svdb_eval import check_plan_frozen, check_stage2_inputs
    from ecg.stage2.svdb_followup import followup_tables

    config = load_config()
    temperatures, cutoffs = check_stage2_inputs(config, check_plan_frozen())
    by_fold = [cutoffs["gbm_causal_rr2"][f"fold{k}_seed0"] for k in range(config.cv.n_folds)]
    tables = followup_tables(config, temperatures, by_fold)
    with start_run(config, "svdb-followup") as run:
        for name, table in tables.items():
            path = results_path(f"stage2/svdb_followup/{name}")
            table.to_csv(path, index=False, lineterminator="\n")
            mlflow.log_artifact(str(path))
            print(f"{name}: {len(table)} rows")
        about = {"git_commit": git_commit(), "mlflow_run_id": run.info.run_id}
        text = json.dumps(about, indent=1) + "\n"
        path = results_path("stage2/svdb_followup/run.json")
        path.write_text(text, encoding="utf-8", newline="\n")


def run_stage2_freeze() -> None:
    """Freeze the v2 ensembles: temperatures on their DS1 OOF logits, cut-offs and hashes."""
    from ecg.stage2.freeze import V2_ENSEMBLES, ds1_paired_rows, freeze_ensemble
    from ecg.stage2.svdb_eval import COMPARISONS

    config = load_config()
    path = results_path("stage2/frozen_v2.json")
    if path.exists():
        raise RuntimeError(f"{path} exists; the v2 models are already frozen")
    n_members = config.cv.n_folds * len(config.cv.seeds)
    frozen = {}
    with start_run(config, "stage2_freeze") as run:
        for name in V2_ENSEMBLES:
            oof = load_oof(config, name)
            frozen[name] = freeze_ensemble(name, MODELS_DIR / "stage2" / name, oof, n_members)
            mlflow.log_metric(f"temperature_{name}", frozen[name]["temperature"])
        record = {"git_commit": git_commit(), "mlflow_run_id": run.info.run_id, "ensembles": frozen}
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
        mlflow.log_artifact(str(path))

        temperatures = json.loads(TEMPERATURES_PATH.read_text(encoding="utf-8"))
        temperatures |= {name: about["temperature"] for name, about in frozen.items()}
        oofs = {name: load_oof(config, name) for name in temperatures}
        ev = config.evaluation
        counts = resample_counts(len(DS1), ev.bootstrap_resamples, ev.bootstrap_seed)
        rows = ds1_paired_rows(oofs, temperatures, COMPARISONS, counts, ev.interval_level)
        paired = pd.DataFrame(rows).assign(mlflow_run_id=run.info.run_id)
        save_table(paired.set_index(["new", "old"]), "stage2/ds1_paired.csv")
    print(paired.to_string(index=False))
    for name, about in frozen.items():
        print(f"{name}: T = {about['temperature']:.4f}, {len(about['sha256'])} files")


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
    stages.add_parser("calibrate", help="fit temperatures on DS1 OOF logits, ECE, reliability")
    stages.add_parser("power-check", help="H2 power check on DS1 OOF (offline GBM vs CNN)")
    stages.add_parser("conformal", help="fit LAC conformal thresholds on DS1 OOF (CNN)")
    stages.add_parser("ood", help="fit the OOD bands and record threshold on DS1")
    final = stages.add_parser(
        "final-eval", help="evaluate the frozen models on the test sets, once"
    )
    final_mode = final.add_mutually_exclusive_group()
    final_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="same code on DS1 stand-ins, with reproduction checks",
    )
    final_mode.add_argument(
        "--preflight", action="store_true", help="test-set features without any model; counts only"
    )
    final.add_argument(
        "--force", action="store_true", help="re-run once after a bug fix (both runs are reported)"
    )
    stages.add_parser("final-report", help="analysis tables and figures from the saved final run")
    unc = stages.add_parser(
        "uncertainty", help="conformal sets and OOD flags on the saved final run"
    )
    unc.add_argument("--ds1-check", action="store_true", help="reproduce the frozen DS1 tables")
    stages.add_parser("export", help="export the causal CNN ensemble to ONNX with metadata")
    stages.add_parser("benchmark", help="size, CPU latency and peak memory of the CNN and GBM")
    stages.add_parser(
        "ood-window-check", help="out-of-range rule on 100-beat runs of DS1 (reference and XQRS)"
    )
    h3 = stages.add_parser("h3", help="H3: a few labelled beats per patient (runs once)")
    h3.add_argument(
        "--dry-run", action="store_true", help="same code on three held-out DS1 records only"
    )
    stages.add_parser(
        "h3-breakdown", help="per-class F1 and the gain without record 232, from saved H3 output"
    )
    stages.add_parser("h3-figure", help="macro-F1 against k, from the saved H3 breakdown table")
    stages.add_parser(
        "readme-figures", help="hero, summary and served-model strip figures for the README"
    )
    stages.add_parser("numbers", help="format every published number into report/numbers.json")
    stages.add_parser("site-data", help="ECG strips for the project site, from saved outputs")
    stages.add_parser("site", help="build the static project site into .tools/site-build")
    stages.add_parser("b1-curves", help="stage 2: per-epoch CNN curves on DS1 and the B1 rule")
    stages.add_parser("b1-cv", help="stage 2: DS1 CV of the causal CNN with the chosen B1 change")
    stage2_download = stages.add_parser(
        "download-stage2", help="stage 2: download NSTDB noise or SVDB into their own manifest"
    )
    stage2_download.add_argument("db", choices=["nstdb", "svdb"])
    stages.add_parser("noise-study", help="stage 2: v1 DS1 out-of-fold scores with NSTDB noise")
    stages.add_parser("svdb-labels", help="stage 2: SVDB header facts and label counts only")
    stages.add_parser("svdb-followup", help="stage 2: tables explaining H4, from saved outputs")
    svdb = stages.add_parser("svdb-eval", help="stage 2: the one SVDB test (or its DS1 dry run)")
    svdb.add_argument("--dry-run", action="store_true", help="same code on three DS1 records")
    stages.add_parser("stage2-freeze", help="stage 2: v2 temperatures, cut-offs and file hashes")
    b2 = stages.add_parser("b2-cv", help="stage 2: DS1 CV with the B2 RR reference")
    b2.add_argument("--model", choices=["gbm", "cnn"], required=True)
    b2.add_argument("--pipeline", choices=PIPELINES, required=True)
    b2.add_argument("--b1", action="store_true", help="CNN only: also use the chosen B1 change")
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
    elif args.stage == "calibrate":
        run_calibrate()
    elif args.stage == "power-check":
        run_power_check()
    elif args.stage == "conformal":
        run_conformal()
    elif args.stage == "ood":
        run_ood()
    elif args.stage == "final-eval":
        mode = "dry-run" if args.dry_run else "preflight" if args.preflight else "final"
        run_final_eval(mode, force=args.force)
    elif args.stage == "final-report":
        run_final_report()
    elif args.stage == "uncertainty":
        if args.ds1_check:
            run_uncertainty_ds1_check()
        else:
            uncertainty.run_uncertainty()
    elif args.stage == "export":
        # torch and onnxruntime are imported here so the other stages start without them.
        from ecg.export import run_export

        run_export()
    elif args.stage == "ood-window-check":
        run_ood_window_check()
    elif args.stage == "benchmark":
        from ecg.benchmark import run_benchmark

        run_benchmark()
    elif args.stage == "h3":
        from ecg.h3 import run_h3

        config = load_config()
        features = load_features(config)
        run_h3(features, load_windows(config, features, "causal"), args.dry_run, config)
    elif args.stage == "site":
        from ecg.site_build import build_site

        build_site()
    elif args.stage == "site-data":
        from ecg.site_data import run_site_data
        from ecg.site_scenes import run_site_scenes

        run_site_data()
        run_site_scenes()
    elif args.stage == "numbers":
        from ecg.published_numbers import run_published_numbers

        run_published_numbers()
    elif args.stage == "h3-breakdown":
        from ecg.h3_breakdown import run_h3_breakdown

        run_h3_breakdown()
    elif args.stage == "h3-figure":
        from ecg.h3_breakdown import run_h3_figure

        run_h3_figure()
    elif args.stage == "readme-figures":
        from ecg.readme_figures import run_readme_figures

        run_readme_figures()
    elif args.stage == "b1-curves":
        run_b1_curves()
    elif args.stage == "b1-cv":
        run_b1_cv()
    elif args.stage == "download-stage2":
        run_download_stage2(args.db)
    elif args.stage == "noise-study":
        run_noise_study()
    elif args.stage == "svdb-labels":
        run_svdb_labels()
    elif args.stage == "svdb-followup":
        run_svdb_followup()
    elif args.stage == "svdb-eval":
        from ecg.stage2.svdb_eval import run_svdb_eval

        run_svdb_eval(load_config(), args.dry_run)
    elif args.stage == "stage2-freeze":
        run_stage2_freeze()
    elif args.stage == "b2-cv":
        run_b2_cv(args.model, args.pipeline, args.b1)


if __name__ == "__main__":
    main()
