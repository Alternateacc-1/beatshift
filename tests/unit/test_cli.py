import hashlib
import json
from functools import partial

import mlflow
import numpy as np
import pandas as pd
import pytest
from toy import COLUMNS, CONFIG, toy_features

import ecg.__main__ as cli
import ecg.tracking as tracking
from ecg.features import feature_settings_hash


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    """A data folder with its own manifest, a config that expects it, and a tmp MLflow store."""
    monkeypatch.setenv("ECG_DATA_DIR", str(tmp_path))
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b'{"mitdb/100.dat": "abc"}\n')
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    config = CONFIG.model_copy(
        update={"data": CONFIG.data.model_copy(update={"manifest_hash": digest})}
    )
    monkeypatch.setattr(cli, "start_run", partial(tracking.start_run, store_dir=tmp_path))
    monkeypatch.setattr(cli, "feature_columns", lambda *args: COLUMNS)
    return tmp_path, config


def test_gbm_cv_run_logs_scores_and_writes_oof(tmp_data):
    tmp_path, config = tmp_data
    pooled = cli.gbm_cv_run(
        config, toy_features(), "offline", "offline", "smoke", {"evaluation": "x"}, "gbm_smoke"
    )

    run_id = pooled["mlflow_run_id"].iloc[0]
    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["feature_settings_hash"] == feature_settings_hash(config)
    assert run.data.metrics["macro_f1_mean"] == pytest.approx(pooled.loc["mean", "macro_f1"])
    assert "evaluation_mean" not in run.data.metrics  # label columns are never logged
    assert (tmp_path / "processed" / "oof" / "gbm_smoke.parquet").exists()
    assert list(pooled.columns[:3]) == ["evaluation", "n_features", "mlflow_run_id"]


def test_load_features_refuses_stale_features(tmp_data):
    tmp_path, config = tmp_data
    path, provenance_path = cli.features_paths(config)
    path.parent.mkdir(parents=True)
    features = toy_features().assign(split="DS1")
    features.to_parquet(path, index=False)
    good = {**cli.feature_provenance(config), "n_beats": len(features)}

    provenance_path.write_text(json.dumps(good), encoding="utf-8")
    assert len(cli.load_features(config)) == len(features)

    stale = {**good, "feature_settings_hash": "000000000000"}
    provenance_path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="rerun"):
        cli.load_features(config)


def toy_oof(seed, noise):
    """OOF rows for 6 records x 2 seeds; labels are fixed per beat, logits differ by seed."""
    rng = np.random.default_rng(seed)
    labels = np.random.default_rng(99).choice(4, size=(6, 60), p=[0.7, 0.1, 0.15, 0.05])
    rows = []
    for training_seed in (0, 1):
        for r in range(6):
            y = labels[r]
            logits = 3 * np.eye(4)[y] + rng.normal(scale=noise, size=(60, 4))
            part = pd.DataFrame(logits, columns=cli.LOGIT_COLUMNS)
            part["record"], part["sample"] = f"r{r}", np.arange(60)
            part["aami_class"] = np.array(["N", "S", "V", "F"])[y]
            part["seed"] = training_seed
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def test_calibrate_and_power_check_write_their_results(tmp_data, monkeypatch):
    tmp_path, config = tmp_data
    oof_dir = tmp_path / "processed" / "oof"
    oof_dir.mkdir(parents=True)
    for i, (model, pipeline) in enumerate(cli.VARIANTS):
        oof = toy_oof(i, 1.0 + i)  # same beats for every model, different logits
        oof.to_parquet(oof_dir / f"{model}_{pipeline}.parquet", index=False)
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(cli, "TEMPERATURES_PATH", tmp_path / "temperatures.json")
    monkeypatch.setattr(cli, "FIGURES_DIR", tmp_path / "figures")

    cli.run_calibrate(config)
    temperatures = json.loads((tmp_path / "temperatures.json").read_text(encoding="utf-8"))
    assert set(temperatures) == {f"{m}_{p}" for m, p in cli.VARIANTS}
    calibration = pd.read_csv(tmp_path / "development" / "calibration.csv")
    assert calibration["evaluation"].str.contains("in-sample").all()
    assert (tmp_path / "figures" / "reliability_ds1.png").exists()

    cli.run_power_check(config)
    power = pd.read_csv(tmp_path / "h2_power.csv").iloc[0]
    assert power["ci_low"] <= power["difference_gbm_minus_cnn"] <= power["ci_high"]
    assert power["sqrt2_wp"] == pytest.approx(np.sqrt(2) * power["wp"], abs=1e-3)
    assert power["h2_decision"] in ("judged", "descriptive")

    cli.run_conformal(config)
    conformal = pd.read_csv(tmp_path / "conformal_ds1.csv")
    assert len(conformal) == 4  # cnn causal / offline x mondrian / marginal
    assert conformal["evaluation"].str.contains("in-sample").all()
    mondrian = conformal[conformal["method"] == "mondrian"]
    # In-sample, each class threshold covers at least 1 - alpha of its own beats.
    for name in "NSVF":
        assert (mondrian[f"coverage_{name}"] >= 0.9).all()
    saved = json.loads((tmp_path / "conformal_thresholds.json").read_text(encoding="utf-8"))
    assert set(saved["cnn_causal"]) == {"mondrian", "marginal"}


def test_cnn_cv_run_pairs_windows_with_beats_when_q_rows_are_present(tmp_data):
    tmp_path, config = tmp_data
    cnn = config.cnn.model_copy(update={"device": "cpu", "max_epochs": 2, "patience": 2})
    config = config.model_copy(update={"cnn": cnn})
    features = toy_features().assign(split="DS1")  # Q rows in every record
    for column in ("causal_rr_prev", "causal_rr_prev_local", "causal_rr_prev_rec"):
        features[column] = np.random.default_rng(0).normal(size=len(features))
    path, provenance_path = cli.features_paths(config)
    path.parent.mkdir(parents=True)
    features.to_parquet(path, index=False)
    windows = np.random.default_rng(1).normal(size=(len(features), 262)).astype(np.float32)
    np.save(cli.windows_path(config, "causal"), windows)
    provenance = {
        **cli.feature_provenance(config),
        "n_beats": len(features),
        "windows_causal_sha256": cli.sha256_of(cli.windows_path(config, "causal")),
    }
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")

    pooled = cli.cnn_cv_run(
        config, features, "causal", "smoke_cnn", {"evaluation": "x"}, "cnn_smoke", None
    )
    assert pooled.loc["0", "n_beats"] == (features["aami_class"] != "Q").sum()

    np.save(cli.windows_path(config, "causal"), windows[::-1])  # same shape, different file
    with pytest.raises(ValueError, match="rerun"):
        cli.load_windows(config, features, "causal")


def test_ood_stage_fits_bands_and_a_leave_one_record_out_threshold(tmp_data, monkeypatch):
    tmp_path, config = tmp_data
    rng = np.random.default_rng(0)
    features = toy_features().assign(split="DS1")
    features["causal_rr_prev"] = rng.normal(0.8, 0.1, size=len(features))
    features["causal_scale_mv"] = rng.normal(0.1, 0.01, size=len(features))
    features["causal_r_amp"] = rng.normal(6.0, 1.0, size=len(features))
    path, provenance_path = cli.features_paths(config)
    path.parent.mkdir(parents=True)
    features.to_parquet(path, index=False)
    windows = rng.normal(size=(len(features), 262)).astype(np.float32)
    np.save(cli.windows_path(config, "causal"), windows)
    provenance = {
        **cli.feature_provenance(config),
        "n_beats": len(features),
        "windows_causal_sha256": cli.sha256_of(cli.windows_path(config, "causal")),
    }
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)

    cli.run_ood(config)
    fitted = json.loads((tmp_path / "ood_bands.json").read_text(encoding="utf-8"))
    assert set(fitted["bands"]) == {
        "causal_rr_prev",
        "causal_scale_mv",
        "causal_r_amp",
        "noise_index",
    }
    records = pd.read_csv(tmp_path / "ood_ds1_records.csv")
    assert len(records) == features["record"].nunique() == fitted["n_records"]
    x = fitted["record_threshold_x"]
    assert (records["flagged"] == (records["share_out_of_range_loro"] > x)).all()
