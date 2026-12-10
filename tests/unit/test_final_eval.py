"""The final evaluation on synthetic records, with tiny models and a toy pre-registration.

Nothing here reads PhysioNet data; DS2 and INCART are synthetic stand-ins with the real names.
"""

import hashlib
import json
import subprocess
from functools import partial

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from synthetic import synthetic_record

import ecg.final_eval as fe
import ecg.tracking as tracking
from ecg.config import REPO_ROOT, config_hash, load_config
from ecg.data.beats import record_beats
from ecg.data.splits import DS1, DS2
from ecg.features import RR_SETS, feature_settings_hash, pipeline_columns
from ecg.models.cnn import BeatCNN
from ecg.train import save_checkpoint

BASE = load_config()
INCART = {"I01": "P01", "I02": "P01", "I03": "P02", "I04": "P02"}
TEMPERATURES = {"gbm_offline": 1.5, "gbm_causal": 1.25, "cnn_offline": 1.0, "cnn_causal": 2.0}
SECONDS = 20


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Records, a beat table and 60 tiny models, built once for all tests in this file."""
    root = tmp_path_factory.mktemp("world")
    records = {}
    for i, record_id in enumerate(DS2):
        records[("mitdb", record_id)] = synthetic_record(record_id, seconds=SECONDS, seed=i)
    for i, record_id in enumerate(DS1):
        records[("mitdb", record_id)] = synthetic_record(record_id, seconds=SECONDS, seed=50 + i)
    for i, record_id in enumerate(INCART):
        records[("incartdb", record_id)] = synthetic_record(
            record_id, db="incartdb", seconds=SECONDS, seed=100 + i
        )
    frames = []
    for (db, record_id), rec in records.items():
        if db == "incartdb":
            frames.append(record_beats(rec, INCART[record_id], "INCART"))
        else:
            split = "DS2" if record_id in DS2 else "DS1"
            frame = record_beats(rec, record_id, split)
            if split == "DS1":
                frame["fold"] = DS1.index(record_id) % 5
            frames.append(frame)
    beats = pd.concat(frames, ignore_index=True)

    models = root / "models"
    rng = np.random.default_rng(0)
    provenance_hash = feature_settings_hash(BASE)
    hashes = {}
    for model, pipeline in fe.VARIANTS:
        for fold in range(5):
            for seed in (0, 1, 2):
                folder = models / "cv" / f"{model}_{pipeline}"
                folder.mkdir(parents=True, exist_ok=True)
                about = {"pipeline": pipeline, "feature_settings_hash": provenance_hash}
                if model == "gbm":
                    columns = pipeline_columns(pipeline, BASE.morphology)
                    X = pd.DataFrame(rng.normal(size=(200, len(columns))), columns=columns)
                    y = rng.integers(0, 4, size=200)
                    params = {"objective": "multiclass", "num_class": 4, "verbosity": -1}
                    booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=3)
                    path = folder / f"fold{fold}_seed{seed}.txt"
                    booster.save_model(path)
                    about |= {"fold": fold, "seed": seed, "columns": columns}
                    path.with_suffix(".json").write_text(json.dumps(about), encoding="utf-8")
                else:
                    torch.manual_seed(fold * 3 + seed)
                    n_rr = len(RR_SETS[pipeline])
                    net = BeatCNN(n_rr=n_rr, dropout=0.3).eval()
                    path = folder / f"fold{fold}_seed{seed}.pt"
                    save_checkpoint(
                        path, net, RR_SETS[pipeline], np.zeros(n_rr), np.ones(n_rr), 1, about
                    )
                hashes[f"models/cv/{model}_{pipeline}/{path.name}"] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    return {"records": records, "beats": beats, "models": models, "model_hashes": hashes}


def prereg_text(model_hashes, fitted_hashes, temperatures=TEMPERATURES) -> str:
    """A pre-registration with the same table formats as the real one."""
    lines = ["# Pre-registration", "", "| Model | Pipeline | Fold | Seed | File | SHA-256 |"]
    for path, sha in model_hashes.items():
        variant, name = path.split("/")[2:]
        model, pipeline = variant.split("_")
        fold, seed = name[4], name.split("seed")[1][0]
        lines.append(f"| {model.upper()} | {pipeline} | {fold} | {seed} | `{path}` | `{sha}` |")
    lines += ["", "| Model | Pipeline | Temperature T |", "|---|---|---|"]
    for key, value in temperatures.items():
        model, pipeline = key.split("_")
        lines.append(f"| {model.upper()} | {pipeline} | {value!r} |")
    for name, sha in fitted_hashes.items():
        lines.append(f"`results/{name}` (SHA-256 `{sha}`):")
    lines += ["", "## Deviations", "(none yet)", ""]
    return "\n".join(lines)


@pytest.fixture
def setup(world, tmp_path, monkeypatch):
    """Point final_eval at the synthetic world; returns (config, calls, paths)."""
    data = tmp_path / "data"
    (data / "processed").mkdir(parents=True)
    manifest = data / "manifest.json"
    manifest.write_bytes(b'{"mitdb/100.dat": "abc"}\n')
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    world["beats"].to_parquet(data / "processed" / "beats.parquet", index=False)
    monkeypatch.setenv("ECG_DATA_DIR", str(data))
    config = BASE.model_copy(
        update={
            "data": BASE.data.model_copy(update={"manifest_hash": digest}),
            "cnn": BASE.cnn.model_copy(update={"device": "cpu"}),
            "evaluation": BASE.evaluation.model_copy(update={"bootstrap_resamples": 50}),
        }
    )

    results = tmp_path / "results"
    results.mkdir()
    (results / "temperatures.json").write_text(json.dumps(TEMPERATURES), encoding="utf-8")
    fitted = {}
    for name in fe.FITTED_FILES:
        (results / name).write_text(f'{{"file": "{name}"}}\n', encoding="utf-8")
        fitted[name] = hashlib.sha256((results / name).read_bytes()).hexdigest()
    text = prereg_text(world["model_hashes"], fitted)
    prereg = tmp_path / "PREREGISTRATION.md"
    prereg.write_text(text, encoding="utf-8")

    calls = []

    def fake_read_record(db, record_id, raw_dir, fs):
        calls.append((db, record_id))
        return world["records"][(db, record_id)]

    monkeypatch.setattr(fe, "read_record", fake_read_record)
    monkeypatch.setattr(fe, "RESULTS_DIR", results)
    monkeypatch.setattr(fe, "MODELS_DIR", world["models"])
    monkeypatch.setattr(fe, "PREREG_PATH", prereg)
    monkeypatch.setattr(fe, "frozen_prereg_text", lambda: text)
    monkeypatch.setattr(fe, "FROZEN_CONFIG_HASH", config_hash(config))
    monkeypatch.setattr(fe, "check_git_state", lambda: None)
    monkeypatch.setattr(fe, "INCART_RECORDS", len(INCART))
    monkeypatch.setattr(fe, "INCART_PATIENTS", len(set(INCART.values())))
    monkeypatch.setattr(fe, "start_run", partial(tracking.start_run, store_dir=tmp_path))
    paths = {"tmp": tmp_path, "results": results, "data": data, "prereg": prereg, "text": text}
    return config, calls, paths


def mlflow_runs(store_dir):
    db = store_dir / "mlflow.db"
    if not db.exists():
        return pd.DataFrame()
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    return mlflow.search_runs(search_all_experiments=True)


def test_registered_values_from_the_real_preregistration():
    text = (REPO_ROOT / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8")
    registered = fe.registered_values(text)
    assert len(registered.model_hashes) == 60
    assert set(registered.fitted_hashes) == set(fe.FITTED_FILES)
    temperatures = json.loads((REPO_ROOT / "results" / "temperatures.json").read_text())
    assert registered.temperatures == temperatures


def test_the_real_config_has_the_frozen_hashes():
    assert config_hash(BASE) == fe.FROZEN_CONFIG_HASH
    assert feature_settings_hash(BASE) == fe.FROZEN_FEATURE_HASH


def test_full_run_writes_every_output_and_the_marker(setup):
    config, calls, paths = setup
    fe.run_final_eval("final", config=config)

    out = paths["results"] / "final"
    for name in fe.OUTPUTS:
        assert (out / name).exists(), name
    assert (out / fe.DONE).exists() and (out / fe.SCORING_STARTED).exists()
    scores = pd.read_csv(out / "scores.csv")
    expected_sets = {"ds2", "ds2_no202", "ds2_no232", "ds2_no213", "ds2_detected", "incart"}
    assert set(scores["set"]) == expected_sets and len(scores) == 6 * 4
    assert scores.loc[scores["set"] == "ds2_no213", "left_out"].eq(213).all()
    assert scores.loc[scores["set"] == "incart", "n_groups"].eq(2).all()  # two patients
    assert len(pd.read_csv(out / "h1.csv")) == 2 and len(pd.read_csv(out / "h2.csv")) == 1

    # Detected peaks are scored on exactly the reference beats of the DS2 row.
    n_beats = scores.set_index(["set", "model", "pipeline"])["n_beats"]
    assert (n_beats["ds2_detected"] == n_beats["ds2"]).all()
    peaks = pd.read_csv(out / "detected_peaks.csv")
    missed = peaks["missed_not_detected"] + peaks["missed_detection_dropped"]
    assert (peaks["matched"] + missed == peaks["n_scored"]).all()

    runs = mlflow_runs(paths["tmp"])
    assert list(runs["tags.evaluation"]) == ["final-holdout"]
    assert {db for db, _ in calls} == {"mitdb", "incartdb"}
    assert {r for db, r in calls if db == "mitdb"} == set(DS2)
    info = json.loads((out / "run.json").read_text())
    assert info["n_model_files_checked"] == 60 and len(info["prediction_files"]) == 12


def test_a_second_run_is_refused_and_force_keeps_the_first(setup):
    config, calls, paths = setup
    fe.run_final_eval("final", config=config)
    calls.clear()
    with pytest.raises(RuntimeError, match="runs once"):
        fe.run_final_eval("final", config=config)
    assert calls == []  # refused before any record was read

    fe.run_final_eval("final", force=True, config=config)
    assert (paths["results"] / "final_run1" / fe.DONE).exists()
    assert (paths["data"] / "processed" / "holdout_run1" / "ds2_logits.npz").exists()
    assert (paths["results"] / "final" / fe.DONE).exists()
    with pytest.raises(RuntimeError, match="only once"):
        fe.run_final_eval("final", force=True, config=config)


def test_nothing_about_performance_leaks_before_every_prediction_is_saved(
    setup, monkeypatch, capsys
):
    config, _, paths = setup
    real = fe.cnn_member_logits

    def fail_on_the_last_member(path, pipeline, table, windows, config):
        # INCART is predicted last, and its synthetic stand-in is the only set under 200 beats.
        if pipeline == "causal" and path.name == "fold4_seed2.pt" and len(table) < 200:
            raise RuntimeError("simulated failure on the last member")
        return real(path, pipeline, table, windows, config)

    monkeypatch.setattr(fe, "cnn_member_logits", fail_on_the_last_member)
    with pytest.raises(RuntimeError, match="simulated"):
        fe.run_final_eval("final", config=config)

    out = paths["results"] / "final"
    assert out.exists() and not any(out.iterdir())
    assert mlflow_runs(paths["tmp"]).empty
    printed = capsys.readouterr().out.lower()
    assert "f1" not in printed and "macro" not in printed and "mlflow" not in printed
    # The stop came before any metric, so starting again without --force is allowed.
    monkeypatch.setattr(fe, "cnn_member_logits", real)
    fe.run_final_eval("final", config=config)
    assert (out / fe.DONE).exists()


def test_a_stop_after_the_first_metric_counts_as_the_run(setup, monkeypatch, capsys):
    config, calls, paths = setup

    def fail(*args, **kwargs):
        raise RuntimeError("simulated failure while scoring")

    monkeypatch.setattr(fe, "score_all", fail)
    with pytest.raises(RuntimeError, match="simulated"):
        fe.run_final_eval("final", config=config)

    out = paths["results"] / "final"
    assert sorted(p.name for p in out.iterdir()) == [fe.SCORING_STARTED]
    assert mlflow_runs(paths["tmp"]).empty
    assert "f1" not in capsys.readouterr().out.lower()
    calls.clear()
    with pytest.raises(RuntimeError, match="runs once"):
        fe.run_final_eval("final", config=config)
    assert calls == []


def test_a_changed_model_file_is_refused_before_any_record_is_read(setup, monkeypatch):
    config, calls, paths = setup
    hashes = dict(fe.registered_values(paths["text"]).model_hashes)
    first = next(iter(hashes))
    hashes[first] = "0" * 64
    fitted = fe.registered_values(paths["text"]).fitted_hashes
    text = prereg_text(hashes, fitted)
    paths["prereg"].write_text(text, encoding="utf-8")
    monkeypatch.setattr(fe, "frozen_prereg_text", lambda: text)
    with pytest.raises(RuntimeError, match="SHA-256 differs"):
        fe.run_final_eval("final", config=config)
    assert calls == []


@pytest.mark.parametrize("change", ["missing", "tiny", "fitted"])
def test_temperatures_and_fitted_files_must_match(setup, change):
    config, calls, paths = setup
    if change == "missing":
        (paths["results"] / "temperatures.json").unlink()
    elif change == "tiny":
        changed = {**TEMPERATURES, "cnn_causal": TEMPERATURES["cnn_causal"] + 1e-12}
        (paths["results"] / "temperatures.json").write_text(json.dumps(changed))
    else:
        (paths["results"] / "ood_bands.json").write_text('{"changed": true}\n')
    with pytest.raises(RuntimeError):
        fe.run_final_eval("final", config=config)
    assert calls == []


def test_a_changed_registered_text_is_refused(setup, monkeypatch):
    config, calls, paths = setup
    monkeypatch.setattr(fe, "frozen_prereg_text", lambda: paths["text"].replace("1.5", "1.6"))
    with pytest.raises(RuntimeError, match="frozen text"):
        fe.run_final_eval("final", config=config)
    assert calls == []


def test_another_config_is_refused(setup):
    config, calls, _ = setup
    changed = config.model_copy(
        update={"evaluation": config.evaluation.model_copy(update={"bootstrap_seed": 7})}
    )
    with pytest.raises(RuntimeError, match="config hash"):
        fe.run_final_eval("final", config=changed)
    assert calls == []


def test_preflight_opens_no_model_and_reports_counts_only(setup, monkeypatch):
    config, calls, paths = setup
    monkeypatch.setattr(fe, "MODELS_DIR", paths["tmp"] / "no_models_here")

    def refuse(*args, **kwargs):
        raise AssertionError("the pre-flight must not open a model")

    monkeypatch.setattr(fe, "sha256_of", refuse)
    monkeypatch.setattr(fe.lgb, "Booster", refuse)
    monkeypatch.setattr(fe, "gbm_member_logits", refuse)
    monkeypatch.setattr(fe, "cnn_member_logits", refuse)
    fe.run_final_eval("preflight", config=config)

    out = paths["results"] / "tmp" / "preflight"
    drops = pd.read_csv(out / "preflight_drops.csv")
    assert set(drops.columns) == {"record", "set", *fe.DROP_REASONS}
    assert set(pd.read_csv(out / "preflight_nonfinite.csv").columns) == {
        "set",
        "column",
        "n_nonfinite",
    }
    assert mlflow_runs(paths["tmp"]).empty
    assert {r for db, r in calls if db == "mitdb"} == set(DS2)


def test_dry_run_sets_read_ds1_records_only(setup):
    config, calls, paths = setup
    beats = pd.read_parquet(paths["data"] / "processed" / "beats.parquet")
    for eval_set in fe.eval_sets("dry-run", beats, config):
        fe.build_beat_sets(eval_set, beats, paths["data"] / "raw", config)
    assert calls and all(db == "mitdb" and record in DS1 for db, record in calls)


def test_the_real_run_needs_main_clean_pushed_and_frozen(monkeypatch):
    def fake_git(branch="refs/heads/main\n", status="", failing=()):
        def run(*args):
            if args[0] == "symbolic-ref":
                return subprocess.CompletedProcess(args, 0, branch, "")
            if args[0] == "status":
                return subprocess.CompletedProcess(args, 0, status, "")
            code = 1 if any(word in args for word in failing) else 0
            return subprocess.CompletedProcess(args, code, "", "")

        return run

    cases = [
        (fake_git(branch="refs/heads/dev\n"), "main branch"),
        (fake_git(status="?? src/ecg/new.py\n"), "not clean"),
        (fake_git(failing=["refs/remotes/origin/main"]), "push"),
        (fake_git(failing=[fe.FROZEN_PREREG_COMMIT]), "pre-registration"),
        (fake_git(failing=[fe.FROZEN_MODEL_COMMIT]), "frozen modules"),
    ]
    for git, message in cases:
        monkeypatch.setattr(fe, "_git", git)
        with pytest.raises(RuntimeError, match=message):
            fe.check_git_state()
    monkeypatch.setattr(fe, "_git", fake_git())
    fe.check_git_state()


def test_the_real_frozen_modules_are_unchanged():
    diff = fe._git("diff", "--quiet", fe.FROZEN_MODEL_COMMIT, "HEAD", "--", *fe.FROZEN_MODULES)
    assert diff.returncode == 0
