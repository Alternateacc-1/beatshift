"""H3: do a few labelled beats from a new patient help? (phase 6)

For each patient record, its first k scored beats before minute 5 are labelled and added to
the DS1 training beats. The causal GBM is retrained and each causal CNN member's head is
fine-tuned, then both are scored on the record's beats after minute 5, which are the same
beats for every k. Every setting is the registered one (the H3 section and the H3
clarifications under Deviations in the pre-registration).

The predictions of both models for every record and k are saved first; scoring reads them
back only once all of them exist.

The dry run uses the same code on three DS1 records, each held out of the DS1 training beats
in turn. It only checks that the pipeline runs: the frozen CNN members were trained on folds
that include these records, and its numbers choose nothing.
"""

import copy
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from ecg.bootstrap import (
    bootstrap_scores,
    group_confusions,
    paired_differences,
    resample_counts,
)
from ecg.calibrate import ensemble_proba
from ecg.config import REPO_ROOT, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.cv import scored_beats, scored_windows
from ecg.data.download import sha256_of
from ecg.data.splits import DS2
from ecg.evaluate import h1_statistics, interval
from ecg.features import RR_SETS, pipeline_columns
from ecg.final_eval import (
    PREREG_PATH,
    check_frozen_files,
    check_git_state,
    check_prereg,
    check_provenance,
    frozen_prereg_text,
    member_paths,
    registered_values,
)
from ecg.metrics import confusion_matrix
from ecg.models.gbm import CLASS_NAMES, encode, gbm_params, per_class_weights
from ecg.preprocess import central_crop, warmup_samples
from ecg.tracking import start_run
from ecg.train import load_checkpoint, seed_everything
from ecg.uncertainty import FINAL_RUN_ID

PIPELINE = "causal"
K_VALUES = (0, 20, 50, 100, 250, 500)
VERDICT_K = 100
LABEL_SECONDS = 5 * 60
PATIENT_WEIGHT = 10.0
GBM_ROUNDS = 91  # median best round of the 15 causal CV fold models (pre-registration)
GBM_SEEDS = (0, 1, 2)
HEAD_EPOCHS = 20
HEAD_LEARNING_RATE = 1e-3
HEAD_WEIGHT_DECAY = 1e-4
HEAD_BATCH = 256
# Fixed like the GBM's num_threads, so CPU float sums do not change with the machine's cores.
CPU_THREADS = 4
EVAL_BATCH = 4096

DRY_RUN_RECORDS = ("101", "201", "215")
DRY_RUN_K = (0, 100)
# Record 202's subject also gave record 201, which is in DS1.
NO202 = "ds2_no202"
H3_ENTRY_HEADING = "H3 clarifications written before any H3 number"
SAVED_FILES = ("ds2_beats.parquet", "ds2_causal_windows.npy")
MODELS = ("gbm", "cnn")
OUT_DIR = RESULTS_DIR / "h3"
DRY_RUN_OUT_DIR = RESULTS_DIR / "tmp" / "h3_dryrun"


def patient_split(table: pd.DataFrame, fs: int, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """Candidate (before minute 5) and test (from minute 5) masks over a patient table."""
    sample = table["sample"].to_numpy()
    if (sample < warmup).any():
        raise ValueError(
            "a beat lies inside the causal warm-up; the saved table is not the kept set"
        )
    if (table["aami_class"] == "Q").any():
        raise ValueError("Q beats must be removed before choosing labelled beats")
    is_candidate = sample < LABEL_SECONDS * fs
    return is_candidate, ~is_candidate


def labelled_rows(table: pd.DataFrame, is_candidate: np.ndarray, record: str, k: int) -> np.ndarray:
    """Rows of the first k candidates of one record, in time order (all if it has fewer)."""
    rows = np.flatnonzero(is_candidate & (table["record"] == record).to_numpy())
    rows = rows[np.argsort(table["sample"].to_numpy()[rows], kind="stable")]
    return rows[:k]


def training_weights(y_pool: np.ndarray, y_patient: np.ndarray) -> np.ndarray:
    """1/sqrt(class count) on the combined beats (mean 1), then patient beats times 10."""
    y = np.concatenate([y_pool, y_patient])
    weights = per_class_weights(y)[y]
    weights[len(y_pool) :] *= PATIENT_WEIGHT
    return weights


def fit_gbm(X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, seed: int, config: Config):
    """The frozen causal hyperparameters, a fixed number of rounds, no validation set."""
    data = lgb.Dataset(X, label=y, weight=weights)
    return lgb.train(gbm_params(config.gbm, seed), data, num_boost_round=GBM_ROUNDS)


def head_inputs(model: nn.Module, windows: np.ndarray, rr_scaled: np.ndarray) -> torch.Tensor:
    """The 80 values the head receives (waveform mean, RR branch), before its dropout."""
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(windows), EVAL_BATCH):
            window = torch.as_tensor(windows[start : start + EVAL_BATCH], dtype=torch.float32)
            rr = torch.as_tensor(rr_scaled[start : start + EVAL_BATCH], dtype=torch.float32)
            wave = model.waveform(window[:, None, :]).mean(dim=-1)
            parts.append(torch.cat([wave, model.rr(rr)], dim=1))
    return torch.cat(parts) if parts else torch.empty((0, 80))


def weighted_cross_entropy(logits, y, weights) -> torch.Tensor:
    """Sum of w * loss over the batch divided by the sum of w (as CrossEntropyLoss(weight=))."""
    losses = nn.functional.cross_entropy(logits, y, reduction="none")
    return (weights * losses).sum() / weights.sum()


def fine_tune_head(head: nn.Module, inputs, y, weights, seed: int) -> nn.Module:
    """AdamW with cosine annealing over 20 epochs from the member's own head; no early stop."""
    seed_everything(seed)
    head = copy.deepcopy(head)
    y = torch.as_tensor(y, dtype=torch.long)
    weights = torch.as_tensor(weights, dtype=torch.float32)
    optimiser = torch.optim.AdamW(
        head.parameters(), lr=HEAD_LEARNING_RATE, weight_decay=HEAD_WEIGHT_DECAY
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=HEAD_EPOCHS)
    for _ in range(HEAD_EPOCHS):
        head.train()
        order = torch.randperm(len(y))
        for start in range(0, len(order), HEAD_BATCH):
            batch = order[start : start + HEAD_BATCH]
            loss = weighted_cross_entropy(head(inputs[batch]), y[batch], weights[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
    return head.eval()


def head_logits(head: nn.Module, inputs: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return head.eval()(inputs).numpy().astype(np.float64)


class Plan:
    """Which beats train and which are scored, for every patient record and nominal k.

    pool: DS1 scored beats; patients: scored beats of the patient records (for the dry run,
    the DS1 rows of the held-out records). With hold_out, a record's own beats leave the
    pool while it is the patient, so k = 0 is fitted per record; otherwise k = 0 is shared.
    """

    def __init__(self, pool, patients, records, k_values, hold_out: bool, config: Config):
        self.pool, self.patients, self.records = pool, patients, list(records)
        self.k_values, self.hold_out = tuple(k_values), hold_out
        fs = config.signal.fs
        warmup = warmup_samples(config.signal, config.causal)
        self.is_candidate, self.is_test = patient_split(patients, fs, warmup)
        self.y_pool = encode(pool["aami_class"])
        self.y_patients = encode(patients["aami_class"])
        self.pool_records = pool["record"].to_numpy()

    def test_rows(self, record: str) -> np.ndarray:
        return np.flatnonzero(self.is_test & (self.patients["record"] == record).to_numpy())

    def labelled(self, record: str, k: int) -> np.ndarray:
        return labelled_rows(self.patients, self.is_candidate, record, k)

    def pool_rows(self, record: str) -> np.ndarray:
        if self.hold_out:
            return np.flatnonzero(self.pool_records != record)
        return np.arange(len(self.pool))

    def fit_key(self, record: str, k: int) -> tuple:
        """Training sets that are the same get the same key and are fitted once."""
        real_k = len(self.labelled(record, k))
        return (record if self.hold_out else None, record if real_k else None, real_k)

    def real_k_table(self) -> pd.DataFrame:
        rows = [
            {"record": r, "k": k, "real_k": len(self.labelled(r, k))}
            for r in self.records
            for k in self.k_values
        ]
        return pd.DataFrame(rows)

    def test_table(self) -> pd.DataFrame:
        rows = np.concatenate([self.test_rows(r) for r in self.records])
        return self.patients.loc[rows, ["record", "sample", "aami_class"]].reset_index(drop=True)


def predict_gbm(plan: Plan, config: Config) -> dict[int, np.ndarray]:
    """Logits (3 seeds, test beats, 4) for every nominal k, test beats in Plan.test_table order."""
    columns = pipeline_columns(PIPELINE, config.morphology)
    X_pool, X_patients = plan.pool[columns], plan.patients[columns]
    fitted = {}
    out = {k: [] for k in plan.k_values}
    for record in plan.records:
        test = X_patients.iloc[plan.test_rows(record)]
        for k in plan.k_values:
            key = plan.fit_key(record, k)
            if key not in fitted:
                base, extra = plan.pool_rows(record), plan.labelled(record, k)
                X = pd.concat([X_pool.iloc[base], X_patients.iloc[extra]], ignore_index=True)
                weights = training_weights(plan.y_pool[base], plan.y_patients[extra])
                y = np.concatenate([plan.y_pool[base], plan.y_patients[extra]])
                fitted[key] = [fit_gbm(X, y, weights, seed, config) for seed in GBM_SEEDS]
                print(f"gbm record {record} k {k}: fitted {key}")
            out[k].append(np.stack([b.predict(test, raw_score=True) for b in fitted[key]]))
    return {k: np.concatenate(parts, axis=1) for k, parts in out.items()}


def member_inputs(path: Path, plan: Plan, pool_windows, patient_windows):
    """One frozen member, its head, and the head inputs of the pool and patient beats."""
    model, checkpoint = load_checkpoint(path, "cpu")
    check_provenance(checkpoint["provenance"], PIPELINE, path)
    rr_columns = RR_SETS[PIPELINE]
    if checkpoint["rr_columns"] != rr_columns:
        raise RuntimeError(f"{path.name} expects other RR inputs")
    mean, sd = np.asarray(checkpoint["rr_mean"]), np.asarray(checkpoint["rr_sd"])

    def scaled(table):
        return (table[rr_columns].to_numpy(dtype=np.float64) - mean) / sd

    pool = head_inputs(model, pool_windows, scaled(plan.pool))
    patients = head_inputs(model, patient_windows, scaled(plan.patients))
    return model, pool, patients


def predict_cnn(plan: Plan, pool_windows, patient_windows, config) -> dict[int, np.ndarray]:
    """Logits (15 members, test beats, 4) for every nominal k, as predict_gbm."""
    per_member = {k: [] for k in plan.k_values}
    for fold, seed, path in member_paths("cnn", PIPELINE, config):
        model, pool_in, patient_in = member_inputs(path, plan, pool_windows, patient_windows)
        tuned = {}
        out = {k: [] for k in plan.k_values}
        for record in plan.records:
            test_in = patient_in[plan.test_rows(record)]
            for k in plan.k_values:
                key = plan.fit_key(record, k)
                if key not in tuned:
                    base, extra = plan.pool_rows(record), plan.labelled(record, k)
                    inputs = torch.cat([pool_in[base], patient_in[extra]])
                    y = np.concatenate([plan.y_pool[base], plan.y_patients[extra]])
                    weights = training_weights(plan.y_pool[base], plan.y_patients[extra])
                    tuned[key] = fine_tune_head(model.head, inputs, y, weights, seed)
                out[k].append(head_logits(tuned[key], test_in))
        for k in plan.k_values:
            per_member[k].append(np.concatenate(out[k]))
        print(f"cnn member fold {fold} seed {seed}: {len(tuned)} heads fine-tuned")
    return {k: np.stack(parts) for k, parts in per_member.items()}


def save_plan(pred_dir: Path, plan: Plan) -> None:
    """The test beats and the real k of every record, row-aligned with the saved logits."""
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True)
    plan.test_table().to_parquet(pred_dir / "test_beats.parquet", index=False)
    plan.real_k_table().to_csv(pred_dir / "real_k.csv", index=False, lineterminator="\n")


def save_logits(pred_dir: Path, model: str, logits: dict[int, np.ndarray]) -> None:
    """One model's logits for every k, saved as soon as that model is done."""
    np.savez(pred_dir / f"{model}_logits.npz", **{f"k{k}": v for k, v in logits.items()})


def load_predictions(pred_dir: Path, k_values) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The saved predictions; refuses unless every model and k is there."""
    test = pd.read_parquet(pred_dir / "test_beats.parquet")
    real_k = pd.read_csv(pred_dir / "real_k.csv", dtype={"record": str})
    logits = {}
    for model in MODELS:
        path = pred_dir / f"{model}_logits.npz"
        if not path.exists():
            raise RuntimeError(f"no predictions for the {model}; scoring waits for all")
        with np.load(path) as saved:
            missing = [k for k in k_values if f"k{k}" not in saved]
            if missing:
                raise RuntimeError(f"{model} predictions missing for k {missing}")
            logits[model] = {k: saved[f"k{k}"] for k in k_values}
            if any(len(v[0]) != len(test) for v in logits[model].values()):
                raise RuntimeError(f"{model} predictions do not match the test beats")
    return test, real_k, logits


def predicted_classes(logits: np.ndarray, temperature: float) -> np.ndarray:
    return CLASS_NAMES[ensemble_proba(logits, temperature).argmax(axis=1)]


def gain_rows(test, predictions, sets, counts_seed, n_resamples, level) -> list[dict]:
    """Macro-F1 and S-F1 at every k, and the paired gain over k = 0, for each set of records."""
    rows = []
    for set_name, records in sets.items():
        part = test["record"].isin(records).to_numpy()
        y, groups = test.loc[part, "aami_class"], test.loc[part, "record"]
        counts = resample_counts(len(records), n_resamples, counts_seed)
        for model, by_k in predictions.items():
            names, base = group_confusions(y, by_k[0][part], groups)
            if counts.shape[1] != len(names):
                raise ValueError("every record of the set needs test beats")
            base_point = h1_statistics(base.sum(axis=0))
            for k, pred in by_k.items():
                _, matrices = group_confusions(y, pred[part], groups)
                point = h1_statistics(matrices.sum(axis=0))
                scores = bootstrap_scores(matrices, counts, h1_statistics)
                gains = paired_differences(matrices, base, counts, h1_statistics)
                row = {"set": set_name, "model": model, "k": k, "n_records": len(names)}
                row["n_beats"] = int(matrices.sum())
                for name, i in (("macro_f1", 0), ("s_f1", 2)):
                    low, high, undefined = interval(scores[:, i], level)
                    row |= {
                        name: point[i],
                        f"{name}_ci_low": low,
                        f"{name}_ci_high": high,
                        f"{name}_n_undefined": undefined,
                    }
                    low, high, undefined = interval(gains[:, i], level)
                    row |= {
                        f"{name}_gain": point[i] - base_point[i],
                        f"{name}_gain_ci_low": low,
                        f"{name}_gain_ci_high": high,
                        f"{name}_gain_n_undefined": undefined,
                    }
                rows.append(row)
    return rows


def verdicts(scores: pd.DataFrame, verdict_set: str) -> pd.DataFrame:
    """Supported if the macro-F1 gain interval at k = 100 lies above 0 (standard DS2 only)."""
    rows = scores[(scores["set"] == verdict_set) & (scores["k"] == VERDICT_K)]
    return pd.DataFrame(
        {
            "model": rows["model"],
            "k": VERDICT_K,
            "macro_f1_gain": rows["macro_f1_gain"],
            "ci_low": rows["macro_f1_gain_ci_low"],
            "ci_high": rows["macro_f1_gain_ci_high"],
            "verdict": np.where(rows["macro_f1_gain_ci_low"] > 0, "supported", "not supported"),
        }
    ).reset_index(drop=True)


def per_record_rows(test, predictions, real_k) -> pd.DataFrame:
    """Descriptive: each record's test-beat counts, macro-F1, S-F1 and gain at every k."""
    rows = []
    real = {(r, k): n for r, k, n in real_k[["record", "k", "real_k"]].itertuples(index=False)}
    for record, part in test.groupby("record"):
        index = part.index.to_numpy()
        counts = part["aami_class"].value_counts()
        for model, by_k in predictions.items():
            base = h1_statistics(confusion_matrix(part["aami_class"], by_k[0][index]))
            for k, pred in by_k.items():
                stats = h1_statistics(confusion_matrix(part["aami_class"], pred[index]))
                rows.append(
                    {
                        "record": record,
                        "model": model,
                        "k": k,
                        "real_k": int(real[(record, k)]),
                        **{f"n_{c}": int(counts.get(c, 0)) for c in CLASS_NAMES},
                        "macro_f1": stats[0],
                        "s_f1": stats[2],
                        "macro_f1_gain": stats[0] - base[0],
                        "s_f1_gain": stats[2] - base[2],
                    }
                )
    return pd.DataFrame(rows)


def real_k_summary(real_k: pd.DataFrame) -> pd.DataFrame:
    grouped = real_k.groupby("k")["real_k"]
    return pd.DataFrame(
        {"median": grouped.median(), "min": grouped.min(), "max": grouped.max()}
    ).reset_index()


def score(pred_dir: Path, k_values, temperatures, sets, verdict_set, seed, config) -> dict:
    """Every H3 table, from the saved predictions only."""
    ev = config.evaluation
    test, real_k, logits = load_predictions(pred_dir, k_values)
    predictions = {
        model: {k: predicted_classes(logits[model][k], temperatures[model]) for k in k_values}
        for model in MODELS
    }
    rows = gain_rows(test, predictions, sets, seed, ev.bootstrap_resamples, ev.interval_level)
    scores = pd.DataFrame(rows)
    return {
        "scores": scores,
        "verdicts": verdicts(scores, verdict_set),
        "per_record": per_record_rows(test, predictions, real_k),
        "real_k": real_k_summary(real_k),
    }


def frozen_temperatures(prereg_text: str) -> dict[str, float]:
    """Check every frozen model file and the temperatures; return the causal T per model."""
    temperatures = check_frozen_files(registered_values(prereg_text))
    return {m: temperatures[f"{m}_{PIPELINE}"] for m in MODELS}


def prereg_committed() -> bool:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", "docs/PREREGISTRATION.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return not status.stdout.strip()


def check_holdout_inputs(pred_dir: Path, prereg_text: str, config: Config) -> dict:
    """Refuse unless the pre-registration, git, the frozen files and the saved DS2 files match."""
    check_prereg(prereg_text, frozen_prereg_text())
    if H3_ENTRY_HEADING not in prereg_text:
        raise RuntimeError("the H3 clarifications are not in PREREGISTRATION.md")
    check_git_state()
    if not prereg_committed():
        raise RuntimeError("PREREGISTRATION.md has uncommitted changes")
    run = json.loads((RESULTS_DIR / "final" / "run.json").read_text(encoding="utf-8"))
    if run.get("mlflow_run_id") != FINAL_RUN_ID or run.get("mode") != "final":
        raise RuntimeError("results/final/run.json is not the record of the final run")
    if run["bootstrap_resamples"] != config.evaluation.bootstrap_resamples:
        raise RuntimeError("the number of bootstrap draws differs from the final run")
    for name in SAVED_FILES:
        if sha256_of(pred_dir / name) != run["prediction_files"][name]["sha256"]:
            raise RuntimeError(f"{name} is not the file the final run saved")
    return run


def load_holdout(pred_dir: Path, margin: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The saved DS2 reference beats, scored beats only, with their central windows."""
    table = pd.read_parquet(pred_dir / "ds2_beats.parquet")
    windows = np.load(pred_dir / "ds2_causal_windows.npy")
    return scored_beats(table), central_crop(scored_windows(table, windows), margin)


def predict_all(pred_dir: Path, plan: Plan, pool_windows, patient_windows, config) -> None:
    """Both models' predictions for every record and k, each saved when it is done."""
    torch.set_num_threads(CPU_THREADS)
    save_plan(pred_dir, plan)
    save_logits(pred_dir, "gbm", predict_gbm(plan, config))
    save_logits(pred_dir, "cnn", predict_cnn(plan, pool_windows, patient_windows, config))


def mark_scoring_started(out_dir: Path, pred_dir: Path, about: dict) -> None:
    """Written before the first metric, so a crash during scoring still counts as the run."""
    files = ["test_beats.parquet", "real_k.csv"] + [f"{m}_logits.npz" for m in MODELS]
    marker = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        **about,
        "prediction_sha256": {name: sha256_of(pred_dir / name) for name in files},
    }
    text = json.dumps(marker, indent=1) + "\n"
    (out_dir / "run.json").write_text(text, encoding="utf-8", newline="\n")


def write_tables(tables: dict, out_dir: Path, run_id: str) -> None:
    for name, table in tables.items():
        path = out_dir / f"{name}.csv"
        table.assign(mlflow_run_id=run_id).to_csv(path, index=False, lineterminator="\n")
        mlflow.log_artifact(str(path))


def run_h3(features: pd.DataFrame, windows: np.ndarray, dry_run: bool, config=None) -> None:
    """Predict for every record and k, save, then score; features/windows are DS1 (causal)."""
    config = config or load_config()
    margin = config.signal.shift_margin
    pool = scored_beats(features)
    pool_windows = central_crop(scored_windows(features, windows), margin)
    processed = resolve_data_dir(config) / "processed"
    if dry_run:
        keep = pool["record"].isin(DRY_RUN_RECORDS).to_numpy()
        patients = pool[keep].reset_index(drop=True)
        patient_windows = pool_windows[keep]
        plan = Plan(pool, patients, DRY_RUN_RECORDS, DRY_RUN_K, True, config)
        out_dir, pred_dir = DRY_RUN_OUT_DIR, processed / "h3_dryrun"
        temperatures = frozen_temperatures(PREREG_PATH.read_text(encoding="utf-8"))
        sets = {"dry_run": list(DRY_RUN_RECORDS)}
        verdict_set, seed = "dry_run", config.evaluation.bootstrap_seed
        if out_dir.exists():
            shutil.rmtree(out_dir)
    else:
        out_dir, pred_dir = OUT_DIR, processed / "h3"
        if out_dir.exists() and any(out_dir.iterdir()):
            raise RuntimeError(f"{out_dir} already holds an H3 run; H3 runs once")
        holdout_dir = processed / "holdout"
        prereg_text = PREREG_PATH.read_text(encoding="utf-8")
        run = check_holdout_inputs(holdout_dir, prereg_text, config)
        temperatures = frozen_temperatures(prereg_text)
        patients, patient_windows = load_holdout(holdout_dir, margin)
        records = sorted(patients["record"].unique())
        if records != sorted(DS2):
            raise RuntimeError("the saved table does not hold the 22 DS2 records")
        plan = Plan(pool, patients, records, K_VALUES, False, config)
        sets = {"ds2": records, NO202: [r for r in records if r != "202"]}
        verdict_set, seed = "ds2", run["bootstrap_seeds"]["ds2"]
    out_dir.mkdir(parents=True, exist_ok=True)

    label = "h3-dry-run-ds1-only" if dry_run else "h3"
    with start_run(config, "h3-dry-run" if dry_run else "h3") as active:
        mlflow.set_tag("evaluation", label)
        about = {
            "mode": "dry-run" if dry_run else "h3",
            "mlflow_run_id": active.info.run_id,
            "records": list(plan.records),
            "k_values": list(plan.k_values),
            "temperatures": temperatures,
            "bootstrap_seed": seed,
            "bootstrap_resamples": config.evaluation.bootstrap_resamples,
        }
        mlflow.log_params({k: str(v) for k, v in about.items() if k != "mlflow_run_id"})
        predict_all(pred_dir, plan, pool_windows, patient_windows, config)
        mark_scoring_started(out_dir, pred_dir, about)
        tables = score(pred_dir, plan.k_values, temperatures, sets, verdict_set, seed, config)
        write_tables(tables, out_dir, active.info.run_id)
        for _, row in tables["verdicts"].iterrows():
            mlflow.log_metric(f"{row['model']}_macro_f1_gain_k{VERDICT_K}", row["macro_f1_gain"])
    print(tables["verdicts"].to_string(index=False))
    print(f"h3: MLflow run {active.info.run_id}")
