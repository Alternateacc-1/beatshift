"""Per-class F1 and the gain without record 232, from the saved H3 predictions.

Added at review, not registered: descriptive only. Nothing is refitted. The predictions,
temperatures and bootstrap draws are the ones the H3 run used, checked against its
run.json, and the macro-F1 rows are checked against the locked H3 scores.
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from ecg import plots
from ecg.bootstrap import (
    bootstrap_scores,
    group_confusions,
    paired_differences,
    resample_counts,
)
from ecg.config import REPO_ROOT, RESULTS_DIR, load_config, resolve_data_dir
from ecg.data.download import sha256_of
from ecg.evaluate import h1_statistics, interval
from ecg.h3 import (
    K_VALUES,
    MODELS,
    OUT_DIR,
    VERDICT_K,
    load_predictions,
    predicted_classes,
)
from ecg.tracking import start_run

STATISTICS = ("macro_f1", "f1_N", "f1_S", "f1_V", "f1_F")  # h1_statistics order
WITHOUT_232 = "ds2_no232"
OUT_PATH = RESULTS_DIR / "analysis" / "h3_breakdown.csv"
FIGURE_PATH = REPO_ROOT / "reports" / "figures" / "h3_f1_vs_k.png"
FIGURE_NOTE = (
    "Bands: 95% record-bootstrap intervals of macro-F1 on DS2 (the gains over k = 0 are paired "
    "and have narrower intervals). Dashed: DS2 without record 232 (added at review, not "
    "registered). The verdict is registered at k = 100 only."
)


def breakdown_rows(test, predictions, sets, seed, n_resamples, level) -> list[dict]:
    """Every statistic at every k with its interval, and the paired macro-F1 gain over k = 0."""
    rows = []
    for set_name, records in sets.items():
        part = test["record"].isin(records).to_numpy()
        y, groups = test.loc[part, "aami_class"], test.loc[part, "record"]
        counts = resample_counts(len(records), n_resamples, seed)
        for model, by_k in predictions.items():
            names, base = group_confusions(y, by_k[0][part], groups)
            if counts.shape[1] != len(names):
                raise ValueError("every record of the set needs test beats")
            base_macro = h1_statistics(base.sum(axis=0))[0]
            for k, pred in by_k.items():
                _, matrices = group_confusions(y, pred[part], groups)
                point = h1_statistics(matrices.sum(axis=0))
                scores = bootstrap_scores(matrices, counts, h1_statistics)
                gains = paired_differences(matrices, base, counts, h1_statistics)
                row = {"set": set_name, "model": model, "k": k, "n_records": len(names)}
                row["n_beats"] = int(matrices.sum())
                for i, name in enumerate(STATISTICS):
                    low, high, undefined = interval(scores[:, i], level)
                    row |= {
                        name: point[i],
                        f"{name}_ci_low": low,
                        f"{name}_ci_high": high,
                        f"{name}_n_undefined": undefined,
                    }
                low, high, undefined = interval(gains[:, 0], level)
                row |= {
                    "macro_f1_gain": point[0] - base_macro,
                    "macro_f1_gain_ci_low": low,
                    "macro_f1_gain_ci_high": high,
                    "macro_f1_gain_n_undefined": undefined,
                }
                rows.append(row)
    return rows


def check_saved_predictions(pred_dir: Path, run: dict) -> None:
    """Refuse unless the saved predictions are the ones the H3 run scored."""
    for name, expected in run["prediction_sha256"].items():
        if sha256_of(pred_dir / name) != expected:
            raise RuntimeError(f"{name} is not the file the H3 run scored")


def check_against_h3(table: pd.DataFrame, h3_scores: pd.DataFrame) -> None:
    """The standard DS2 macro-F1 rows must reproduce the locked H3 scores."""
    columns = ["macro_f1", "macro_f1_gain", "macro_f1_gain_ci_low", "macro_f1_gain_ci_high"]
    ours = table[table["set"] == "ds2"].set_index(["model", "k"])[columns]
    theirs = h3_scores[h3_scores["set"] == "ds2"].set_index(["model", "k"])[columns]
    if not np.allclose(ours.loc[theirs.index].to_numpy(), theirs.to_numpy(), rtol=0, atol=1e-12):
        raise RuntimeError("the breakdown does not reproduce results/h3/scores.csv")


def run_h3_breakdown(config=None) -> None:
    """Write results/analysis/h3_breakdown.csv from the saved H3 predictions."""
    config = config or load_config()
    run = json.loads((OUT_DIR / "run.json").read_text(encoding="utf-8"))
    pred_dir = resolve_data_dir(config) / "processed" / "h3"
    check_saved_predictions(pred_dir, run)
    test, _, logits = load_predictions(pred_dir, K_VALUES)
    temperatures = run["temperatures"]
    predictions = {
        model: {k: predicted_classes(logits[model][k], temperatures[model]) for k in K_VALUES}
        for model in MODELS
    }
    records = run["records"]
    sets = {"ds2": records, WITHOUT_232: [r for r in records if r != "232"]}
    level = config.evaluation.interval_level
    rows = breakdown_rows(
        test, predictions, sets, run["bootstrap_seed"], run["bootstrap_resamples"], level
    )
    table = pd.DataFrame(rows)
    check_against_h3(table, pd.read_csv(OUT_DIR / "scores.csv"))

    with start_run(config, "h3-breakdown") as active:
        mlflow.set_tag("evaluation", "h3-breakdown-added-at-review")
        mlflow.log_param("h3_run_id", run["mlflow_run_id"])
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        table = table.assign(mlflow_run_id=active.info.run_id)
        table.to_csv(OUT_PATH, index=False, lineterminator="\n")
        mlflow.log_artifact(str(OUT_PATH))
    print(f"h3-breakdown: {OUT_PATH}, MLflow run {active.info.run_id}")


def run_h3_figure() -> None:
    """Draw reports/figures/h3_f1_vs_k.png from results/analysis/h3_breakdown.csv only."""
    table = pd.read_csv(OUT_PATH)
    sets = {"ds2": "DS2", WITHOUT_232: "DS2 without 232"}
    plots.h3_figure(table, sets, VERDICT_K, FIGURE_NOTE, FIGURE_PATH)
    print(f"h3-figure: {FIGURE_PATH}")
