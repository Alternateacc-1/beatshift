"""Every number the report and the site print, formatted once from the committed results.

Each score names the model it belongs to and the file it comes from, and its text must appear
in docs/RESULTS.md, docs/MODEL_CARD.md or README.md (tests/unit/test_published_numbers.py), so
the report and the site cannot drift from the write-up.
Mean ± SD rows come from MLflow, as in the README figures, because the CSVs round to four
places and a second rounding can change the third. No model is run and nothing is recomputed.

Writes report/numbers.json. The report reads it with Typst's json(), the site builder with
json.load.
"""

import json

import mlflow
import pandas as pd

from ecg.config import REPO_ROOT, RESULTS_DIR
from ecg.readme_figures import number_text

NUMBERS_PATH = REPO_ROOT / "report" / "numbers.json"
MINUS = "−"

MODELS = {
    ("gbm", "offline"): "GBM, offline",
    ("gbm", "causal"): "GBM, causal",
    ("cnn", "offline"): "CNN, offline",
    ("cnn", "causal"): "CNN, causal (served)",
}
TEST_SETS = ("ds2", "ds2_no202", "ds2_no232", "ds2_no213", "ds2_detected", "incart")

# Published by others; quoted, never computed here.
EXTERNAL = {
    "ext.preprint_macro_f1": {
        "text": "0.58",
        "model": "XGBoost (Alforja & Aban)",
        "source": "Alforja & Aban, medRxiv 2026, Table 4",
    },
    "ext.preprint_interval": {
        "text": "0.49–0.67",
        "model": "XGBoost (Alforja & Aban)",
        "source": "Alforja & Aban, medRxiv 2026, Table 4",
    },
}


def read_csv(path) -> pd.DataFrame:
    """Exact parsing: pandas' default float parser can be one unit off in the last place, which
    flips the rounding of a value such as 0.0145."""
    return pd.read_csv(path, float_precision="round_trip")


def signed(x: float, plus: bool = False) -> str:
    """number_text with a true minus sign, and a plus sign on request."""
    text = number_text(x).replace("-", MINUS)
    return f"+{text}" if plus and x >= 0 else text


def interval(value: float, low: float, high: float, plus: bool = False) -> str:
    return f"{signed(value, plus)} [{signed(low)}, {signed(high)}]"


def gain_interval(row: pd.Series) -> str:
    return interval(
        row["macro_f1_gain"], row["macro_f1_gain_ci_low"], row["macro_f1_gain_ci_high"], True
    )


def grouped(n: float) -> str:
    return f"{int(n):,}"


def entry(text: str, model: str | None, source: str, run_id: str | None = None) -> dict:
    return {"text": text, "model": model, "source": source, "mlflow_run_id": run_id}


def _relative(path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def seed_summary(path) -> tuple[dict, str]:
    """Mean and SD over seeds of macro-F1 (4 and 3 classes), from the run the CSV names."""
    run_id = read_csv(path)["mlflow_run_id"].iloc[0]
    mlflow.set_tracking_uri(f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
    return mlflow.get_run(run_id).data.metrics, run_id


def development_numbers() -> dict:
    out = {}
    path = RESULTS_DIR / "development" / "leaky.csv"
    m, run = seed_summary(path)
    text = f"{m['macro_f1_mean']:.3f} ± {m['macro_f1_sd']:.3f}"
    out["leaky.gbm_offline.macro_f1"] = entry(text, "GBM, offline", _relative(path), run)
    variants = [*MODELS, ("cnn", "offline_noaug")]
    for model, pipeline in variants:
        path = RESULTS_DIR / "cv" / f"cv_{model}_{pipeline}.csv"
        m, run = seed_summary(path)
        name = MODELS.get((model, pipeline), "CNN, offline, no augmentation")
        for metric in ("macro_f1", "macro_f1_nsv"):
            text = f"{m[f'{metric}_mean']:.3f} ± {m[f'{metric}_sd']:.3f}"
            out[f"cv.{model}_{pipeline}.{metric}"] = entry(text, name, _relative(path), run)
    return out


def final_numbers() -> dict:
    out = {}
    path = RESULTS_DIR / "final" / "scores.csv"
    scores = read_csv(path)
    source = _relative(path)
    for _, row in scores.iterrows():
        key = f"{row['set']}.{row['model']}_{row['pipeline']}"
        name = MODELS[(row["model"], row["pipeline"])]
        run = row["mlflow_run_id"]
        for metric in ("macro_f1", "macro_f1_nsv"):
            text = interval(row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"])
            out[f"{key}.{metric}"] = entry(text, name, source, run)
        if row["set"] in ("ds2", "incart"):
            for cls in ("S", "V"):
                text = f"{row[f'{cls}_se']:.3f} / {row[f'{cls}_ppv']:.3f}"
                out[f"{key}.{cls}_se_ppv"] = entry(text, name, source, run)
            out[f"{key}.F_f1"] = entry(f"{row['F_f1']:.3f}", name, source, run)
    ds2 = scores[(scores["set"] == "ds2")].iloc[0]
    incart = scores[(scores["set"] == "incart")].iloc[0]
    out["ds2.n_beats"] = entry(grouped(ds2["n_beats"]), None, source)
    out["incart.n_beats"] = entry(grouped(incart["n_beats"]), None, source)
    return out


def hypothesis_numbers() -> dict:
    out = {}
    path = RESULTS_DIR / "final" / "h1.csv"
    for _, row in read_csv(path).iterrows():
        name = MODELS[(row["model"], "causal")].removesuffix(" (served)")
        name = f"{name.split(',')[0]}, causal minus offline"
        run = row["mlflow_run_id"]
        for metric in ("macro_f1_diff", "S_f1_diff"):
            text = interval(row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"])
            out[f"h1.{row['model']}.{metric}"] = entry(text, name, _relative(path), run)
        out[f"h1.{row['model']}.verdict"] = entry(row["verdict"], name, _relative(path), run)
    path = RESULTS_DIR / "final" / "h2.csv"
    row = read_csv(path).iloc[0]
    name = "offline GBM drop minus offline CNN drop"
    text = interval(row["delta"], row["delta_ci_low"], row["delta_ci_high"])
    out["h2.delta"] = entry(text, name, _relative(path), row["mlflow_run_id"])
    for model in ("gbm", "cnn"):
        out[f"h2.drop_{model}"] = entry(
            signed(row[f"drop_{model}"]), MODELS[(model, "offline")], _relative(path)
        )
    path = RESULTS_DIR / "h3" / "scores.csv"
    h3 = read_csv(path)
    for model in ("gbm", "cnn"):
        name = MODELS[(model, "causal")].removesuffix(" (served)") + ", adapted"
        rows = h3[(h3["set"] == "ds2") & (h3["model"] == model)].set_index("k")
        run = rows["mlflow_run_id"].iloc[0]
        for k in (0, 100):
            text = signed(rows.loc[k, "macro_f1"])
            out[f"h3.{model}.f1_k{k}"] = entry(text, name, _relative(path), run)
        r = rows.loc[100]
        text = interval(
            r["macro_f1_gain"], r["macro_f1_gain_ci_low"], r["macro_f1_gain_ci_high"], True
        )
        out[f"h3.{model}.gain_k100"] = entry(text, name, _relative(path), run)
    path = RESULTS_DIR / "h3" / "verdicts.csv"
    for _, row in read_csv(path).iterrows():
        name = MODELS[(row["model"], "causal")].removesuffix(" (served)") + ", adapted"
        out[f"h3.{row['model']}.verdict"] = entry(
            row["verdict"], name, _relative(path), row["mlflow_run_id"]
        )
    path = RESULTS_DIR / "analysis" / "h3_breakdown.csv"
    breakdown = read_csv(path)
    for model in ("gbm", "cnn"):
        name = MODELS[(model, "causal")].removesuffix(" (served)") + ", adapted"
        pick = (breakdown["set"] == "ds2_no232") & (breakdown["model"] == model)
        r = breakdown[pick & (breakdown["k"] == 100)].iloc[0]
        text = interval(
            r["macro_f1_gain"], r["macro_f1_gain_ci_low"], r["macro_f1_gain_ci_high"], True
        )
        out[f"h3.{model}.gain_k100_no232"] = entry(text, name, _relative(path), r["mlflow_run_id"])
    return out


def dataset_numbers() -> dict:
    out = {}
    path = RESULTS_DIR / "dataset" / "class_counts.csv"
    for _, row in read_csv(path).iterrows():
        for cls in ("N", "S", "V", "F", "Q"):
            out[f"counts.{row['split']}.{cls}"] = entry(grouped(row[cls]), None, _relative(path))
    return out


def analysis_numbers() -> dict:
    out = {}
    path = RESULTS_DIR / "analysis" / "s_rr_ds2.csv"
    table = read_csv(path).set_index("group")
    run = table["mlflow_run_id"].iloc[0]
    rec232 = table.loc["DS2 S beats, record 232"]
    other = table.loc["DS2 S beats, other records"]
    out["s232.n_beats"] = entry(grouped(rec232["n_beats"]), None, _relative(path), run)
    total = rec232["n_beats"] + other["n_beats"]
    out["s_ds2.n_beats"] = entry(grouped(total), None, _relative(path), run)
    share = f"{100 * rec232['n_beats'] / total:.0f} %"
    out["s232.share"] = entry(share, None, _relative(path), run)
    for model, column in (("gbm", "gbm_offline_predicted_S"), ("cnn", "cnn_offline_predicted_S")):
        text = f"{100 * rec232[column]:.1f} %"
        out[f"s232.{model}_offline_calls_s"] = entry(
            text, MODELS[(model, "offline")], _relative(path), run
        )
    path = RESULTS_DIR / "uncertainty" / "conformal.csv"
    conformal = read_csv(path)
    for test_set in ("ds2", "incart"):
        pick = (
            (conformal["set"] == test_set)
            & (conformal["key"] == "cnn_causal")
            & (conformal["method"] == "marginal")
        )
        row = conformal[pick].iloc[0]
        name, run = MODELS[("cnn", "causal")], row["mlflow_run_id"]
        text = interval(row["coverage"], row["coverage_ci_low"], row["coverage_ci_high"])
        out[f"conformal.{test_set}.coverage"] = entry(text, name, _relative(path), run)
        out[f"conformal.{test_set}.coverage_S"] = entry(
            f"{row['coverage_S']:.3f}", name, _relative(path), run
        )
    return out


def noise_numbers() -> dict:
    """Noise study (Stage 2, DS1 out-of-fold): N, S, V macro-F1 mean ± SD over seeds."""
    path = RESULTS_DIR / "stage2" / "noise_scores.csv"
    if not path.exists():
        return {}
    out = {}
    for _, row in read_csv(path).iterrows():
        level = "clean" if row["noise"] == "clean" else f"{row['noise']}_{int(row['snr_db'])}"
        name = MODELS[(row["model"], row["pipeline"])]
        text = f"{row['macro_f1_nsv_mean']:.3f} ± {row['macro_f1_nsv_sd']:.3f}"
        key = f"noise.{level}.{row['model']}_{row['pipeline']}.macro_f1_nsv"
        out[key] = entry(text, name, _relative(path), row["mlflow_run_id"])
    return out


def collect() -> dict:
    """Every published number, keyed by name, in a stable order."""
    numbers = {
        **dataset_numbers(),
        **development_numbers(),
        **final_numbers(),
        **hypothesis_numbers(),
        **analysis_numbers(),
        **noise_numbers(),
        **EXTERNAL,
    }
    return dict(sorted(numbers.items()))


def run_published_numbers() -> None:
    """Write report/numbers.json."""
    NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(collect(), indent=1, ensure_ascii=False) + "\n"
    NUMBERS_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"published numbers: {NUMBERS_PATH.relative_to(REPO_ROOT).as_posix()}")
