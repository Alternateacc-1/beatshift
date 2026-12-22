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
import re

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
# The nine ensembles of the SVDB test, named as in docs/RESULTS.md (Stage 2).
STAGE2_MODELS = {
    **{f"{model}_{pipeline}": name for (model, pipeline), name in MODELS.items()},
    "gbm_offline_rr2": "GBM, offline, B2",
    "gbm_causal_rr2": "GBM, causal, B2",
    "cnn_causal_rr2": "CNN, causal, B2",
    "cnn_causal_train2": "CNN, causal, B1",
    "cnn_causal_train2_rr2": "CNN, causal, B1 and B2",
}
SVDB_ENSEMBLES = ["gbm_causal", "gbm_causal_rr2", "cnn_causal"]
CLASSES = ("N", "S", "V", "F")
TEST_SETS = ("ds2", "ds2_no202", "ds2_no232", "ds2_no213", "ds2_detected", "incart")

# F1 on S and V beats of DS2 that others report, as in the comparison table of docs/RESULTS.md.
FROM_RECALL = "worked out from the reported recall and precision by Alforja & Aban 2026"
PUBLISHED_F1 = [
    ("dechazal", "linear discriminants (de Chazal 2004)", FROM_RECALL, "0.511", "0.797"),
    ("mondejar", "SVMs (Mondéjar-Guerra 2019)", FROM_RECALL, "0.607", "0.943"),
    (
        "saenz",
        "random forest (Saenz-Cogollo 2020)",
        "Saenz-Cogollo & Agelli 2020",
        "0.731",
        "0.909",
    ),
    ("alforja", "XGBoost (Alforja & Aban)", "Alforja & Aban, medRxiv 2026", "0.199", "0.954"),
]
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
    **{
        f"ext.{key}.{cls}_f1": {"text": text, "model": model, "source": source}
        for key, model, source, *scores in PUBLISHED_F1
        for cls, text in zip(("S", "V"), scores, strict=True)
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
        if row["set"] == "ds2":
            for cls in ("S", "V"):
                out[f"{key}.{cls}_f1"] = entry(f"{row[f'{cls}_f1']:.3f}", name, source, run)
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


def fusion_numbers() -> dict:
    """Scored F beats in DS1, and how many of them come from record 208."""
    path = RESULTS_DIR / "dataset" / "edge_drops.csv"
    drops = read_csv(path).set_index(["split", "class"])
    kept = drops.loc[("DS1", "F"), "kept"]
    # No results file counts scored beats per record, so 371 is read from the write-up.
    write_up = REPO_ROOT / "docs" / "RESULTS.md"
    text = write_up.read_text(encoding="utf-8")
    of_208 = re.search(rf"(\d+) of the {kept} scored DS1 F beats are from record 208", text)[1]
    return {
        "f_ds1.n_beats": entry(grouped(kept), None, _relative(path)),
        "f208.n_beats": entry(of_208, None, _relative(write_up)),
    }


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
            interval(row["coverage_S"], row["coverage_S_ci_low"], row["coverage_S_ci_high"]),
            name,
            _relative(path),
            run,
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


def stage2_development_numbers() -> dict:
    """B1 and B2 (Stage 2): DS1 cross-validation, mean ± SD over seeds."""
    out = {}
    for ensemble in ("cnn_causal_train2", "cnn_causal_rr2", "gbm_causal_rr2", "gbm_offline_rr2"):
        path = RESULTS_DIR / "cv" / "stage2" / f"cv_{ensemble}.csv"
        m, run = seed_summary(path)
        for metric in ("macro_f1", "macro_f1_nsv"):
            text = f"{m[f'{metric}_mean']:.3f} ± {m[f'{metric}_sd']:.3f}"
            out[f"cv.{ensemble}.{metric}"] = entry(
                text, STAGE2_MODELS[ensemble], _relative(path), run
            )
    return out


def beat_type_numbers() -> dict:
    """F1 of each beat type behind every score the site draws as a circle, to four places."""
    out = {}

    def add(test: str, ensemble: str, values, source: str, run: str, name: str | None = None):
        for cls, value in values.items():
            key = f"types.{test}.{ensemble}.{cls}"
            out[key] = entry(f"{value:.4f}", name or STAGE2_MODELS[ensemble], source, run)

    for test, ensemble, path in (
        ("leaky", "gbm_offline", RESULTS_DIR / "development" / "leaky.csv"),
        ("cv", "gbm_offline", RESULTS_DIR / "cv" / "cv_gbm_offline.csv"),
        ("cv", "cnn_causal", RESULTS_DIR / "cv" / "cv_cnn_causal.csv"),
    ):
        means, run = seed_summary(path)
        add(test, ensemble, {c: means[f"{c}_f1_mean"] for c in CLASSES}, _relative(path), run)

    path = RESULTS_DIR / "final" / "scores.csv"
    table = read_csv(path).set_index(["set", "model", "pipeline"])
    for test in ("ds2", "incart"):
        for model, pipeline in MODELS:
            row = table.loc[(test, model, pipeline)]
            values = {c: row[f"{c}_f1"] for c in CLASSES}
            add(test, f"{model}_{pipeline}", values, _relative(path), row["mlflow_run_id"])

    path = RESULTS_DIR / "stage2" / "svdb" / "scores.csv"
    table = read_csv(path)
    table = table[table["set"] == "reference"].set_index("ensemble")
    for ensemble in ("gbm_offline", *SVDB_ENSEMBLES):
        row = table.loc[ensemble]
        values = {c: row[f"{c}_f1"] for c in CLASSES}
        add("svdb", ensemble, values, _relative(path), row["mlflow_run_id"])

    path = RESULTS_DIR / "analysis" / "h3_breakdown.csv"
    table = read_csv(path)
    table = table[table["set"] == "ds2"].set_index(["model", "k"])
    for model in ("gbm", "cnn"):
        for k in (0, 100):
            row = table.loc[(model, k)]
            values = {c: row[f"f1_{c}"] for c in CLASSES}
            name = MODELS[(model, "causal")].removesuffix(" (served)") + ", adapted"
            source, run = _relative(path), row["mlflow_run_id"]
            add(f"h3_k{k}", f"{model}_causal", values, source, run, name)
    return out


def counted_numbers() -> dict:
    """Counts of the saved predictions made afterwards for the site (ecg/site_scenes.py)."""
    path = RESULTS_DIR / "analysis" / "site_counts.json"
    counts, source = json.loads(path.read_text(encoding="utf-8")), _relative(path)
    out = {}

    def run_of(folder: str) -> str:
        run_file = RESULTS_DIR / folder / "run.json"
        return json.loads(run_file.read_text(encoding="utf-8"))["mlflow_run_id"]

    name, run = MODELS[("cnn", "causal")], read_csv(RESULTS_DIR / "final" / "scores.csv")
    run = run["mlflow_run_id"].iloc[0]
    served = counts["served_network_on_the_test_half"]
    classes, matrix = served["classes"], served["matrix"]
    said = [sum(row[k] for row in matrix) for k in range(len(classes))]
    for k, (true, row) in enumerate(zip(classes, matrix, strict=True)):
        for label, n in zip(classes, row, strict=True):
            out[f"matrix.{true}.{label}"] = entry(grouped(n), name, source, run)
        out[f"true.{true}"] = entry(grouped(sum(row)), None, source, run)
        out[f"found.{true}"] = entry(f"{100 * row[k] / sum(row):.0f} %", name, source, run)
        out[f"right.{true}"] = entry(f"{100 * row[k] / said[k]:.0f} %", name, source, run)
    early = served["early"]
    for key in ("unsure", "sure_and_wrong"):
        share = f"{100 * early[key] / early['n']:.0f} %"
        out[f"early.{key}"] = entry(share, name, source, run)
    for key in ("missed", "missed_in_232"):
        out[f"early.{key}"] = entry(grouped(early[key]), name, source, run)
    of_patient, of_others = early["n_in_232"], early["n"] - early["n_in_232"]
    found_patient = of_patient - early["missed_in_232"]
    found_others = early["n"] - early["missed"] - found_patient
    for group, found, n in (
        ("232", found_patient, of_patient),
        ("others", found_others, of_others),
    ):
        out[f"early_{group}.found"] = entry(grouped(found), name, source, run)
        out[f"early_{group}.share"] = entry(f"{100 * found / n:.0f} %", name, source, run)
        out[f"early_{group}.missed_share"] = entry(
            f"{100 * (n - found) / n:.0f} %", name, source, run
        )
        out[f"early_{group}.n_beats"] = entry(grouped(n), None, source, run)

    mistakes = served["mistakes"]
    n_wrong, n_all = (sum(m[part] for m in mistakes.values()) for part in ("wrong", "n"))
    out["mistakes.all"] = entry(grouped(n_wrong), name, source, run)
    right_share = f"{100 * (1 - n_wrong / n_all):.0f} %"
    out["mistakes.right_share"] = entry(right_share, name, source, run)
    always_normal = f"{100 * sum(matrix[0]) / n_all:.0f} %"
    out["mistakes.always_normal"] = entry(always_normal, 'always "normal"', source, run)
    five = sorted(mistakes, key=lambda record: -mistakes[record]["wrong"])[:5]
    share = f"{100 * sum(mistakes[r]['wrong'] for r in five) / n_wrong:.0f} %"
    out["mistakes.five_share"] = entry(share, name, source, run)
    for record in five:
        out[f"mistakes.{record}"] = entry(grouped(mistakes[record]["wrong"]), name, source, run)
        out[f"beats.{record}"] = entry(grouped(mistakes[record]["n"]), None, source, run)
    minute = counts["minutes_shown"]["232"]
    out["minute.232.wrong"] = entry(grouped(minute["wrong"]), name, source, run)
    out["minute.232.n"] = entry(grouped(minute["n"]), None, source, run)
    out["f213.n_beats"] = entry(grouped(served["fusion"]["in_213"]), None, source, run)
    out["f_ds2.n_beats"] = entry(grouped(served["fusion"]["n"]), None, source, run)

    run = run_of("h3")
    name = MODELS[("gbm", "causal")] + ", adapted"
    patient = counts["trees_on_232_after_minute_5"]
    for key in ("found_before", "found_after", "false_before", "false_after"):
        out[f"p232.{key}"] = entry(grouped(patient[key]), name, source, run)
    for key in ("early", "other"):
        out[f"p232.{key}"] = entry(grouped(patient[key]), None, source, run)
    timing = counts["early_beat_timing_after_minute_5"]
    for group, short in (("232", "s232_late"), ("others", "s_others_late")):
        out[f"{short}.n_beats"] = entry(grouped(timing[group]["n"]), None, source)
        for measure, column in (("last_ten", "local"), ("so_far", "rec")):
            median = timing[group][f"causal_rr_prev_{column}"]["median"]
            out[f"{short}.{measure}"] = entry(f"{median:.2f}", None, source)

    gaps = counts["median_gap_before_a_beat_s"]
    for record, cls in (("100", "N"), ("100", "S"), ("232", "S")):
        out[f"gap.{record}.{cls}"] = entry(f"{gaps[record][cls]:.2f} s", None, source)
    shown_gap = counts["strips_shown"]["100"]["gap_before_early_s"][0]
    out["gap.shown.100"] = entry(f"{shown_gap:.2f} s", None, source)
    inside = counts["inside_one_network"]
    name = f"one member of CNN, causal (served): {inside['network']}"
    for cls, chance in inside["answer"].items():
        out[f"inside.answer.{cls}"] = entry(f"{chance:.3f}", name, source)
    for beat in ("ventricular", "normal"):
        for k, peak in enumerate(inside[f"peak_{beat}"]):
            out[f"inside.peak_{beat}.{k + 1}"] = entry(f"{peak:.2f}", name, source)
    out["inside.gap"] = entry(f"{inside['gap_s']:.2f} s", None, source)
    out["inside.last_ten"] = entry(f"{inside['last_ten_s']:.2f} s", None, source)
    return out


def size_numbers() -> dict:
    """Size and speed of the served network, from the benchmark."""
    path = RESULTS_DIR / "development" / "benchmark.csv"
    table = read_csv(path)
    table = table[table["model"] == "cnn_causal"].set_index("measure")
    name, run = MODELS[("cnn", "causal")], table["mlflow_run_id"].iloc[0]
    size = f"{table.loc['file_kb', 'value'] / 1000:.1f} MB"
    return {"size.cnn_causal.file": entry(size, name, _relative(path), run)}


def svdb_numbers() -> dict:
    """The registered SVDB test (H4): the two H4 models, the served CNN and all differences.

    scores.csv holds four decimals, so a value ending in 5 could round the wrong way here. The
    tables in docs/RESULTS.md were rounded from the unrounded scores, and a test compares every
    number below with its cell there.
    """
    out = {}
    path = RESULTS_DIR / "stage2" / "svdb" / "scores.csv"
    scores = read_csv(path)
    source, run = _relative(path), scores["mlflow_run_id"].iloc[0]
    names = {"reference": "svdb", "detected": "svdb_detected"}
    for _, row in scores[scores["ensemble"].isin(SVDB_ENSEMBLES)].iterrows():
        key = f"{names[row['set']]}.{row['ensemble']}"
        name = STAGE2_MODELS[row["ensemble"]]
        for metric in ("macro_f1", "macro_f1_nsv"):
            text = interval(row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"])
            out[f"{key}.{metric}"] = entry(text, name, source, run)
        for cls in ("S", "V"):
            text = f"{row[f'{cls}_se']:.3f} / {row[f'{cls}_ppv']:.3f}"
            out[f"{key}.{cls}_se_ppv"] = entry(text, name, source, run)
    # The offline GBM's 0.5325 in scores.csv is such a value, so its row comes from the write-up.
    write_up = (REPO_ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    row = write_up.partition("### Scores on reference beats")[2].partition("| GBM, offline (v1) |")[
        2
    ]
    for metric, text in zip(("macro_f1_nsv", "macro_f1"), row.split("|")[:2], strict=True):
        out[f"svdb.gbm_offline.{metric}"] = entry(
            text.strip(), MODELS[("gbm", "offline")], source, run
        )
    first = scores[scores["set"] == "reference"].iloc[0]
    out["counts.SVDB.scored"] = entry(grouped(first["n_beats"]), None, source, run)
    for cls in ("N", "S", "V", "F"):
        out[f"counts.SVDB.{cls}"] = entry(grouped(first[f"{cls}_support"]), None, source, run)

    path = RESULTS_DIR / "stage2" / "svdb" / "h4.csv"
    for _, row in read_csv(path).iterrows():
        name = f"{STAGE2_MODELS[row['new']]} minus v1"
        text = interval(row["delta_macro_f1_nsv"], row["ci_low"], row["ci_high"])
        out[f"h4.{row['new']}.diff"] = entry(text, name, _relative(path), run)
        out[f"h4.{row['new']}.verdict"] = entry(row["decision"], name, _relative(path), run)
    return out


def followup_numbers() -> dict:
    """Why H4 was inconclusive (exploratory): S beats by what the record reference shows."""
    folder = RESULTS_DIR / "stage2" / "svdb_followup"
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))["mlflow_run_id"]
    path = folder / "s_groups.csv"
    groups = read_csv(path)
    groups = groups[groups["old"] == "gbm_causal"].set_index("group")
    hidden = groups[groups.index.str.startswith("hidden")]
    visible = groups.loc["premature, visible in v1"]
    revealed = groups.loc["hidden, revealed by B2"]
    n_s = groups["n_s"].sum()
    counts = {
        "s_hidden": hidden["n_s"].sum(),
        "s_revealed": revealed["n_s"],
        "s_revealed_right": revealed["new_right"],
        "s_right_v1": groups["old_right"].sum(),
        "s_right_b2": groups["new_right"].sum(),
    }
    source = _relative(path)
    out = {f"followup.{k}": entry(grouped(v), None, source, run) for k, v in counts.items()}
    share = f"{100 * counts['s_hidden'] / n_s:.1f} %"
    out["followup.s_hidden_share"] = entry(share, None, source, run)
    missed = n_s - groups["old_right"].sum()
    if round(3 * (visible["n_s"] - visible["old_right"]) / missed) != 2:
        raise RuntimeError("the write-up's 'two thirds of the missed S beats' no longer holds")

    path = folder / "per_record.csv"
    rec232 = read_csv(path).set_index("set").loc["DS2 record 232"]
    share = f"{100 * rec232['n_s_hidden'] / rec232['n_s']:.0f} %"
    out["followup.s232_hidden_share"] = entry(share, None, _relative(path), run)
    return out


def collect() -> dict:
    """Every published number, keyed by name, in a stable order."""
    numbers = {
        **dataset_numbers(),
        **fusion_numbers(),
        **development_numbers(),
        **final_numbers(),
        **hypothesis_numbers(),
        **analysis_numbers(),
        **noise_numbers(),
        **stage2_development_numbers(),
        **svdb_numbers(),
        **followup_numbers(),
        **counted_numbers(),
        **beat_type_numbers(),
        **size_numbers(),
        **EXTERNAL,
    }
    return dict(sorted(numbers.items()))


def run_published_numbers() -> None:
    """Write report/numbers.json."""
    NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(collect(), indent=1, ensure_ascii=False) + "\n"
    NUMBERS_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"published numbers: {NUMBERS_PATH.relative_to(REPO_ROOT).as_posix()}")
