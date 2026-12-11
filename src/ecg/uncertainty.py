"""Conformal sets and OOD flags on the saved final-evaluation outputs: python -m ecg uncertainty.

Phase 7 (pre-registration, Deviations point 13). Nothing is fitted and no model is loaded:
probabilities come from the per-member logits that final-eval saved, thresholds and bands
from the two DS1-fitted files frozen in the pre-registration, each input checked against
its SHA-256. The same table functions run on the DS1 out-of-fold predictions in the DS1
check (python -m ecg uncertainty --ds1-check), which must reproduce the frozen DS1 tables.
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from ecg import plots
from ecg.bootstrap import resample_counts
from ecg.config import REPO_ROOT, RESULTS_DIR, Config, load_config, resolve_data_dir
from ecg.conformal import class_index, prediction_sets
from ecg.data.download import sha256_of
from ecg.data.labels import SCORED_CLASSES
from ecg.evaluate import ensemble_predictions, interval
from ecg.final_eval import (
    FITTED_FILES,
    INCART_SEED_OFFSET,
    LEAVE_OUT,
    check_files,
    check_prereg,
    frozen_prereg_text,
    registered_values,
)
from ecg.metrics import confusion_matrix, macro_f1, per_class_metrics
from ecg.ood import SIGNALS, out_of_range
from ecg.tracking import start_run

FINAL_DIR = RESULTS_DIR / "final"
OUT_DIR = RESULTS_DIR / "uncertainty"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
PREREG_PATH = REPO_ROOT / "docs" / "PREREGISTRATION.md"
FINAL_RUN_ID = "dd86afc98d3948dd8ed9a01483ec23ed"
SAVED_FILES = ("ds2_beats.parquet", "ds2_logits.npz", "incart_beats.parquet", "incart_logits.npz")
CNN_KEYS = ("cnn_causal", "cnn_offline")
METHODS = ("marginal", "mondrian")
# Abstain-curve cutoffs on the top ensemble probability: 0.25 to 0.99 in steps of 0.01.
CUTOFFS = np.arange(25, 100) / 100
NO202 = "ds2_no202"
CLASS_NAMES = np.array(SCORED_CLASSES)
CURVE_NOTE = (
    "Only the marked point (cutoff 1 - q, marginal LAC) carries the conformal coverage "
    "guarantee, and only for data exchangeable with DS1; the test sets are not. "
    "The rest of each curve is descriptive. Dashed: the kept beats have lost at least one "
    "class, and macro-F1 is then the mean over the classes left, so it rises for that reason alone."
)


def beat_table(sets: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Per-beat counts that sum to the set statistics (an empty set is a miss)."""
    covered = sets[np.arange(len(y)), y]
    sizes = sets.sum(axis=1)
    table = pd.DataFrame(
        {
            "n": np.ones(len(y)),
            "covered": covered,
            "size": sizes,
            "empty": sizes == 0,
            "singleton": sizes == 1,
            "multi": sizes > 1,
        }
    )
    for c, name in enumerate(CLASS_NAMES):
        of_class = y == c
        table[f"n_{name}"] = of_class
        table[f"covered_{name}"] = covered & of_class
        table[f"empty_{name}"] = (sizes == 0) & of_class
        table[f"wrong_singleton_{name}"] = (sizes == 1) & ~covered & of_class
    return table.astype(float)


def set_statistics(sums: pd.DataFrame) -> pd.DataFrame:
    """Coverage, per-class coverage, mean set size and set-size shares from summed beat tables.

    Each row of sums is one collection of beats (all beats, one record, one resample). For
    the true beats of each class it also gives the share with an empty set (low-confidence)
    and with a single wrong class (confidently wrong). Per-class values are NaN where the
    collection has no beats of that class.
    """
    out = pd.DataFrame(index=sums.index)
    out["coverage"] = sums["covered"] / sums["n"]
    for name in CLASS_NAMES:
        present = sums[f"n_{name}"] > 0
        out[f"coverage_{name}"] = (sums[f"covered_{name}"] / sums[f"n_{name}"]).where(present)
        for kind in ("empty", "wrong_singleton"):
            share = sums[f"{kind}_{name}"] / sums[f"n_{name}"]
            out[f"share_{name}_{kind}"] = share.where(present)
    out["mean_set_size"] = sums["size"] / sums["n"]
    for kind in ("empty", "singleton", "multi"):
        out[f"share_{kind}"] = sums[kind] / sums["n"]
    return out


def group_sums(table: pd.DataFrame, groups) -> pd.DataFrame:
    """Column sums per group, groups in sorted order (the order the bootstrap draws use)."""
    return table.groupby(np.asarray(groups), sort=True).sum()


def resampled(sums: pd.DataFrame, counts: np.ndarray) -> pd.DataFrame:
    """Summed columns of every bootstrap resample of the groups."""
    if counts.shape[1] != len(sums):
        raise ValueError(f"{counts.shape[1]} resampling groups given, the data has {len(sums)}")
    return pd.DataFrame(counts @ sums.to_numpy(), columns=sums.columns)


def spread(values: pd.Series) -> dict:
    """Median, interquartile range, minimum and maximum of per-record (or patient) values."""
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {"median": median, "q25": q25, "q75": q75, "min": values.min(), "max": values.max()}


def conformal_rows(proba, y, groups, counts, thresholds: dict, level: float):
    """One row per method (coverage, set sizes, intervals, spread) and the per-group coverage."""
    rows, by_group = [], []
    for method in METHODS:
        q = np.array([thresholds[method][c] for c in CLASS_NAMES])
        table = beat_table(prediction_sets(proba, q), y)
        sums = group_sums(table, groups)
        row = {"method": method, "n_beats": len(y), "n_groups": len(sums)}
        row |= {f"threshold_{c}": v for c, v in zip(CLASS_NAMES, q, strict=True)}
        row |= set_statistics(sums.sum().to_frame().T).iloc[0].to_dict()
        draws = set_statistics(resampled(sums, counts))
        for column in draws.columns:
            low, high, undefined = interval(draws[column].to_numpy(), level)
            row |= {f"{column}_ci_low": low, f"{column}_ci_high": high}
            row[f"{column}_n_undefined"] = undefined
        per_group = set_statistics(sums)
        row |= {f"coverage_unit_{k}": v for k, v in spread(per_group["coverage"]).items()}
        rows.append(row)
        part = per_group[["coverage"]].assign(n_beats=sums["n"], method=method)
        by_group.append(part.rename_axis("unit_id").reset_index())
    return rows, pd.concat(by_group, ignore_index=True)


def confusions_by_group(y_true, y_pred, groups, names) -> np.ndarray:
    """One confusion matrix per named group, zeros for a group with no beats."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    return np.stack([confusion_matrix(y_true[groups == g], y_pred[groups == g]) for g in names])


def classes_present(labels) -> str:
    """The true classes among some beats, in N, S, V, F order (for example "NV")."""
    present = set(np.asarray(labels))
    return "".join(c for c in CLASS_NAMES if c in present)


def kept_classes(kept_labels, n_classes_all: int) -> dict:
    """How many beats are kept, which true classes they hold, and whether any class is gone."""
    present = classes_present(kept_labels)
    return {
        "n_kept": len(kept_labels),
        "classes_present": present,
        "n_classes_present": len(present),
        "all_classes_kept": len(present) == n_classes_all,
    }


def abstain_curve(proba, labels, kept_registered, groups, counts, level, cutoff_registered):
    """Share abstained and macro-F1 on the kept beats, per cutoff and at the registered point."""
    labels = np.asarray(labels)
    top = proba.max(axis=1)
    predicted = CLASS_NAMES[proba.argmax(axis=1)]
    n_classes_all = len(classes_present(labels))
    rows = []
    for cutoff in CUTOFFS:
        kept = top >= cutoff
        cm = confusion_matrix(labels[kept], predicted[kept])
        rows.append(
            {
                "cutoff": cutoff,
                "registered": False,
                "share_abstained": 1 - kept.mean(),
                "macro_f1_kept": macro_f1(cm),
                **kept_classes(labels[kept], n_classes_all),
            }
        )
    # The registered point uses the conformal sets themselves: kept beats are the single-class sets.
    names = np.unique(groups)
    kept = kept_registered
    matrices = confusions_by_group(labels[kept], predicted[kept], np.asarray(groups)[kept], names)
    if counts.shape[1] != len(names):
        raise ValueError(f"{counts.shape[1]} resampling groups given, the data has {len(names)}")
    f1_draws = np.array([macro_f1(cm) for cm in np.einsum("rg,gij->rij", counts, matrices)])
    n_beats = pd.Series(1.0, index=np.asarray(groups)).groupby(level=0, sort=True).sum()
    n_kept = pd.Series(kept.astype(float), index=np.asarray(groups)).groupby(level=0).sum()
    abstained_draws = 1 - (counts @ n_kept.to_numpy()) / (counts @ n_beats.to_numpy())
    registered = {
        "cutoff": cutoff_registered,
        "registered": True,
        "share_abstained": 1 - kept.mean(),
        "macro_f1_kept": macro_f1(matrices.sum(axis=0)),
        **kept_classes(labels[kept], n_classes_all),
    }
    # Per class: F1 on all beats and on kept beats, and how many abstained beats were right.
    f1_all = per_class_metrics(confusion_matrix(labels, predicted))["f1"]
    f1_kept = per_class_metrics(matrices.sum(axis=0))["f1"]
    for name in CLASS_NAMES:
        abstained = ~kept & (labels == name)
        registered[f"{name}_f1_all"] = f1_all[name]
        registered[f"{name}_f1_kept"] = f1_kept[name]
        registered[f"n_abstained_{name}"] = int(abstained.sum())
        registered[f"n_abstained_{name}_predicted_right"] = int(
            (abstained & (predicted == name)).sum()
        )
    for name, draws in (("share_abstained", abstained_draws), ("macro_f1_kept", f1_draws)):
        low, high, undefined = interval(draws, level)
        registered |= {f"{name}_ci_low": low, f"{name}_ci_high": high}
        registered[f"{name}_n_undefined"] = undefined
    rows.append(registered)
    return pd.DataFrame(rows)


def ood_records(table: pd.DataFrame, bands: pd.DataFrame, x: float) -> pd.DataFrame:
    """Per record: out-of-range share (all kept beats), share per signal, and the flag."""
    signals = table[SIGNALS]
    frame = pd.DataFrame({"record": table["record"].to_numpy(), "subject": table["subject"]})
    frame["out_of_range"] = out_of_range(signals, bands)
    for signal in SIGNALS:
        values = signals[signal].to_numpy()
        frame[f"outside_{signal}"] = (values < bands.loc[signal, "low"]) | (
            values > bands.loc[signal, "high"]
        )
    grouped = frame.groupby("record", sort=True)
    records = grouped[["out_of_range", *[f"outside_{s}" for s in SIGNALS]]].mean()
    records.columns = ["share_out_of_range", *[f"share_outside_{s}" for s in SIGNALS]]
    records.insert(0, "n_beats", grouped.size())
    records.insert(0, "subject", grouped["subject"].first())
    records["flagged"] = records["share_out_of_range"] > x
    return records.reset_index()


def ood_patients(table: pd.DataFrame, records: pd.DataFrame, bands: pd.DataFrame, x: float):
    """Per patient: the share over all beats of the patient's records, and the flag."""
    flags = pd.Series(out_of_range(table[SIGNALS], bands), index=table["subject"].to_numpy())
    patients = flags.groupby(level=0, sort=True).agg(["size", "mean"])
    patients.columns = ["n_beats", "share_out_of_range"]
    patients["n_records"] = records.groupby("subject").size()
    patients["n_records_flagged"] = records.groupby("subject")["flagged"].sum()
    patients["flagged"] = patients["share_out_of_range"] > x
    return patients.rename_axis("subject").reset_index()


def flag_rate_draws(records: pd.DataFrame, unit: str, counts: np.ndarray) -> np.ndarray:
    """Record flag rate in each resample, drawing whole units (records or patients)."""
    per_unit = records.groupby(unit, sort=True).agg(
        n_records=("record", "size"), n_flagged=("flagged", "sum")
    )
    if counts.shape[1] != len(per_unit):
        raise ValueError(f"{counts.shape[1]} resampling groups given, the data has {len(per_unit)}")
    return (counts @ per_unit["n_flagged"].to_numpy()) / (counts @ per_unit["n_records"].to_numpy())


def flag_summary(name, table, records, unit, counts, level) -> dict:
    """Beat-level share, number and rate of flagged records, with the rate's interval."""
    rate_draws = flag_rate_draws(records, unit, counts)
    low, high, _ = interval(rate_draws, level)
    row = {
        "set": name,
        "n_records": len(records),
        "n_beats": len(table),
        "beat_share_out_of_range": float(
            (records["share_out_of_range"] * records["n_beats"]).sum() / records["n_beats"].sum()
        ),
        "n_records_flagged": int(records["flagged"].sum()),
        "record_flag_rate": records["flagged"].mean(),
        "record_flag_rate_ci_low": low,
        "record_flag_rate_ci_high": high,
    }
    return row, rate_draws


def by_flag(name: str, frame: pd.DataFrame, records: pd.DataFrame) -> list[dict]:
    """Macro-F1 of each CNN ensemble on the pooled beats of flagged and of unflagged records."""
    flagged = set(records.loc[records["flagged"], "record"])
    rows = []
    for key in CNN_KEYS:
        for is_flagged in (True, False):
            part = frame[frame["record"].isin(flagged) == is_flagged]
            row = {"set": name, "key": key, "records": "flagged" if is_flagged else "unflagged"}
            row |= {"n_records": part["record"].nunique(), "n_beats": len(part)}
            row |= {f"share_{c}": (part["aami_class"] == c).mean() for c in CLASS_NAMES}
            if len(part):
                row["macro_f1"] = macro_f1(confusion_matrix(part["aami_class"], part[key]))
            else:
                row["macro_f1"] = np.nan
                row["note"] = "no flagged record" if is_flagged else "no unflagged record"
            rows.append(row)
    return rows


def check_inputs(pred_dir: Path, final_dir: Path, prereg_text: str) -> dict:
    """Refuse unless every input matches the final run and the frozen pre-registration."""
    run = json.loads((final_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("mlflow_run_id") != FINAL_RUN_ID or run.get("mode") != "final":
        raise RuntimeError("results/final/run.json is not the record of the final run")
    hashes = {name: run["prediction_files"][name]["sha256"] for name in SAVED_FILES}
    check_files({name: pred_dir / name for name in SAVED_FILES}, hashes)
    check_prereg(prereg_text, frozen_prereg_text())
    registered = registered_values(prereg_text)
    check_files({name: RESULTS_DIR / name for name in FITTED_FILES}, registered.fitted_hashes)
    for key in CNN_KEYS:
        if run["temperatures"][key] != registered.temperatures[key]:
            raise RuntimeError(f"run.json temperature for {key} differs from the registered one")
    return run


def load_set(pred_dir: Path, name: str, temperatures: dict) -> pd.DataFrame:
    """Saved beat table of one test set with each CNN ensemble's probabilities and class."""
    table = pd.read_parquet(pred_dir / f"{name}_beats.parquet")
    with np.load(pred_dir / f"{name}_logits.npz") as saved:
        for key in CNN_KEYS:
            proba, predicted = ensemble_predictions(saved[key], temperatures[key])
            table[key] = predicted
            table[[f"{key}_p{c}" for c in CLASS_NAMES]] = proba
    return table


def proba_of(frame: pd.DataFrame, key: str) -> np.ndarray:
    return frame[[f"{key}_p{c}" for c in CLASS_NAMES]].to_numpy()


def compute_tables(sets: dict, thresholds: dict, bands: pd.DataFrame, x: float, config: Config):
    """Every phase 7 table, in memory, from the saved test-set tables.

    sets maps "ds2" and "incart" to beat tables with CNN probabilities (load_set).
    """
    ev = config.evaluation
    level, n_resamples, seed = ev.interval_level, ev.bootstrap_resamples, ev.bootstrap_seed
    ds2, incart = sets["ds2"], sets["incart"]
    no202 = ds2[ds2["record"] != LEAVE_OUT[NO202]].reset_index(drop=True)
    units = {"ds2": "record", NO202: "record", "incart": "subject"}
    seeds = {"ds2": seed, NO202: seed, "incart": seed + INCART_SEED_OFFSET}
    frames = {"ds2": ds2, NO202: no202, "incart": incart}

    conformal, by_unit, abstain, draws = [], [], [], {}
    for name, frame in frames.items():
        scored = frame[frame["aami_class"] != "Q"].reset_index(drop=True)
        groups = scored[units[name]].to_numpy()
        if scored[units[name]].nunique() != frame[units[name]].nunique():
            raise ValueError(f"{name}: a {units[name]} has only Q beats")
        counts = resample_counts(len(np.unique(groups)), n_resamples, seeds[name])
        draws[name] = counts
        y = class_index(scored["aami_class"])
        for key in CNN_KEYS:
            proba = proba_of(scored, key)
            rows, per_group = conformal_rows(proba, y, groups, counts, thresholds[key], level)
            ids = {"set": name, "key": key, "unit": units[name]}
            conformal += [ids | row for row in rows]
            by_unit.append(per_group.assign(**ids))
            q = thresholds[key]["marginal"]["N"]
            singleton = prediction_sets(proba, np.full(len(CLASS_NAMES), q)).sum(axis=1) == 1
            curve = abstain_curve(
                proba, scored["aami_class"], singleton, groups, counts, level, 1 - q
            )
            abstain.append(curve.assign(set=name, key=key))

    records = {name: ood_records(frame, bands, x) for name, frame in frames.items()}
    patients = ood_patients(incart, records["incart"], bands, x)
    summary, rate_draws = [], {}
    for name, frame in frames.items():
        row, rate_draws[name] = flag_summary(
            name, frame, records[name], units[name], draws[name], level
        )
        if name == "incart":
            row |= {
                "n_patients": len(patients),
                "n_patients_flagged": int(patients["flagged"].sum()),
            }
        summary.append(row)
    difference = rate_draws["incart"] - rate_draws["ds2"]
    low, high, _ = interval(difference, level)
    rate = {row["set"]: row["record_flag_rate"] for row in summary}
    summary.append(
        {
            "set": "incart_minus_ds2",
            "record_flag_rate": rate["incart"] - rate["ds2"],
            "record_flag_rate_ci_low": low,
            "record_flag_rate_ci_high": high,
        }
    )

    flag_rows = []
    for name, frame in frames.items():
        scored = frame[frame["aami_class"] != "Q"]
        flag_rows += by_flag(name, scored, records[name])

    summary = pd.DataFrame(summary)
    count_columns = [
        "n_records",
        "n_beats",
        "n_records_flagged",
        "n_patients",
        "n_patients_flagged",
    ]
    summary[count_columns] = summary[count_columns].astype("Int64")
    return {
        "conformal": pd.DataFrame(conformal),
        "coverage_by_unit": pd.concat(by_unit, ignore_index=True),
        "abstain": pd.concat(abstain, ignore_index=True),
        "ood_records": pd.concat(
            [r.assign(set=name) for name, r in records.items()], ignore_index=True
        ),
        "ood_patients": patients,
        "ood_summary": summary,
        "ood_by_flag": pd.DataFrame(flag_rows),
    }


def check_no_abstention_matches_final(abstain: pd.DataFrame, scores: pd.DataFrame) -> None:
    """At cutoff 0.25 no beat is abstained on, so macro-F1 must equal the final run's."""
    first = abstain[(abstain["cutoff"] == CUTOFFS[0]) & ~abstain["registered"]]
    for row in first.itertuples():
        model, pipeline = row.key.split("_")
        match = scores[
            (scores["set"] == row.set)
            & (scores["model"] == model)
            & (scores["pipeline"] == pipeline)
        ]
        if row.share_abstained != 0 or abs(match["macro_f1"].iloc[0] - row.macro_f1_kept) > 1e-12:
            raise RuntimeError(
                f"{row.set} {row.key}: no-abstention macro-F1 differs from final run"
            )


HEADLINE_STATS = [
    "coverage",
    *[f"coverage_{c}" for c in CLASS_NAMES],
    "mean_set_size",
    "share_empty",
    "share_singleton",
    "share_multi",
    "share_S_empty",
    "share_S_wrong_singleton",
]


def headline_metrics(tables: dict) -> dict:
    """Unrounded headline numbers, named {set}_{key}_{method}_{stat} and so on."""
    metrics = {}
    for row in tables["conformal"].itertuples():
        for stat in HEADLINE_STATS:
            metrics[f"{row.set}_{row.key}_{row.method}_{stat}"] = getattr(row, stat)
    abstain = tables["abstain"]
    for row in abstain[abstain["registered"]].itertuples():
        metrics[f"{row.set}_{row.key}_registered_share_abstained"] = row.share_abstained
        metrics[f"{row.set}_{row.key}_registered_macro_f1_kept"] = row.macro_f1_kept
    for row in tables["ood_summary"].itertuples():
        metrics[f"{row.set}_record_flag_rate"] = row.record_flag_rate
    return {k: float(v) for k, v in metrics.items() if pd.notna(v)}


def bands_and_threshold(ood: dict) -> tuple[pd.DataFrame, float]:
    return pd.DataFrame(ood["bands"]).T[["low", "high"]], float(ood["record_threshold_x"])


def write_figures(tables: dict, ds1_records: pd.DataFrame, x: float, figures_dir: Path) -> None:
    """Coverage per record or patient, the abstain curves and the OOD shares."""
    labels = {"ds2": "DS2", NO202: "DS2 without 202", "incart": "INCART"}
    by_unit = tables["coverage_by_unit"]
    panels = {}
    for method in METHODS:
        for name, label in labels.items():
            part = by_unit[(by_unit["set"] == name) & (by_unit["method"] == method)]
            panels[(method, label)] = {
                key: part.loc[part["key"] == key, "coverage"].to_numpy() for key in CNN_KEYS
            }
    plots.coverage_by_unit_figure(panels, 0.90, figures_dir / "coverage_by_unit.png")
    curves = {}
    for name, label in labels.items():
        part = tables["abstain"][tables["abstain"]["set"] == name]
        curves[label] = {key: part[part["key"] == key] for key in CNN_KEYS}
    plots.abstain_figure(curves, CURVE_NOTE, figures_dir / "abstain_curve.png")
    records = tables["ood_records"]
    shares = {"DS1 (leave-one-record-out)": ds1_records["share_out_of_range_loro"].to_numpy()}
    for name, label in labels.items():
        shares[label] = records.loc[records["set"] == name, "share_out_of_range"].to_numpy()
    plots.ood_share_figure(shares, x, figures_dir / "ood_shares.png")


def run_uncertainty(config: Config | None = None) -> None:
    """Write the phase 7 tables to results/uncertainty/ and three figures."""
    config = config or load_config()
    pred_dir = resolve_data_dir(config) / "processed" / "holdout"
    run = check_inputs(pred_dir, FINAL_DIR, PREREG_PATH.read_text(encoding="utf-8"))
    thresholds = json.loads((RESULTS_DIR / "conformal_thresholds.json").read_text("utf-8"))
    bands, x = bands_and_threshold(json.loads((RESULTS_DIR / "ood_bands.json").read_text("utf-8")))
    sets = {name: load_set(pred_dir, name, run["temperatures"]) for name in ("ds2", "incart")}
    tables = compute_tables(sets, thresholds, bands, x, config)
    check_no_abstention_matches_final(tables["abstain"], pd.read_csv(FINAL_DIR / "scores.csv"))
    ds1_records = pd.read_csv(RESULTS_DIR / "ood_ds1_records.csv", dtype={"record": str})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with start_run(config, "uncertainty") as active:
        mlflow.set_tag("evaluation", "phase7-saved-final-outputs")
        mlflow.log_params({"final_run_id": FINAL_RUN_ID, "alpha": config.conformal.alpha})
        mlflow.log_params({f"sha256_{n}": sha256_of(pred_dir / n)[:16] for n in SAVED_FILES})
        mlflow.log_metrics(headline_metrics(tables))
        for name, table in tables.items():
            path = OUT_DIR / f"{name}.csv"
            table.assign(mlflow_run_id=active.info.run_id).to_csv(
                path, index=False, lineterminator="\n"
            )
            mlflow.log_artifact(str(path))
        write_figures(tables, ds1_records, x, FIGURES_DIR)
        for name in ("coverage_by_unit.png", "abstain_curve.png", "ood_shares.png"):
            mlflow.log_artifact(str(FIGURES_DIR / name))
    print(f"uncertainty: MLflow run {active.info.run_id}")
