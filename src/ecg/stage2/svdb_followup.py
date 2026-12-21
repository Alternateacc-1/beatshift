"""Why H4 was inconclusive: descriptive tables from the saved SVDB outputs.

The plan, with every definition used here, is docs/SVDB_FOLLOWUP.md. No model is run and
nothing is fitted. Predictions come from the registered run's saved logits; RR values are
recomputed from beat positions with the v1 and B2 formulas.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt

from ecg.config import RESULTS_DIR, Config, resolve_data_dir
from ecg.cv import fold_roles
from ecg.data.download import sha256_of
from ecg.evaluate import detected_outcomes
from ecg.features import pipeline_columns, rr_features
from ecg.stage2.b2 import rr_prev_rec2
from ecg.stage2.freeze import seed_averaged_predictions
from ecg.stage2.svdb import SVDB_LEAD
from ecg.stage2.svdb_eval import ENSEMBLES, predicted_frames

RUN_DIR = RESULTS_DIR / "stage2" / "svdb"
CLEARLY_PREMATURE = 0.8
BINS = [0.0, 0.8, 0.9, 1.0, np.inf]
BIN_NAMES = ["below 0.8", "0.8 to 0.9", "0.9 to 1.0", "1.0 and above"]
MOVED, CLEARLY_MOVED = 0.01, 0.05
MIN_S_BEATS = 10
KEY = ["record", "sample"]
SIZE_COLUMNS = [
    "rr_prev",
    "height_vs_n",
    "band_height_vs_n",
    "qrs_width_ms_vs_n",
    "nearest_detection_ms",
]
GBMS = ["gbm_offline", "gbm_offline_rr2", "gbm_causal", "gbm_causal_rr2"]


def check_saved_files() -> None:
    """The saved predictions are the ones the registered run wrote."""
    hashes = json.loads((RUN_DIR / "run.json").read_text(encoding="utf-8"))["prediction_sha256"]
    for name, sha in hashes.items():
        if sha256_of(RUN_DIR / name) != sha:
            raise RuntimeError(f"{name} differs from the registered run's file")


def run_lengths(is_s: np.ndarray) -> np.ndarray:
    """For each beat, the length of the run of S beats it belongs to (0 for other beats)."""
    lengths = np.zeros(len(is_s), dtype=int)
    start = None
    for i, flag in enumerate([*is_s, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            lengths[start:i] = i - start
            start = None
    return lengths


def record_rr(samples, classes, cutoffs: list[float], config: Config) -> pd.DataFrame:
    """v1 and B2 RR values of every beat of one record, with the S-run facts."""
    fs, local_beats = config.signal.fs, config.causal.rr_local_beats
    causal = rr_features(samples, fs, "causal", local_beats)
    offline = rr_features(samples, fs, "offline", local_beats)
    is_s = np.asarray(classes) == "S"
    out = pd.DataFrame(
        {
            "sample": samples,
            "aami_class": classes,
            "rr": causal["rr_prev"],
            "local": causal["rr_prev_local"],
            "rec_v1": causal["rr_prev_rec"],
            "rec_v1_offline": offline["rr_prev_rec"],
            "s_to_s": is_s & np.concatenate([[False], is_s[:-1]]),
            "s_run": run_lengths(is_s),
        }
    )
    for k, cutoff in enumerate(cutoffs):
        out[f"rec_b2_{k}"] = rr_prev_rec2(samples, fs, local_beats, cutoff, "causal")
    middle = float(np.median(cutoffs))
    out["rec_b2"] = rr_prev_rec2(samples, fs, local_beats, middle, "causal")
    out["rec_b2_offline"] = rr_prev_rec2(samples, fs, local_beats, middle, "offline")
    return out


def rr_table(beats: pd.DataFrame, cutoffs: list[float], config: Config) -> pd.DataFrame:
    parts = []
    for record, group in beats.groupby("record", sort=True):
        table = record_rr(
            group["sample"].to_numpy(), group["aami_class"].to_numpy(), cutoffs, config
        )
        table.insert(0, "record", record)
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def add_groups(table: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Premature, hidden and revealed flags (plan, Definitions), causal and offline."""
    premature = table["local"] < cutoff
    table = table.assign(premature=premature)
    for suffix in ("", "_offline"):
        hidden = premature & (table[f"rec_v1{suffix}"] >= cutoff)
        table[f"hidden{suffix}"] = hidden
        table[f"revealed{suffix}"] = hidden & (table[f"rec_b2{suffix}"] < cutoff)
    return table


def moved_shares(rows: pd.DataFrame, n_cutoffs: int) -> dict[str, float]:
    """Share of beats whose causal rec moved, averaged over the fold cut-offs."""
    change = np.abs(
        rows[[f"rec_b2_{k}" for k in range(n_cutoffs)]].to_numpy() - rows[["rec_v1"]].to_numpy()
    )
    return {
        "share_moved": float((change > MOVED).mean()),
        "share_clearly_moved": float((change > CLEARLY_MOVED).mean()),
        "median_change": float(np.median(change)),
    }


def pattern_row(set_name: str, record: str, rows: pd.DataFrame, kept, cutoff, n_cutoffs) -> dict:
    """One record: S share, S-to-S median, hidden and revealed S beats, how far rec moved."""
    rr = rows["rr"].dropna()
    near = rows.loc[rr.index[(rr / rr.median() - 1).abs() <= 0.02]]
    scored = rows[kept & (rows["aami_class"] != "Q")]
    s, n = scored[scored["aami_class"] == "S"], scored[scored["aami_class"] == "N"]
    return {
        "set": set_name,
        "record": record,
        "n_beats": len(scored),
        "n_s": len(s),
        "s_share": len(s) / len(scored),
        "median_rr_s": rr.median(),
        "s_to_s_share_near_median": near["s_to_s"].mean(),
        "s_to_s_median": bool(near["s_to_s"].mean() > 0.5),
        "n_s_premature": int(s["premature"].sum()),
        "n_s_clearly_premature": int((s["local"] < CLEARLY_PREMATURE).sum()),
        "n_s_hidden": int(s["hidden"].sum()),
        "n_s_revealed": int(s["revealed"].sum()),
        "n_s_hidden_offline": int(s["hidden_offline"].sum()),
        "n_s_revealed_offline": int(s["revealed_offline"].sum()),
        "longest_s_run": int(rows["s_run"].max()),
        "s_in_runs_of_3": float((s["s_run"] >= 3).mean()) if len(s) else np.nan,
        "n_share_below_cutoff": float((n["local"] < cutoff).mean()) if len(n) else np.nan,
        **moved_shares(scored, n_cutoffs),
    }


def class_f1(true: pd.Series, pred: pd.Series, cls: str) -> float:
    tp = int(((true == cls) & (pred == cls)).sum())
    wrong = int(((true == cls) != (pred == cls)).sum())
    return 2 * tp / (2 * tp + wrong) if tp + wrong else np.nan


def prediction_columns(frame: pd.DataFrame, new: str, old: str) -> pd.DataFrame:
    """Per record: S F1 and S and V counts of two ensembles, from the saved predictions."""
    rows = []
    for record, g in frame.groupby("record", sort=True):
        row = {"record": record}
        for name in (old, new):
            for cls in ("S", "V"):
                hit = g[name] == cls
                row[f"{name}_{cls}_right"] = int((hit & (g["aami_class"] == cls)).sum())
                row[f"{name}_{cls}_false"] = int((hit & (g["aami_class"] != cls)).sum())
            row[f"{name}_S_f1"] = class_f1(g["aami_class"], g[name], "S")
        rows.append(row)
    return pd.DataFrame(rows)


def s_right_wrong(frame: pd.DataFrame, ensembles) -> pd.DataFrame:
    """RR quartiles of S beats each ensemble labels right and wrong."""
    rows = []
    s = frame[frame["aami_class"] == "S"]
    for name in ensembles:
        suffix = "_offline" if "offline" in name else ""
        for outcome, g in (("right", s[s[name] == "S"]), ("wrong", s[s[name] != "S"])):
            row = {"ensemble": name, "outcome": outcome, "n": len(g)}
            for label, column in (
                ("local", "local"),
                ("rec_v1", f"rec_v1{suffix}"),
                ("rec_b2", f"rec_b2{suffix}"),
            ):
                for q in (25, 50, 75):
                    row[f"{label}_q{q}"] = g[column].quantile(q / 100)
            row["share_premature"] = g["premature"].mean()
            row["share_clearly_premature"] = (g["local"] < CLEARLY_PREMATURE).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def s_by_bin(frame: pd.DataFrame, ensembles, set_name: str) -> pd.DataFrame:
    """S sensitivity per `local` bin."""
    s = frame[frame["aami_class"] == "S"]
    bins = pd.cut(s["local"], BINS, right=False, labels=BIN_NAMES)
    rows = []
    for name in ensembles:
        for label in BIN_NAMES:
            g = s[bins == label]
            hits = int((g[name] == "S").sum())
            rows.append(
                {"set": set_name, "ensemble": name, "local_bin": label, "n_s": len(g),
                 "n_right": hits, "s_sensitivity": hits / len(g) if len(g) else np.nan}
            )  # fmt: skip
    return pd.DataFrame(rows)


def s_groups(frame: pd.DataFrame, pairs) -> pd.DataFrame:
    """S beats the record reference hides or shows, and how many each ensemble gets right."""
    s = frame[frame["aami_class"] == "S"]
    rows = []
    for old, new in pairs:
        suffix = "_offline" if "offline" in old else ""
        groups = {
            "not premature": ~s["premature"],
            "premature, visible in v1": s["premature"] & ~s[f"hidden{suffix}"],
            "hidden, not revealed by B2": s[f"hidden{suffix}"] & ~s[f"revealed{suffix}"],
            "hidden, revealed by B2": s[f"revealed{suffix}"],
        }
        for label, mask in groups.items():
            g = s[mask]
            rows.append(
                {"old": old, "new": new, "group": label, "n_s": len(g),
                 "old_right": int((g[old] == "S").sum()), "new_right": int((g[new] == "S").sum()),
                 "gained": int(((g[old] != "S") & (g[new] == "S")).sum()),
                 "lost": int(((g[old] == "S") & (g[new] != "S")).sum())}
            )  # fmt: skip
    return pd.DataFrame(rows)


def switches(frame: pd.DataFrame, old: str, new: str, cls: str) -> pd.DataFrame:
    """Beats that switched into or out of one class, by true class and how far rec moved."""
    change = (frame["rec_b2"] - frame["rec_v1"]).abs()
    size = pd.cut(
        change, [-1, MOVED, CLEARLY_MOVED, np.inf], labels=["<=0.01", "0.01-0.05", ">0.05"]
    )
    into = (frame[old] != cls) & (frame[new] == cls)
    out = (frame[old] == cls) & (frame[new] != cls)
    table = pd.DataFrame(
        {"true": frame["aami_class"], "rec_change": size, "into": into, "out": out}
    )
    grouped = table.groupby(["true", "rec_change"], observed=False)
    result = grouped.agg(n_beats=("into", "size"), into=("into", "sum"), out=("out", "sum"))
    result["into_per_1000"] = 1000 * result["into"] / result["n_beats"]
    result["out_per_1000"] = 1000 * result["out"] / result["n_beats"]
    return result.reset_index().assign(old=old, new=new, switched_class=cls)


def transitions(frame: pd.DataFrame, pairs) -> pd.DataFrame:
    """Every label change between two ensembles, by true class."""
    parts = []
    for old, new in pairs:
        changed = frame[frame[old] != frame[new]]
        counts = changed.groupby(["aami_class", old, new]).size().reset_index(name="n")
        counts.columns = ["true", "from", "to", "n"]
        parts.append(counts.assign(old=old, new=new))
    return pd.concat(parts, ignore_index=True)


def member_v_counts(table: pd.DataFrame, names, n_folds: int, seeds) -> pd.DataFrame:
    """V labels on beats that are and are not V, for each single member of the causal CNNs."""
    scored = (table["aami_class"] != "Q").to_numpy()
    is_v = (table["aami_class"] == "V").to_numpy()[scored]
    members = [(fold, seed) for fold in range(n_folds) for seed in seeds]
    rows = []
    with np.load(RUN_DIR / "reference_logits.npz") as saved:
        for name in names:
            for (fold, seed), logits in zip(members, saved[name], strict=True):
                called_v = logits[scored].argmax(axis=1) == 2
                rows.append(
                    {"ensemble": name, "fold": fold, "seed": seed,
                     "v_right": int((called_v & is_v).sum()),
                     "v_false": int((called_v & ~is_v).sum())}
                )  # fmt: skip
    return pd.DataFrame(rows)


def rr_range_table(ds1: pd.DataFrame, svdb: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Share of beats outside each fold's training range of the CNN's RR inputs.

    Standardising is a shift and a scale, so being outside is the same before and after it.
    """
    rows = []
    for k in range(n_folds):
        train = ds1[ds1["fold"].isin(fold_roles(k, n_folds)[1])]
        for column, source in (
            ("rr_prev", "rr"),
            ("rr_prev_local", "local"),
            ("rr_prev_rec v1", "rec_v1"),
            ("rr_prev_rec B2", f"rec_b2_{k}"),
        ):
            values = train[source]
            low, high = values.quantile([0.005, 0.995])
            row = {
                "fold": k,
                "input": column,
                "train_mean": values.mean(),
                "train_sd": values.std(ddof=0),
            }
            for name, rows_of in (("ds1_scored_fold", ds1[ds1["fold"] == k]), ("svdb", svdb)):
                x = rows_of[source]
                row[f"{name}_outside_central_99"] = ((x < low) | (x > high)).mean()
                row[f"{name}_outside_min_max"] = ((x < values.min()) | (x > values.max())).mean()
                row[f"{name}_mean_z"] = (x.mean() - values.mean()) / values.std(ddof=0)
            rows.append(row)
    return pd.DataFrame(rows)


def peak_to_peak(signal: np.ndarray, samples: np.ndarray, half_width: int) -> np.ndarray:
    """Largest minus smallest value within half_width samples of each beat."""
    offsets = np.arange(-half_width, half_width + 1)
    windows = signal[np.clip(samples[:, None] + offsets, 0, len(signal) - 1)]
    return windows.max(axis=1) - windows.min(axis=1)


def beat_heights(raw_dir: Path, record: str, seconds: np.ndarray) -> pd.DataFrame:
    """Peak-to-peak height within 100 ms of each beat, raw and in XQRS's 5-20 Hz band (mV)."""
    header = wfdb.rdheader(str(raw_dir / "svdb" / record))
    channel = header.sig_name.index(SVDB_LEAD)
    signal = wfdb.rdrecord(str(raw_dir / "svdb" / record), channels=[channel]).p_signal[:, 0]
    b, a = butter(2, [5, 20], btype="band", fs=header.fs)
    samples = np.round(seconds * header.fs).astype(int)
    half_width = round(0.1 * header.fs)
    return pd.DataFrame(
        {
            "height": peak_to_peak(signal, samples, half_width),
            "band_height": peak_to_peak(filtfilt(b, a, signal), samples, half_width),
        }
    )


def missed_beats(features, reasons, detected_reasons, raw_dir: Path, fs: int) -> pd.DataFrame:
    """Scored beats with the distance to the nearest detection and size against the record's N."""
    outcomes, _ = detected_outcomes(reasons, detected_reasons, fs)
    table = features.merge(outcomes[[*KEY, "status"]], on=KEY)
    table["missed"] = table["status"] != "matched"
    parts = []
    for record, g in table.groupby("record", sort=True):
        found = np.sort(detected_reasons.loc[detected_reasons["record"] == record, "sample"])
        x = g["sample"].to_numpy()
        i = np.clip(np.searchsorted(found, x), 1, len(found) - 1)
        nearest = np.minimum(np.abs(x - found[i - 1]), np.abs(x - found[i]))
        heights = beat_heights(raw_dir, record, x / fs).set_index(g.index)
        g = g.assign(nearest_detection_ms=1000 * nearest / fs, **heights)
        normal = g[g["aami_class"] == "N"]
        for column in ("height", "band_height", "qrs_width_ms"):
            g[f"{column}_vs_n"] = g[column] / normal[column].median()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def missed_summary(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls in ("N", "S", "V"):
        for missed in (False, True):
            g = table[(table["aami_class"] == cls) & (table["missed"] == missed)]
            row = {"class": cls, "missed": missed, "n": len(g)}
            for column in SIZE_COLUMNS:
                for q in (25, 50, 75):
                    row[f"{column}_q{q}"] = g[column].quantile(q / 100)
            row["share_detection_within_360_ms"] = (g["nearest_detection_ms"] < 360).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def n_shift(ds1: pd.DataFrame, svdb: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """How far SVDB's N beats sit outside the central 99 % of DS1's N beats, per GBM input."""
    a, b = ds1[ds1["aami_class"] == "N"], svdb[svdb["aami_class"] == "N"]
    rows = []
    for column in columns:
        low, high = a[column].quantile([0.005, 0.995])
        rows.append(
            {"input": column, "group": "RR" if "rr_" in column else "shape",
             "ds1_median": a[column].median(), "svdb_median": b[column].median(),
             "median_shift_in_ds1_sd": (b[column].median() - a[column].median()) / a[column].std(),
             "svdb_share_outside_ds1_central_99": ((b[column] < low) | (b[column] > high)).mean()}
        )  # fmt: skip
    return pd.DataFrame(rows)


def premature_shape(tables: dict[str, pd.DataFrame], name: str, columns) -> pd.DataFrame:
    """Clearly premature S beats called S against those called N, and the N beats, by shape."""
    rows = []
    for set_name, frame in tables.items():
        s = frame[(frame["aami_class"] == "S") & (frame["local"] < CLEARLY_PREMATURE)]
        groups = {
            "S called S": s[s[name] == "S"],
            "S called N": s[s[name] == "N"],
            "S called V": s[s[name] == "V"],
            "N beats": frame[frame["aami_class"] == "N"],
        }
        for label, g in groups.items():
            row = {"set": set_name, "group": label, "n": len(g), "n_records": g["record"].nunique()}
            row |= {f"{c}_median": g[c].median() for c in ["rr", "local", "rec_v1", *columns]}
            rows.append(row)
    return pd.DataFrame(rows)


def rhythm_notes(raw_dir: Path, records) -> pd.DataFrame:
    """Every note written in the SVDB annotation files."""
    rows = []
    for record in records:
        ann = wfdb.rdann(str(raw_dir / "svdb" / record), "atr")
        notes = pd.Series([n.strip("\x00 ") for n in ann.aux_note])
        for note, count in notes[notes != ""].value_counts().items():
            rows.append({"record": record, "note": note, "count": count})
    return pd.DataFrame(rows, columns=["record", "note", "count"])


def correlations(records: pd.DataFrame, target: str, columns) -> pd.DataFrame:
    """Spearman rank correlation of each record fact with the change in S F1."""
    rows = [
        {"change": target, "fact": c, "n_records": int(records[[target, c]].dropna().shape[0]),
         "spearman": records[target].corr(records[c], method="spearman")}
        for c in columns
    ]  # fmt: skip
    return pd.DataFrame(rows)


def ds1_predictions(name: str, temperature: float, data_dir: Path) -> pd.DataFrame:
    oof = pd.read_parquet(data_dir / "processed" / "oof" / f"{name}.parquet")
    pred = seed_averaged_predictions(oof, temperature)
    return pred[[*KEY, "pred"]].rename(columns={"pred": name})


def load_inputs(config: Config, temperatures: dict, cutoffs: list[float]) -> dict:
    """Beat tables of SVDB, DS1 and DS2 record 232 with RR values, features and predictions."""
    data_dir = resolve_data_dir(config)
    middle = float(np.median(cutoffs))
    features = pd.read_parquet(RUN_DIR / "reference_beats.parquet")
    reasons = pd.read_parquet(RUN_DIR / "reference_reasons.parquet")
    predictions, _ = predicted_frames(RUN_DIR, temperatures, config.signal.fs)
    svdb_rr = add_groups(rr_table(reasons, cutoffs, config), middle)

    beats = pd.read_parquet(data_dir / "processed" / "beats.parquet")
    beats = beats[beats["db"] == "mitdb"]
    ds1_features = pd.read_parquet(data_dir / "processed" / "features_ds1.parquet")
    ds1_rr = add_groups(rr_table(beats[beats["split"] == "DS1"], cutoffs, config), middle)
    beats_232 = beats[(beats["split"] == "DS2") & (beats["record"] == "232")]
    rr_232 = add_groups(rr_table(beats_232, cutoffs, config), middle)
    kept_232 = pd.read_parquet(
        data_dir / "processed" / "holdout" / "ds2_beats.parquet", columns=KEY
    )

    svdb = predictions[[*KEY, *ENSEMBLES]].merge(features, on=KEY)
    svdb = svdb.merge(svdb_rr.drop(columns="aami_class"), on=KEY)
    ds1 = ds1_features[ds1_features["aami_class"] != "Q"]
    ds1 = ds1.merge(ds1_rr.drop(columns="aami_class"), on=KEY)
    for name in ("gbm_causal", "gbm_causal_rr2"):
        ds1 = ds1.merge(ds1_predictions(name, temperatures[name], data_dir), on=KEY)
    return {
        "svdb": svdb,
        "ds1": ds1,
        "all_features": features,
        "reasons": reasons,
        "detected_reasons": pd.read_parquet(RUN_DIR / "detected_reasons.parquet"),
        "rr": {
            "SVDB": (svdb_rr, features[KEY]),
            "DS1": (ds1_rr, ds1_features[KEY]),
            "DS2 record 232": (rr_232, kept_232),
        },
    }


def pattern_table(rr: dict, cutoffs: list[float]) -> pd.DataFrame:
    """The per-record pattern facts of every set."""
    middle = float(np.median(cutoffs))
    rows = []
    for set_name, (table, kept) in rr.items():
        flags = table[KEY].merge(kept.drop_duplicates(), on=KEY, how="left", indicator=True)
        is_kept = (flags["_merge"] == "both").to_numpy()
        for record, g in table.groupby("record", sort=True):
            mask = is_kept[g.index]
            rows.append(pattern_row(set_name, record, g, mask, middle, len(cutoffs)))
    return pd.DataFrame(rows)


def followup_tables(config: Config, temperatures: dict, cutoffs: list[float]) -> dict:
    """Every table of the plan, by file name."""
    check_saved_files()
    data = load_inputs(config, temperatures, cutoffs)
    svdb, ds1 = data["svdb"], data["ds1"]
    n_folds = config.cv.n_folds

    records = pattern_table(data["rr"], cutoffs)
    for old in ("gbm_causal", "cnn_causal"):
        columns = prediction_columns(svdb, f"{old}_rr2", old).assign(set="SVDB")
        records = records.merge(columns, on=["set", "record"], how="left")
        change = records[f"{old}_rr2_S_f1"] - records[f"{old}_S_f1"]
        records[f"{old}_S_f1_change"] = change.where(records["n_s"] >= MIN_S_BEATS)

    moved = [
        {"set": name, "class": cls, "n": len(g), **moved_shares(g, len(cutoffs))}
        for name, frame in (("SVDB", svdb), ("DS1", ds1))
        for cls, g in [("all", frame), *frame.groupby("aami_class")]
    ]
    facts = ["s_share", "longest_s_run", "s_in_runs_of_3", "n_share_below_cutoff", "share_moved",
             "share_clearly_moved"]  # fmt: skip
    on_svdb = records[records["set"] == "SVDB"]
    raw_dir = resolve_data_dir(config) / "raw"
    missed = missed_beats(
        data["all_features"],
        data["reasons"],
        data["detected_reasons"],
        raw_dir,
        config.signal.fs,
    )
    gbm_inputs = pipeline_columns("causal", config.morphology)
    shape = [c for c in gbm_inputs if "rr_" not in c and "ds_" not in c]
    return {
        "per_record.csv": records,
        "moved.csv": pd.DataFrame(moved),
        "s_right_wrong.csv": s_right_wrong(svdb, GBMS),
        "s_by_bin.csv": pd.concat(
            [
                s_by_bin(svdb, [*GBMS, "cnn_causal", "cnn_causal_rr2"], "SVDB"),
                s_by_bin(ds1, ["gbm_causal", "gbm_causal_rr2"], "DS1 out-of-fold"),
            ]
        ),
        "s_groups.csv": s_groups(
            svdb,
            [("gbm_causal", "gbm_causal_rr2"), ("gbm_offline", "gbm_offline_rr2"),
             ("cnn_causal", "cnn_causal_rr2")],
        ),
        "correlations.csv": pd.concat(
            correlations(on_svdb, f"{m}_S_f1_change", facts) for m in ("gbm_causal", "cnn_causal")
        ),
        "rhythm_notes.csv": rhythm_notes(raw_dir, on_svdb["record"]),
        "cnn_rr_range.csv": rr_range_table(ds1, svdb, n_folds),
        "switches.csv": pd.concat(
            [
                switches(svdb, "cnn_causal", "cnn_causal_rr2", "V"),
                switches(svdb, "cnn_causal", "cnn_causal_rr2", "S"),
                switches(svdb, "cnn_causal", "cnn_causal_train2", "V"),
                switches(svdb, "gbm_causal", "gbm_causal_rr2", "S"),
            ]
        ),
        "cnn_members_v.csv": member_v_counts(
            data["all_features"], ["cnn_causal", "cnn_causal_rr2", "cnn_causal_train2",
                                   "cnn_causal_train2_rr2"], n_folds, config.cv.seeds,
        ),
        "transitions.csv": transitions(
            svdb, [("gbm_causal", "gbm_causal_rr2"), ("cnn_causal", "cnn_causal_rr2")]
        ),
        "missed_summary.csv": missed_summary(missed),
        "missed_by_record.csv": missed[missed["missed"]]
        .groupby(["record", "aami_class"]).size().unstack(fill_value=0).reset_index(),
        "n_shift.csv": n_shift(ds1, svdb, gbm_inputs),
        "premature_shape.csv": premature_shape(
            {"SVDB": svdb, "DS1 out-of-fold": ds1}, "gbm_causal", shape
        ),
    }  # fmt: skip
