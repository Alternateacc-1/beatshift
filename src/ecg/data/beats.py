"""Build the per-beat table (one row per annotated beat) and its class counts."""

import pandas as pd

from ecg.data.labels import AAMI_CLASSES, to_aami
from ecg.data.records import Record
from ecg.data.splits import make_folds

COLUMNS = ["db", "record", "subject", "sample", "symbol", "aami_class", "split", "fold"]


def record_beats(rec: Record, subject: str, split: str) -> pd.DataFrame:
    """Return one row per beat of a record, in time order, with fold -1 (not assigned)."""
    return pd.DataFrame(
        {
            "db": rec.db,
            "record": rec.record_id,
            "subject": subject,
            "sample": rec.beat_samples,
            "symbol": rec.beat_symbols,
            "aami_class": [to_aami(s) for s in rec.beat_symbols],
            "split": split,
            "fold": -1,
        },
        columns=COLUMNS,
    )


def per_record_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Count beats of each AAMI class per (db, split, record)."""
    counts = pd.crosstab(
        [table["db"], table["split"], table["record"]], table["aami_class"]
    ).reindex(columns=list(AAMI_CLASSES), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    return counts


def class_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Count beats of each AAMI class per split (DS1, DS2, INCART)."""
    return per_record_counts(table).groupby(level="split").sum()


def assign_folds(
    table: pd.DataFrame, n_folds: int, seed: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Make record-grouped folds on DS1 and write them into the table's fold column."""
    ds1 = per_record_counts(table[table["split"] == "DS1"]).droplevel(["db", "split"])
    folds = make_folds(ds1["S"].to_dict(), ds1["V"].to_dict(), n_folds=n_folds, seed=seed)
    table = table.copy()
    is_ds1 = table["split"] == "DS1"
    table.loc[is_ds1, "fold"] = table.loc[is_ds1, "record"].map(folds).astype(int)
    return table, folds
