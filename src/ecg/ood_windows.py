"""How the out-of-range rule behaves on short runs of beats: a DS1-only, descriptive check.

The API compares an upload's share of out-of-range beats with X, which was fitted on whole
30-minute records, and only once at least 100 beats were classified. This module cuts each
DS1 record into non-overlapping runs of 100 consecutive beats, scores each beat against
bands fitted without its record (leave-one-record-out, as X itself was made), and counts
how often a run's share exceeds X. It does so for the reference beats and for the beats
XQRS finds, since the API runs on XQRS beats. Nothing is tuned on it.
"""

import numpy as np
import pandas as pd

from ecg.ood import fit_bands, out_of_range


def loro_out_of_range(
    reference: pd.DataFrame,
    reference_records: pd.Series,
    test: pd.DataFrame,
    test_records: pd.Series,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Out-of-range flag of each test beat, against bands from other records' reference beats."""
    reference_records = reference_records.reset_index(drop=True)
    test_records = test_records.reset_index(drop=True)
    flags = np.zeros(len(test), dtype=bool)
    for record in sorted(test_records.unique()):
        bands = fit_bands(reference[(reference_records != record).to_numpy()], lower, upper)
        mine = (test_records == record).to_numpy()
        flags[mine] = out_of_range(test[mine], bands)
    return flags


def run_shares(flags: np.ndarray, records: pd.Series, size: int) -> pd.DataFrame:
    """Out-of-range share of each full run of `size` consecutive beats, per record.

    Beats must be in time order within each record. The last, incomplete run is left out.
    """
    frame = pd.DataFrame({"record": records.to_numpy(), "flag": flags})
    frame["run"] = frame.groupby("record").cumcount() // size
    runs = frame.groupby(["record", "run"]).agg(n=("flag", "size"), share=("flag", "mean"))
    return runs[runs["n"] == size].reset_index()


def summarise(runs: pd.DataFrame, record_shares: pd.Series, limit: float) -> dict:
    """Pooled run flag rate, its spread over records, and the whole-record flag rate."""
    flagged = runs["share"] > limit
    per_record = flagged.groupby(runs["record"]).mean()
    return {
        "n_records": int(record_shares.size),
        "n_runs": int(len(runs)),
        "run_flag_rate": float(flagged.mean()),
        "records_with_a_flagged_run": int((per_record > 0).sum()),
        "record_run_flag_rate_min": float(per_record.min()),
        "record_run_flag_rate_median": float(per_record.median()),
        "record_run_flag_rate_max": float(per_record.max()),
        "n_records_flagged": int((record_shares > limit).sum()),
        "record_flag_rate": float((record_shares > limit).mean()),
    }
