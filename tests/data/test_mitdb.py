import json

import numpy as np
import pandas as pd
import pytest
import wfdb

from ecg.config import RESULTS_DIR, load_config, resolve_data_dir
from ecg.data.beats import per_record_counts
from ecg.data.records import read_record, record_length
from ecg.data.splits import DS1, DS2, make_folds

pytestmark = pytest.mark.data

# de Chazal et al. 2004, Table I, as reproduced in Silva et al. 2025 (arXiv 2503.07276, Table 3)
# and other papers. Huang 2014 and Deng 2019 list slightly different DS1 counts.
PUBLISHED_COUNTS = {
    "DS1": {"N": 45866, "S": 944, "V": 3788, "F": 415, "Q": 8},
    "DS2": {"N": 44259, "S": 1837, "V": 3221, "F": 388, "Q": 7},
}


def test_record_114_stores_mlii_second_and_we_still_get_mlii(raw_dir):
    full = wfdb.read_record(raw_dir / "mitdb" / "114", layout="uniform").to_legacy_record()
    assert full.sig_name == ["V5", "MLII"]
    rec = read_record("mitdb", "114", raw_dir, target_fs=360)
    np.testing.assert_array_equal(rec.signal, full.p_signal[:, 1])


@pytest.mark.parametrize("split", ["DS1", "DS2"])
def test_class_counts_match_de_chazal(beats, split):
    counts = beats[beats["split"] == split]["aami_class"].value_counts().to_dict()
    assert counts == PUBLISHED_COUNTS[split]


def test_beat_table_records_and_splits(beats):
    mitdb = beats[beats["db"] == "mitdb"]
    assert set(mitdb.loc[mitdb["split"] == "DS1", "record"]) == set(DS1)
    assert set(mitdb.loc[mitdb["split"] == "DS2", "record"]) == set(DS2)
    assert mitdb.groupby("record")["split"].nunique().max() == 1
    assert (mitdb.loc[mitdb["split"] == "DS2", "fold"] == -1).all()


def test_mitdb_subjects_follow_records_except_202(beats):
    mitdb = beats[beats["db"] == "mitdb"]
    subjects = mitdb.groupby("record")["subject"].unique().apply(list).to_dict()
    assert subjects.pop("202") == ["201"]
    assert all(subject == [record] for record, subject in subjects.items())


def test_beats_are_in_time_order_within_each_record(beats):
    assert (
        beats.groupby(["db", "record"])["sample"].apply(lambda s: s.is_monotonic_increasing).all()
    )


def test_saved_folds_match_the_beat_table_and_are_reproducible(beats):
    saved = json.loads((RESULTS_DIR / "folds.json").read_text(encoding="utf-8"))
    ds1 = beats[beats["split"] == "DS1"]
    assert ds1.groupby("record")["fold"].first().to_dict() == saved

    cv = load_config().cv
    counts = per_record_counts(ds1).droplevel(["db", "split"])
    rebuilt = make_folds(
        counts["S"].to_dict(), counts["V"].to_dict(), cv.n_folds, seed=cv.fold_seed
    )
    assert rebuilt == saved
    per_fold = ds1.groupby("fold")["aami_class"].value_counts().unstack(fill_value=0)
    assert (per_fold["S"] > 0).all()
    assert (per_fold["V"] > 0).all()


def test_header_length_matches_the_signal(raw_dir):
    rec = read_record("mitdb", "101", raw_dir, target_fs=360)
    assert record_length("mitdb", "101", raw_dir, target_fs=360) == len(rec.signal)


def test_features_cover_exactly_the_kept_ds1_beats():
    path = resolve_data_dir(load_config()) / "processed" / "features_ds1.parquet"
    if not path.exists():
        pytest.skip("features not built (run: python -m ecg features)")
    drops_path = RESULTS_DIR / "dataset" / "edge_drops.csv"
    if not drops_path.exists():
        pytest.skip("edge drops not reported (run: python -m ecg preprocess-report)")
    features = pd.read_parquet(path)
    assert set(features["split"]) == {"DS1"}
    drops = pd.read_csv(drops_path, index_col=["split", "class"])
    kept = drops.loc["DS1", "kept"].to_dict()
    assert features["aami_class"].value_counts().to_dict() == {c: n for c, n in kept.items() if n}
