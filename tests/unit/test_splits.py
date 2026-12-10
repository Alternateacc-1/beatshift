import pytest

from ecg.data.splits import (
    DS1,
    DS2,
    PACED,
    make_folds,
    parse_incart_patients,
    split_of,
    subject_of,
)

# All 48 MIT-BIH record names, as listed in the database's RECORDS file.
MITDB_RECORDS = (
    [str(r) for r in range(100, 110)]
    + [str(r) for r in range(111, 120)]
    + ["121", "122", "123", "124", "200", "201", "202", "203", "205"]
    + ["207", "208", "209", "210", "212", "213", "214", "215", "217"]
    + ["219", "220", "221", "222", "223", "228", "230", "231", "232", "233", "234"]
)


def test_split_sizes():
    assert len(MITDB_RECORDS) == 48
    assert len(set(DS1)) == len(DS1) == 22
    assert len(set(DS2)) == len(DS2) == 22


def test_ds1_and_ds2_share_no_records():
    assert not set(DS1) & set(DS2)


def test_paced_records_are_in_neither_split():
    assert not set(PACED) & (set(DS1) | set(DS2))


def test_splits_and_paced_cover_all_of_mitdb():
    assert set(DS1) | set(DS2) | set(PACED) == set(MITDB_RECORDS)


def test_only_known_subject_overlap_is_201_and_202():
    ds1_subjects = {subject_of(r) for r in DS1}
    ds2_subjects = {subject_of(r) for r in DS2}
    assert ds1_subjects & ds2_subjects == {"201"}
    assert subject_of("202") == "201"


def test_parse_incart_patients():
    text = (
        "patient 1\nI01 I02\nCoronary artery disease\n"
        "patient 2\nI03\n\n"
        "patient 10\nI04 I05\nAcute MI\n"
    )
    assert parse_incart_patients(text) == {
        "I01": "P01",
        "I02": "P01",
        "I03": "P02",
        "I04": "P10",
        "I05": "P10",
    }


def test_parse_incart_patients_rejects_a_patient_without_records():
    with pytest.raises(ValueError):
        parse_incart_patients("patient 1\n\nAcute MI\n")
    with pytest.raises(ValueError):
        parse_incart_patients("patient 1\nI01\npatient 2")


def test_parse_incart_patients_rejects_a_record_listed_twice():
    with pytest.raises(ValueError):
        parse_incart_patients("patient 1\nI01 I02\n\npatient 2\nI02\n")


def test_split_of():
    assert split_of("101") == "DS1"
    assert split_of("100") == "DS2"
    with pytest.raises(ValueError):
        split_of("102")


def synthetic_counts():
    records = [f"r{i:02d}" for i in range(22)]
    # Five records hold almost all S beats, as in the real DS1.
    s_counts = {r: 0 for r in records}
    for r, n in zip(records[:5], [383, 107, 96, 94, 72], strict=True):
        s_counts[r] = n
    s_counts["r05"] = 2
    v_counts = {r: (50 if i % 3 == 0 else 0) for i, r in enumerate(records)}
    return s_counts, v_counts


def test_folds_partition_the_records_with_balanced_sizes():
    s_counts, v_counts = synthetic_counts()
    folds = make_folds(s_counts, v_counts, n_folds=5)
    assert set(folds) == set(s_counts)
    sizes = [list(folds.values()).count(k) for k in range(5)]
    assert sorted(sizes) == [4, 4, 4, 5, 5]


def test_every_fold_has_s_and_v_beats():
    s_counts, v_counts = synthetic_counts()
    folds = make_folds(s_counts, v_counts, n_folds=5)
    for k in range(5):
        assert sum(s_counts[r] for r in folds if folds[r] == k) > 0
        assert sum(v_counts[r] for r in folds if folds[r] == k) > 0


def test_large_s_records_land_in_different_folds():
    s_counts, v_counts = synthetic_counts()
    folds = make_folds(s_counts, v_counts, n_folds=5)
    big_s_records = ["r00", "r01", "r02", "r03", "r04"]
    assert len({folds[r] for r in big_s_records}) == 5


def test_folds_are_reproducible_for_a_seed():
    s_counts, v_counts = synthetic_counts()
    assert make_folds(s_counts, v_counts, seed=3) == make_folds(s_counts, v_counts, seed=3)


def test_make_folds_raises_when_too_few_records_have_s_beats():
    s_counts, v_counts = synthetic_counts()
    s_counts = {r: (10 if r in ("r00", "r01", "r02", "r03") else 0) for r in s_counts}
    with pytest.raises(ValueError):
        make_folds(s_counts, v_counts, n_folds=5)
